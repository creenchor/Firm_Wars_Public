import numpy as np

import torch
import torch.nn as nn

from torch.distributions import Categorical


# V23 but with attention layer before actor/critic
class State_Processor_Strat_Comp_Expanded_v24(nn.Module):
    def __init__(self, param_depth, obs_depth, comp_depth, gen_context_depth, add_context=1, dropout=0.0, rnn_type='RNN', rnn_layers=1,
                 comp_agg_type=0, num_heads=2, attention_for_critic = 0, attention_weights_only = True, num_critic_tokens = 1,
                 none_agg_type = 2, no_action_tokens = 0, critic_query_context = False, add_context_comp = False,
                 none_agg_num_heads = 3, critic_num_heads = 3, no_action_query_context = False, num_action_logits = 3):
        super(State_Processor_Strat_Comp_Expanded_v24, self).__init__()

        self.gen_context_depth = gen_context_depth

        self.add_context = add_context
        self.comp_agg_type = comp_agg_type
        self.attention_for_critic = attention_for_critic
        self.attention_weights_only = attention_weights_only
        self.num_critic_tokens = num_critic_tokens
        self.none_agg_type = none_agg_type
        self.no_action_tokens = no_action_tokens
        self.critic_query_context = critic_query_context
        self.add_context_comp = add_context_comp
        self.none_agg_num_heads = none_agg_num_heads
        self.critic_num_heads = critic_num_heads
        self.no_action_query_context = no_action_query_context

        self.context_processor = nn.Sequential(
            self._layer_init((nn.Linear(param_depth, 128))),
            nn.ReLU(),
            self._layer_init((nn.Linear(128, 256))),
            nn.ReLU(),
            self._layer_init((nn.Linear(256, 512))),
            nn.ReLU(),
            self._layer_init((nn.Linear(512, 512))),
        )

        self.gen_context_processor = nn.Sequential(
            self._layer_init((nn.Linear(self.gen_context_depth, 256))),
        )


        # Process country information
        self.country_processor = nn.Sequential(
            self._layer_init(nn.Conv1d(obs_depth, 128, 1, padding=0)),
            nn.ReLU(),
            self._layer_init(nn.Conv1d(128, 256, 1, padding=0)),
            nn.ReLU(),
            self._layer_init(nn.Conv1d(256, 512, 1, padding=0)),
            nn.ReLU(),
            self._layer_init(nn.Conv1d(512, 512, 1, padding=0)),
        )

        if rnn_type == 'RNN':
            self.comp_rnn = nn.RNN(256, 256, num_layers=rnn_layers, batch_first=True, dropout=dropout)
        elif rnn_type == 'LSTM':
            self.comp_rnn = nn.LSTM(256, 256, num_layers=rnn_layers, batch_first=True, dropout=dropout)
        elif rnn_type == 'GRU':
            self.comp_rnn = nn.GRU(256, 256, num_layers=rnn_layers, batch_first=True, dropout=dropout)
        else:
            raise ValueError(f'Unkown RNN Type {rnn_type}')

        self.pre_competition_processor = nn.Sequential(
            self._layer_init(nn.Conv1d(comp_depth, 256, 1, padding=0)),
        )

        self.competition_processor = nn.Sequential(
            self._layer_init(nn.Conv1d(512, 256, 1, padding=0)),
        )

        if self.add_context_comp:
            self.context_embed_comp = nn.Sequential(
                self._layer_init(nn.Linear(512, 256))
            )

        if self.comp_agg_type in [3,4,5,6]:
            self.comp_attention = self._attention_init(nn.MultiheadAttention(256, 1, batch_first=True))

        if add_context == 0:
            entry_dimension = 512 * 2 + 256
        else:
            entry_dimension = 512 + 256

        if add_context == 2:
            self.broad_context_modulator = nn.Sequential(
                self._layer_init(nn.Linear(512, 512)),
                nn.ReLU(),
                self._layer_init(nn.Linear(512, entry_dimension))
            )

        if self.none_agg_type in [7,8]:
            self.context_embed = nn.Sequential(
                self._layer_init(nn.Linear(512, entry_dimension))
            )

            self.no_action_norm = nn.LayerNorm(entry_dimension)
            self.no_action_attention = self._attention_init(nn.MultiheadAttention(entry_dimension, none_agg_num_heads, batch_first=True, dropout=dropout))

            if self.no_action_tokens > 0:
                self.no_action_seed_query = self._param_init(nn.Parameter(torch.empty(1, self.no_action_tokens, entry_dimension)))

            num_q = no_action_tokens + no_action_query_context

            self.no_action_actor = nn.Sequential(
                        self._layer_init(nn.Linear(entry_dimension * num_q, 512)),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        self._layer_init(nn.Linear(512, 256)),
                        nn.ReLU(),
                        self._layer_init(nn.Linear(256, 128)),
                        nn.ReLU(),
                        self._layer_init(nn.Linear(128, 2)),
                    )


        self.actor_norm = nn.LayerNorm(entry_dimension)
        self.actor_attention = self._attention_init(nn.MultiheadAttention(entry_dimension, num_heads, batch_first=True, dropout=dropout))

        if self.attention_for_critic in [2,3,4]:
            self.critic_norm = nn.LayerNorm(entry_dimension)
            self.critic_attention = self._attention_init(nn.MultiheadAttention(entry_dimension, critic_num_heads, batch_first=True, dropout=dropout))

        self.actor = nn.Sequential(
                    self._layer_init(nn.Conv1d(entry_dimension, 512, 1, padding=0)),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    self._layer_init(nn.Conv1d(512, 256, 1, padding=0)),
                    nn.ReLU(),
                    self._layer_init(nn.Conv1d(256, 128, 1, padding=0)),
                    nn.ReLU(),
                    self._layer_init(nn.Conv1d(128, num_action_logits, 1, padding=0)),
                )

        if self.attention_for_critic == 4:
            self.seed_query = self._param_init(nn.Parameter(torch.empty(1, num_critic_tokens, entry_dimension)))

            if self.critic_query_context:
                self.context_embed_critic = nn.Sequential(
                    self._layer_init(nn.Linear(512, entry_dimension))
                )

            num_q = num_critic_tokens + critic_query_context

            self.critic = nn.Sequential(
                        self._layer_init(nn.Linear(entry_dimension * num_q, 512)),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        self._layer_init(nn.Linear(512, 256)),
                        nn.ReLU(),
                        self._layer_init(nn.Linear(256, 128)),
                        nn.ReLU(),
                        self._layer_init(nn.Linear(128, 1)),
                    )
        else:
            self.critic = nn.Sequential(
                        self._layer_init(nn.Conv1d(entry_dimension, 512, 1, padding=0)),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        self._layer_init(nn.Conv1d(512, 256, 1, padding=0)),
                        nn.ReLU(),
                        self._layer_init(nn.Conv1d(256, 128, 1, padding=0)),
                        nn.ReLU(),
                        self._layer_init(nn.Conv1d(128, 1, 1, padding=0)),
                    )

    def forward(self, obs, world_params, competitors, play_hist, masking_params: torch.tensor = None):

        # Identify maximum number of countries and competitors in the batch
        max_num_countries = obs.size(2)
        max_competitors = play_hist.size(1)

        # Infer actual number of countries, competitors and game years if not provided as explicit param
        if masking_params is not None:
            num_countries = (masking_params[:, 0] * 100).to(torch.int32)
        else:
            num_countries = (obs[:, 5, :] > 1e-05).sum(-1).to(torch.int32) + 1

        if masking_params is not None:
            num_competitors = (masking_params[:, 1] * 10 - 1).to(torch.int32)
        else:
            num_competitors = (competitors[:,:,-1,:].sum(-1) > 0).sum(-1).to(torch.int32)

        if masking_params is not None:
            current_round = (masking_params[:, 2] * 100).to(torch.int32)
        else:
            indices = torch.arange(play_hist.size(2), device=play_hist.device)
            current_round = (((play_hist[:,0,:,5] > 0) * indices).max(dim=1).values / 2 -1).to(torch.int32)


        # Create competition mask
        # Repeat each entry across the max_num_countries axis
        num_competitors_expanded = num_competitors[:, None].expand(-1, max_num_countries)

        # Step 2: Create a range [0, 1, 2, ..., max_competitors-1] for comparison
        range_tensor = torch.arange(max_competitors).view(1, 1, -1).to(obs.device)  # shape: [1, 1, max_competitors]

        # Step 3: Compare: True = mask (to be ignored), False = keep
        competitor_mask = range_tensor >= num_competitors_expanded.unsqueeze(-1)

        # Create country mask
        range_tensor = torch.arange(max_num_countries).view(1, -1).to(obs.device)
        country_mask = range_tensor >= num_countries.unsqueeze(-1)


        # Process context tensor
        hidden_context = self.context_processor(world_params)

        # Slice out the generic features from the context stack (up until index 21)
        generic_context = world_params[:, :self.gen_context_depth]
        hidden_gen_context = self.gen_context_processor(generic_context)

        # Competition processing
        # Rearrange so that all countries for all competitors are in same dimension
        competitors = competitors.permute(0, 2, 3, 1)  # Batch, Features, Countries, Competitors
        competitors_flattened = competitors.flatten(2, 3)

        comp_hidden = self.pre_competition_processor(competitors_flattened)
        comp_hidden = comp_hidden + hidden_gen_context.unsqueeze(2)
        comp_hidden = comp_hidden.unflatten(2, (max_num_countries, -1))


        # Playhist = Batch_Size, Num_Competitors, Num_Y * 2, Num_Features
        # playhist_reshaped = Batch_Size * Num_Comptitors, Num_Y * 2, Num_Features
        playhist_reshaped = play_hist.flatten(0, 1)

        playhist_reshaped = playhist_reshaped.transpose(1, 2)
        playhist_reshaped = self.pre_competition_processor(playhist_reshaped)
        hidden_gen_context = hidden_gen_context.unsqueeze(1).expand(-1, max_competitors, -1).flatten(0, 1)
        playhist_reshaped = playhist_reshaped + hidden_gen_context.unsqueeze(2)
        playhist_reshaped = playhist_reshaped.transpose(1, 2)

        # Pass through RNN
        # hidden_playhist = Batch_Size * Num_Comptitors, Num_Y * 2, Embedding
        hidden_playhist, _ = self.comp_rnn(playhist_reshaped)

        # Unflatten again to split batch and competitors -> Batch_Size, Num_Competitors, Num_Y * 2, Embedding
        hidden_playhist = hidden_playhist.unflatten(0, (play_hist.size(0), -1))

        # Reorder to: Batch_Size, Num_Y * 2, Embedding, Num_Competitors
        hidden_playhist = hidden_playhist.permute(0, 2, 3, 1)

        # From each batch select the entry that matches the current year
        # Multiply year by 2 as we are using obs/action pairs; add 1 to consider the next obs as the baseline
        range_sclicer = torch.arange(current_round.size(0)).to(world_params.device)
        hidden_comp_pred = hidden_playhist[range_sclicer, current_round * 2 + 1, :, :]

        # Combine prediction and current country embedding
        comp_hidden = torch.cat((comp_hidden, hidden_comp_pred.unsqueeze(2).expand(-1, -1, max_num_countries, -1)), dim=1)

        comp_hidden = comp_hidden.flatten(2, 3)

        comp_hidden = self.competition_processor(comp_hidden)

        if self.add_context_comp:
            hidden_context_comp = self.context_embed_comp(hidden_context)
            comp_hidden = comp_hidden + hidden_context_comp.unsqueeze(2)

        comp_hidden = comp_hidden.unflatten(2, (max_num_countries, -1))

        # Check how to aggregate competitor embeddings
        if self.comp_agg_type == 0:
            # Create mask for aggregation
            max_mask = competitor_mask.unsqueeze(1).expand(-1, comp_hidden.size(1), -1, -1)
            comp_hidden = comp_hidden.masked_fill(max_mask, float('-inf'))

            # Take max across competitors
            comp_hidden, _ = comp_hidden.max(dim=-1)
        elif self.comp_agg_type == 1:
            # Create mask for aggregation
            mean_mask = ~competitor_mask.unsqueeze(1).expand(-1, comp_hidden.size(1), -1, -1)

            # Take the masked mean across competitors
            comp_hidden = comp_hidden * mean_mask
            comp_hidden = comp_hidden.sum(dim=-1) / mean_mask.sum(dim=-1)
        elif self.comp_agg_type == 2:
            # Create mask for aggregation
            mean_mask = ~competitor_mask.unsqueeze(1).expand(-1, comp_hidden.size(1), -1, -1)

            # Sum competitor embeddings
            comp_hidden = comp_hidden * mean_mask
            comp_hidden = comp_hidden.sum(dim=-1)
        elif self.comp_agg_type in [3,4,5,6]:
            # Collapse batch and countries ([batch*countries, comp, embed)
            comp_hidden = comp_hidden.permute(0, 2, 3, 1)
            comp_hidden = comp_hidden.flatten(0, 1)

            # Create attention mask
            attention_mask = competitor_mask.flatten(0, 1)

            # Calculate attention
            comp_hidden_attn, _ = self.comp_attention(comp_hidden, comp_hidden, comp_hidden,
                                                      key_padding_mask=attention_mask)

            # 3 and 6: replace; 4 and 5: residual
            if self.comp_agg_type in [3,6]:
                comp_hidden = comp_hidden_attn
            else:  # [4, 5]
                comp_hidden = comp_hidden + comp_hidden_attn

            # Unflatten first dimension back into batch and countries
            comp_hidden = comp_hidden.unflatten(0, (-1, max_num_countries))

            # Perumute back into batch, embed, country,comp
            comp_hidden = comp_hidden.permute(0, 3, 1, 2)

            if self.comp_agg_type in [3,4]:
                # Create mask for aggregation
                mean_mask = ~competitor_mask.unsqueeze(1).expand(-1, comp_hidden.size(1), -1, -1)

                # Take the masked mean across competitors
                comp_hidden = comp_hidden * mean_mask
                comp_hidden = comp_hidden.sum(dim=-1) / mean_mask.sum(dim=-1)
            else: # [5, 6]
                # Create mask for aggregation
                max_mask = competitor_mask.unsqueeze(1).expand(-1, comp_hidden.size(1), -1, -1)
                comp_hidden = comp_hidden.masked_fill(max_mask, float('-inf'))

                # Take the max across competitors
                comp_hidden, _ = comp_hidden.max(dim=-1)
        else:
            raise ValueError(f'Unknown Competition Aggregation Method: {self.comp_agg_type}')

        # Preprocess countries
        hidden_country_base = self.country_processor(obs)

        # Apply context and concatenate with comp embeddings
        if self.add_context == 0:
            hidden_country_base = torch.cat((hidden_country_base,
                                             comp_hidden,
                                             hidden_context.unsqueeze(2).expand(-1, -1, max_num_countries))
                                            , dim=1)
        if self.add_context == 1:
            hidden_country_base = torch.cat((hidden_country_base + hidden_context.unsqueeze(2),
                                             comp_hidden)
                                            , dim=1)
        elif self.add_context == 2:
            context_modulator = self.broad_context_modulator(hidden_context)
            hidden_country_base = torch.cat((hidden_country_base, comp_hidden), dim=1)
            hidden_country_base = hidden_country_base + context_modulator.unsqueeze(2)
        else:
            raise ValueError(f'Unknown add_context type: {self.add_context}')

        hidden_country = hidden_country_base

        # Apply actor attention
        hidden_country_attn = hidden_country.transpose(1,2)
        hidden_country_attn = self.actor_norm(hidden_country_attn)
        hidden_country_attn, _ = self.actor_attention(hidden_country_attn, hidden_country_attn, hidden_country_attn, key_padding_mask=country_mask)
        hidden_country_attn = hidden_country_attn.transpose(1, 2)

        if self.attention_weights_only:
            hidden_country = hidden_country + hidden_country_attn
        else:
            hidden_country = hidden_country_attn

        # Get actor logits
        hidden_actor = self.actor(hidden_country)

        # Get no action logits, if appropriate setting
        if self.none_agg_type in [7,8]:
            if self.no_action_query_context:
                context_embedded = self.context_embed(hidden_context)

            if self.no_action_tokens > 0:
                query = self.no_action_seed_query.expand(hidden_country_base.size(0), -1, -1)

            if self.no_action_query_context and self.no_action_tokens > 0:
                full_query = torch.cat([context_embedded.unsqueeze(1), query], dim=1)
            elif self.no_action_query_context:
                full_query = context_embedded.unsqueeze(1)
            elif self.no_action_tokens > 0:
                full_query = query
            else:
                raise ValueError(f'Error: Critic Query Context is False and 0 learned queries have been parametrized')

            hidden_country_attn = hidden_country_base.transpose(1, 2)
            hidden_country_attn = self.no_action_norm(hidden_country_attn)
            hidden_country_attn, _ = self.no_action_attention(full_query, hidden_country_attn, hidden_country_attn, key_padding_mask=country_mask)
            hidden_country_attn = hidden_country_attn.flatten(1)
            hidden_no_action = self.no_action_actor(hidden_country_attn)
        else:
            hidden_no_action = 0

        # Get critic attention if needed
        if self.attention_for_critic in [2,3]:
            hidden_country_attn = hidden_country_base.transpose(1, 2)
            hidden_country_attn = self.critic_norm(hidden_country_attn)
            hidden_country_attn, _ = self.critic_attention(hidden_country_attn, hidden_country_attn, hidden_country_attn, key_padding_mask=country_mask)
            hidden_country_attn = hidden_country_attn.transpose(1, 2)

        # Get value estimates from critic
        if self.attention_for_critic == 0:
            # Don't apply any attention mechanism
            hidden_critics = self.critic(hidden_country_base)
        elif self.attention_for_critic == 1:
            # Use attention mechanism from actor
            hidden_critics = self.critic(hidden_country)
        elif self.attention_for_critic == 2:
            # Use critic attention, add weights
            hidden_critics = hidden_country_base + hidden_country_attn
            hidden_critics = self.critic(hidden_critics)
        elif self.attention_for_critic == 3:
            # Use critic attention directly
            hidden_critics = hidden_country_attn
            hidden_critics = self.critic(hidden_critics)
        elif self.attention_for_critic == 4:
            if self.critic_query_context:
                context_embedded_critic = self.context_embed_critic(hidden_context)

            if self.num_critic_tokens > 0:
                query = self.seed_query.expand(hidden_country_base.size(0), -1, -1)

            if self.critic_query_context and self.num_critic_tokens > 0:
                full_query = torch.cat([context_embedded_critic.unsqueeze(1), query], dim=1)
            elif self.critic_query_context:
                full_query = context_embedded_critic.unsqueeze(1)
            elif self.num_critic_tokens > 0:
                full_query = query
            else:
                raise ValueError(f'Error: Critic Query Context is False and 0 learned queries have been parametrized')


            hidden_country_attn = hidden_country_base.transpose(1, 2)
            hidden_country_attn = self.critic_norm(hidden_country_attn)
            hidden_country_attn, _ = self.critic_attention(full_query, hidden_country_attn, hidden_country_attn, key_padding_mask=country_mask)
            hidden_country_attn = hidden_country_attn.flatten(1)
            hidden_critics = self.critic(hidden_country_attn)
        else:
            raise ValueError(f'Unknown critic attention type: {self.attention_for_critic}')

        return hidden_actor, hidden_critics, hidden_no_action

    def _layer_init(self, layer, std=np.sqrt(2), bias_const=0.0):
        torch.nn.init.orthogonal_(layer.weight, std)
        torch.nn.init.constant_(layer.bias, bias_const)
        return layer

    def _attention_init(self, layer):
        nn.init.xavier_uniform_(layer.in_proj_weight)
        nn.init.xavier_uniform_(layer.out_proj.weight)
        return layer

    def _param_init(self, param, init_fn=nn.init.xavier_uniform_):
        if param is not None:
            init_fn(param)
        return param

class Layered_Attention_Stack(nn.Module):
    def __init__(self, dim, num_heads, num_layers, residuals=False, dropout=0.0, transpose = True):
        super().__init__()
        self.residuals = residuals
        self.num_layers = num_layers
        self.transpose = transpose

        self.norm_layers_1 = nn.ModuleList()
        self.norm_layers_2 = nn.ModuleList()

        self.attention_layers = nn.ModuleList()
        self.ffn = nn.ModuleList()

        for i in range(num_layers):
            self.norm_layers_1.append(nn.LayerNorm(dim))
            self.norm_layers_2.append(nn.LayerNorm(dim))

            self.attention_layers.append(self._attention_init(nn.MultiheadAttention(dim, num_heads, batch_first=True, dropout=dropout)))

            _ffn = nn.Sequential(
                self._layer_init(nn.Linear(dim, dim*2)),
                nn.ReLU(),
                nn.Dropout(dropout),
                self._layer_init(nn.Linear(dim*2, dim)),
                nn.Dropout(dropout)
            )

            self.ffn.append(_ffn)


    def forward(self, input_tensor, padding_mask=None):

        base_tensor = input_tensor

        if self.transpose:
            base_tensor = base_tensor.transpose(1,2)

        for i in range(self.num_layers):
            normalized = self.norm_layers_1[i](base_tensor)
            attention, _ = self.attention_layers[i](normalized, normalized, normalized, key_padding_mask = padding_mask)

            if self.residuals:
                base_tensor = base_tensor + attention
            else:
                base_tensor = attention

            normalized = self.norm_layers_2[i](base_tensor)
            ffn_output = self.ffn[i](normalized)

            if self.residuals:
                base_tensor = base_tensor + ffn_output
            else:
                base_tensor = ffn_output

        if self.transpose:
            base_tensor = base_tensor.transpose(1,2)

        return base_tensor


    def _attention_init(self, layer):
        nn.init.xavier_uniform_(layer.in_proj_weight)
        nn.init.xavier_uniform_(layer.out_proj.weight)
        return layer

    def _layer_init(self, layer, std=np.sqrt(2), bias_const=0.0):
        torch.nn.init.orthogonal_(layer.weight, std)
        torch.nn.init.constant_(layer.bias, bias_const)
        return layer

# V24 but with flexible network dims
class State_Processor_Strat_Comp_Expanded_v28(nn.Module):
    def create_mlp(self, input_dim, output_dim, num_layers, network_type, dropout=0.0, dropout_first_only=True):
        if num_layers <= 0:
            raise ValueError(f'Number of layers has to be at least 1')
        else:
            if output_dim > input_dim:
                # Find smallest power of 2 larger than input dim
                start_dim = 1 << (input_dim - 1).bit_length()
            else:
                start_dim = 1 << (input_dim.bit_length() - 1)

            layers = []

            if num_layers > 1:
                layer_factor = np.power(output_dim / start_dim, 1 / (num_layers-1))
            else:
                layer_factor = None

            previous_dim = input_dim
            for i in range(0, num_layers):
                first_layer = True if i==0 else False
                last_layer = True if i + 1 == num_layers else False

                if first_layer:
                    dim = start_dim
                else:
                    dim = previous_dim * layer_factor

                if last_layer:
                    dim = output_dim


                # Add layer based on previous and next input dimension
                if network_type == 'linear':
                    layers.append(self._layer_init((nn.Linear(int(previous_dim), int(dim)))))
                elif network_type == 'conv':
                    layers.append(self._layer_init(nn.Conv1d(int(previous_dim), int(dim), 1, padding=0)))
                else:
                    raise ValueError(f"Unknown network type: {network_type}")

                # If layer is not final, add ReLu activation
                if last_layer == False:
                    layers.append(nn.ReLU())

                if dropout > 0:
                    if (dropout_first_only and first_layer) or (dropout_first_only == False):
                        layers.append(nn.Dropout(dropout))

                previous_dim = dim

            mlp = nn.Sequential(*layers)

        return mlp

    def __init__(self, param_depth, obs_depth, comp_depth, gen_context_depth, add_context=1, dropout=0.0, rnn_type='RNN', rnn_layers=1,
                 comp_agg_type=0, num_heads=2, attention_for_critic = 0, attention_weights_only = True, num_critic_tokens = 1,
                 none_agg_type = 2, no_action_tokens = 0, critic_query_context = False, add_context_comp = False,
                 none_agg_num_heads = 3, critic_num_heads = 3, no_action_query_context = False, num_action_logits = 3,
                 embed_dim=512, comp_embed_dim = 256, context_processor_layers = 4, country_processor_layers = 4,
                 no_action_actor_layers = 4, actor_layers = 4, critic_layers = 4, pre_comp_layers = 1, comp_layers = 1,
                 comp_num_heads = 1,
                 num_comp_attn_layers = 1,
                 num_actor_attn_layers = 1,
                 num_critic_attn_layers = 1,
                 actor_dropout = 0.0,
                 critic_dropout = 0.0,
                 actor_dropout_first_only = True,
                 critic_dropout_first_only=True,
                 ):
        super(State_Processor_Strat_Comp_Expanded_v28, self).__init__()

        self.gen_context_depth = gen_context_depth

        self.add_context = add_context
        self.comp_agg_type = comp_agg_type
        self.attention_for_critic = attention_for_critic
        self.attention_weights_only = attention_weights_only
        self.num_critic_tokens = num_critic_tokens
        self.none_agg_type = none_agg_type
        self.no_action_tokens = no_action_tokens
        self.critic_query_context = critic_query_context
        self.add_context_comp = add_context_comp
        self.none_agg_num_heads = none_agg_num_heads
        self.critic_num_heads = critic_num_heads
        self.comp_num_heads = comp_num_heads
        self.no_action_query_context = no_action_query_context


        self.context_processor = self.create_mlp(param_depth, embed_dim, context_processor_layers, "linear")
        self.gen_context_processor = self.create_mlp(self.gen_context_depth, comp_embed_dim, 1, "linear")



        # Process country information
        self.country_processor = self.create_mlp(obs_depth, embed_dim, country_processor_layers, "conv")


        if rnn_type == 'RNN':
            self.comp_rnn = nn.RNN(comp_embed_dim, comp_embed_dim, num_layers=rnn_layers, batch_first=True, dropout=dropout)
        elif rnn_type == 'LSTM':
            self.comp_rnn = nn.LSTM(comp_embed_dim, comp_embed_dim, num_layers=rnn_layers, batch_first=True, dropout=dropout)
        elif rnn_type == 'GRU':
            self.comp_rnn = nn.GRU(comp_embed_dim, comp_embed_dim, num_layers=rnn_layers, batch_first=True, dropout=dropout)
        else:
            raise ValueError(f'Unkown RNN Type {rnn_type}')

        self.pre_competition_processor = self.create_mlp(comp_depth, comp_embed_dim, pre_comp_layers, "conv", dropout=dropout)
        self.competition_processor = self.create_mlp(comp_embed_dim*2, comp_embed_dim, comp_layers, "conv", dropout=dropout)


        if self.add_context_comp:
            self.context_embed_comp = self.create_mlp(embed_dim, comp_embed_dim, 1, "linear")


        if self.comp_agg_type in [3,4,5,6]:
            use_residuals = True if self.comp_agg_type in [4, 5] else False
            self.comp_attention = Layered_Attention_Stack(comp_embed_dim, comp_num_heads, num_comp_attn_layers, use_residuals, dropout, transpose = False)

        if add_context == 0:
            entry_dimension = embed_dim * 2 + comp_embed_dim
        else:
            entry_dimension = embed_dim + comp_embed_dim

        if add_context == 2:
            self.broad_context_modulator = self.create_mlp(embed_dim, entry_dimension, 2, "linear")


        if self.none_agg_type in [7,8]:
            self.context_embed = self.create_mlp(embed_dim, entry_dimension, 1, "linear")


            self.no_action_norm = nn.LayerNorm(entry_dimension)
            self.no_action_attention = self._attention_init(nn.MultiheadAttention(entry_dimension, none_agg_num_heads, batch_first=True, dropout=dropout))

            if self.no_action_tokens > 0:
                self.no_action_seed_query = self._param_init(nn.Parameter(torch.empty(1, self.no_action_tokens, entry_dimension)))

            num_q = no_action_tokens + no_action_query_context

            self.no_action_actor = self.create_mlp(entry_dimension * num_q, 2, no_action_actor_layers, "linear", dropout=dropout)

        self.actor_attention = Layered_Attention_Stack(entry_dimension, num_heads, num_actor_attn_layers, not attention_weights_only, dropout=actor_dropout)

        self.actor = self.create_mlp(entry_dimension, num_action_logits, actor_layers, "conv", dropout=actor_dropout, dropout_first_only=actor_dropout_first_only)

        if self.attention_for_critic in [2,3]:
            use_residuals = True if self.attention_for_critic == 2 else False
            self.critic_attention = Layered_Attention_Stack(entry_dimension, critic_num_heads, num_critic_attn_layers, use_residuals, dropout)


        if self.attention_for_critic == 4:
            self.critic_norm = nn.LayerNorm(entry_dimension)
            self.critic_attention = self._attention_init(
                nn.MultiheadAttention(entry_dimension, critic_num_heads, batch_first=True, dropout=critic_dropout))

            self.seed_query = self._param_init(nn.Parameter(torch.empty(1, num_critic_tokens, entry_dimension)))

            if self.critic_query_context:
                self.context_embed_critic = self.create_mlp(embed_dim, entry_dimension, 1, "linear")


            num_q = num_critic_tokens + critic_query_context

            self.critic = self.create_mlp(entry_dimension * num_q, 1, critic_layers, "linear", dropout=critic_dropout, dropout_first_only=critic_dropout_first_only)

        else:
            self.critic = self.create_mlp(entry_dimension, 1, critic_layers, "conv", dropout=critic_dropout, dropout_first_only=critic_dropout_first_only)

    def forward(self, obs, world_params, competitors, play_hist, masking_params: torch.tensor = None):

        # Identify maximum number of countries and competitors in the batch
        max_num_countries = obs.size(2)
        max_competitors = play_hist.size(1)

        # Infer actual number of countries, competitors and game years if not provided as explicit param
        if masking_params is not None:
            num_countries = (masking_params[:, 0] * 100).to(torch.int32)
        else:
            num_countries = (obs[:, 5, :] > 1e-05).sum(-1).to(torch.int32) + 1

        if masking_params is not None:
            num_competitors = (masking_params[:, 1] * 10 - 1).to(torch.int32)
        else:
            num_competitors = (competitors[:,:,-1,:].sum(-1) > 0).sum(-1).to(torch.int32)

        if masking_params is not None:
            current_round = (masking_params[:, 2] * 100).to(torch.int32)
        else:
            indices = torch.arange(play_hist.size(2), device=play_hist.device)
            current_round = (((play_hist[:,0,:,5] > 0) * indices).max(dim=1).values / 2 -1).to(torch.int32)



        # Create competition mask
        # Repeat each entry across the max_num_countries axis
        num_competitors_expanded = num_competitors[:, None].expand(-1, max_num_countries)

        # Step 2: Create a range [0, 1, 2, ..., max_competitors-1] for comparison
        range_tensor = torch.arange(max_competitors).view(1, 1, -1).to(obs.device)  # shape: [1, 1, max_competitors]

        # Step 3: Compare: True = mask (to be ignored), False = keep
        competitor_mask = range_tensor >= num_competitors_expanded.unsqueeze(-1)

        # Create country mask
        range_tensor = torch.arange(max_num_countries).view(1, -1).to(obs.device)
        country_mask = range_tensor >= num_countries.unsqueeze(-1)

        # Process context tensor
        hidden_context = self.context_processor(world_params)

        # Slice out the generic features from the context stack (up until index 21)
        generic_context = world_params[:, :self.gen_context_depth]
        hidden_gen_context = self.gen_context_processor(generic_context)

        # Competition processing
        # Rearrange so that all countries for all competitors are in same dimension
        competitors = competitors.permute(0, 2, 3, 1)  # Batch, Features, Countries, Competitors
        competitors_flattened = competitors.flatten(2, 3)

        comp_hidden = self.pre_competition_processor(competitors_flattened)
        comp_hidden = comp_hidden + hidden_gen_context.unsqueeze(2)
        comp_hidden = comp_hidden.unflatten(2, (max_num_countries, -1))

        # Playhist = Batch_Size, Num_Competitors, Num_Y * 2, Num_Features
        # playhist_reshaped = Batch_Size * Num_Comptitors, Num_Y * 2, Num_Features
        playhist_reshaped = play_hist.flatten(0, 1)

        playhist_reshaped = playhist_reshaped.transpose(1, 2)
        playhist_reshaped = self.pre_competition_processor(playhist_reshaped)
        hidden_gen_context = hidden_gen_context.unsqueeze(1).expand(-1, max_competitors, -1).flatten(0, 1)
        playhist_reshaped = playhist_reshaped + hidden_gen_context.unsqueeze(2)
        playhist_reshaped = playhist_reshaped.transpose(1, 2)

        # Pass through RNN
        # hidden_playhist = Batch_Size * Num_Comptitors, Num_Y * 2, Embedding
        hidden_playhist, _ = self.comp_rnn(playhist_reshaped)

        # Unflatten again to split batch and competitors -> Batch_Size, Num_Competitors, Num_Y * 2, Embedding
        hidden_playhist = hidden_playhist.unflatten(0, (play_hist.size(0), -1))

        # Reorder to: Batch_Size, Num_Y * 2, Embedding, Num_Competitors
        hidden_playhist = hidden_playhist.permute(0, 2, 3, 1)

        # From each batch select the entry that matches the current year
        # Multiply year by 2 as we are using obs/ation pairs; add 1 to consider the next obs as the baseline
        range_sclicer = torch.arange(current_round.size(0)).to(world_params.device)
        hidden_comp_pred = hidden_playhist[range_sclicer, current_round * 2 + 1, :, :]

        # Combine prediction and current country embedding
        comp_hidden = torch.cat((comp_hidden, hidden_comp_pred.unsqueeze(2).expand(-1, -1, max_num_countries, -1)), dim=1)

        comp_hidden = comp_hidden.flatten(2, 3)

        comp_hidden = self.competition_processor(comp_hidden)

        if self.add_context_comp:
            hidden_context_comp = self.context_embed_comp(hidden_context)
            comp_hidden = comp_hidden + hidden_context_comp.unsqueeze(2)

        comp_hidden = comp_hidden.unflatten(2, (max_num_countries, -1))

        # Check how to aggregate competitor embeddings
        if self.comp_agg_type == 0:
            # Create mask for aggregation
            max_mask = competitor_mask.unsqueeze(1).expand(-1, comp_hidden.size(1), -1, -1)
            comp_hidden = comp_hidden.masked_fill(max_mask, float('-inf'))

            # Take max across competitors
            comp_hidden, _ = comp_hidden.max(dim=-1)
        elif self.comp_agg_type == 1:
            # Create mask for aggregation
            mean_mask = ~competitor_mask.unsqueeze(1).expand(-1, comp_hidden.size(1), -1, -1)

            # Take the masked mean across competitors
            comp_hidden = comp_hidden * mean_mask
            comp_hidden = comp_hidden.sum(dim=-1) / mean_mask.sum(dim=-1)
        elif self.comp_agg_type == 2:
            # Create mask for aggregation
            mean_mask = ~competitor_mask.unsqueeze(1).expand(-1, comp_hidden.size(1), -1, -1)

            # Sum competitor embeddings
            comp_hidden = comp_hidden * mean_mask
            comp_hidden = comp_hidden.sum(dim=-1)
        elif self.comp_agg_type in [3, 4, 5, 6]:
            # Collapse batch and countries ([batch*countries, comp, embed)
            comp_hidden = comp_hidden.permute(0, 2, 3, 1)
            comp_hidden = comp_hidden.flatten(0, 1)

            # Create attention mask
            attention_mask = competitor_mask.flatten(0, 1)

            # Calculate attention
            comp_hidden = self.comp_attention(comp_hidden, attention_mask)

            # Unflatten first dimension back into batch and countries
            comp_hidden = comp_hidden.unflatten(0, (-1, max_num_countries))

            # Perumute back into batch, embed, country,comp
            comp_hidden = comp_hidden.permute(0, 3, 1, 2)

            if self.comp_agg_type in [3,4]:
                # Create mask for aggregation
                mean_mask = ~competitor_mask.unsqueeze(1).expand(-1, comp_hidden.size(1), -1, -1)

                # Take the masked mean across competitors
                comp_hidden = comp_hidden * mean_mask
                comp_hidden = comp_hidden.sum(dim=-1) / mean_mask.sum(dim=-1)
            else: # [5, 6]
                # Create mask for aggregation
                max_mask = competitor_mask.unsqueeze(1).expand(-1, comp_hidden.size(1), -1, -1)
                comp_hidden = comp_hidden.masked_fill(max_mask, float('-inf'))

                # Take the max across competitors
                comp_hidden, _ = comp_hidden.max(dim=-1)
        else:
            raise ValueError(f'Unknown Competition Aggregation Method: {self.comp_agg_type}')

        # Preprocess countries
        hidden_country_base = self.country_processor(obs)

        # Apply context and concatenate with comp embeddings
        if self.add_context == 0:
            hidden_country_base = torch.cat((hidden_country_base,
                                             comp_hidden,
                                             hidden_context.unsqueeze(2).expand(-1, -1, max_num_countries))
                                            , dim=1)
        if self.add_context == 1:
            hidden_country_base = torch.cat((hidden_country_base + hidden_context.unsqueeze(2),
                                             comp_hidden)
                                            , dim=1)
        elif self.add_context == 2:
            context_modulator = self.broad_context_modulator(hidden_context)
            hidden_country_base = torch.cat((hidden_country_base, comp_hidden), dim=1)
            hidden_country_base = hidden_country_base + context_modulator.unsqueeze(2)
        else:
            raise ValueError(f'Unknown add_context type: {self.add_context}')

        hidden_country = hidden_country_base

        # Apply actor attentio
        hidden_country = self.actor_attention(hidden_country, country_mask)

        # Get actor logits
        hidden_actor = self.actor(hidden_country)

        # Get no action logits, if appropriate setting
        if self.none_agg_type in [7,8]:
            if self.no_action_query_context:
                context_embedded = self.context_embed(hidden_context)

            if self.no_action_tokens > 0:
                query = self.no_action_seed_query.expand(hidden_country_base.size(0), -1, -1)

            if self.no_action_query_context and self.no_action_tokens > 0:
                full_query = torch.cat([context_embedded.unsqueeze(1), query], dim=1)
            elif self.no_action_query_context:
                full_query = context_embedded.unsqueeze(1)
            elif self.no_action_tokens > 0:
                full_query = query
            else:
                raise ValueError(f'Error: Critic Query Context is False and 0 learned queries have been parametrized')

            hidden_country_attn = hidden_country_base.transpose(1, 2)
            hidden_country_attn = self.no_action_norm(hidden_country_attn)
            hidden_country_attn, _ = self.no_action_attention(full_query, hidden_country_attn, hidden_country_attn, key_padding_mask=country_mask)


            hidden_country_attn = hidden_country_attn.flatten(1)
            hidden_no_action = self.no_action_actor(hidden_country_attn)
        else:
            hidden_no_action = 0

        # Get value estimates from critic
        if self.attention_for_critic == 0:
            # Don't apply any attention mechanism
            hidden_critics = self.critic(hidden_country_base)
        elif self.attention_for_critic == 1:
            # Use attention mechanism from actor
            hidden_critics = self.critic(hidden_country)
        elif self.attention_for_critic in [2,3]:
            # Use critic attention, add weights
            hidden_country_attn = self.critic_attention(hidden_country_base, country_mask)
            hidden_critics = self.critic(hidden_country_attn)
        elif self.attention_for_critic == 4:
            if self.critic_query_context:
                context_embedded_critic = self.context_embed_critic(hidden_context)

            if self.num_critic_tokens > 0:
                query = self.seed_query.expand(hidden_country_base.size(0), -1, -1)

            if self.critic_query_context and self.num_critic_tokens > 0:
                full_query = torch.cat([context_embedded_critic.unsqueeze(1), query], dim=1)
            elif self.critic_query_context:
                full_query = context_embedded_critic.unsqueeze(1)
            elif self.num_critic_tokens > 0:
                full_query = query
            else:
                raise ValueError(f'Error: Critic Query Context is False and 0 learned queries have been parametrized')


            hidden_country_attn = hidden_country_base.transpose(1, 2)
            hidden_country_attn = self.critic_norm(hidden_country_attn)
            hidden_country_attn, _ = self.critic_attention(full_query, hidden_country_attn, hidden_country_attn, key_padding_mask=country_mask)
            hidden_country_attn = hidden_country_attn.flatten(1)
            hidden_critics = self.critic(hidden_country_attn)
        else:
            raise ValueError(f'Unknown critic attention type: {self.attention_for_critic}')

        return hidden_actor, hidden_critics, hidden_no_action

    def _layer_init(self, layer, std=np.sqrt(2), bias_const=0.0):
        torch.nn.init.orthogonal_(layer.weight, std)
        torch.nn.init.constant_(layer.bias, bias_const)
        return layer

    def _attention_init(self, layer):
        nn.init.xavier_uniform_(layer.in_proj_weight)
        nn.init.xavier_uniform_(layer.out_proj.weight)
        return layer

    def _param_init(self, param, init_fn=nn.init.xavier_uniform_):
        if param is not None:
            init_fn(param)
        return param


class CNNAgent_Spatial_Strat_CompExp(nn.Module):
    def __init__(self, num_modes: int, obs_depth: int, comp_depth: int, param_depth: int, gen_context_depth: int
                 , network_type=1, none_agg_type = 0, dropout=0.0, rnn_type='RNN', rnn_layers=1, comp_agg_type=0,
                 add_context=1, num_heads=1, attention_for_critic = 1, attention_weights_only=True,
                 num_critic_tokens=1, no_action_tokens = 0, critic_query_context = False, add_context_comp=False,
                 none_agg_num_heads = 3, critic_num_heads = 3, no_action_query_context = False,
                 no_act_calib = 0, action_calibration = 0,
                 embed_dim=512, comp_embed_dim=256, context_processor_layers=4, country_processor_layers=4,
                 no_action_actor_layers=4, actor_layers=4, critic_layers=4, pre_comp_layers=1, comp_layers=1,
                 comp_num_heads = 1,
                 num_comp_attn_layers = 1,
                 num_actor_attn_layers = 1,
                 num_critic_attn_layers = 1,
                 actor_dropout=0.0,
                 critic_dropout=0.0,
                 actor_dropout_first_only=True,
                 critic_dropout_first_only=True,
                 ):
        super().__init__()
        self.agent_type = 'RL'

        self.config = {
            'num_modes': num_modes,
            'obs_depth': obs_depth,
            'comp_depth': comp_depth,
            'param_depth': param_depth,
            'gen_context_depth': gen_context_depth,
            'network_type': network_type,
            'none_agg_type': none_agg_type,
            'dropout': dropout,
            'rnn_type': rnn_type,
            'rnn_layers': rnn_layers,
            'comp_agg_type': comp_agg_type,
            'add_context': add_context,
            'num_heads': num_heads,
            'attention_for_critic': attention_for_critic,
            'attention_weights_only': attention_weights_only,
            'num_critic_tokens': num_critic_tokens,
            'no_action_tokens': no_action_tokens,
            'critic_query_context': critic_query_context,
            'add_context_comp': add_context_comp,
            'none_agg_num_heads': none_agg_num_heads,
            'critic_num_heads': critic_num_heads,
            'no_action_query_context': no_action_query_context,
            'no_act_calib': no_act_calib,
            'action_calibration': action_calibration,
            'embed_dim': embed_dim,
            'comp_embed_dim': comp_embed_dim,
            'context_processor_layers': context_processor_layers,
            'country_processor_layers': country_processor_layers,
            'no_action_actor_layers': no_action_actor_layers,
            'actor_layers': actor_layers,
            'critic_layers': critic_layers,
            'pre_comp_layers': pre_comp_layers,
            'comp_layers': comp_layers,
            'comp_num_heads': comp_num_heads,
            'num_comp_attn_layers': num_comp_attn_layers,
            'num_actor_attn_layers': num_actor_attn_layers,
            'num_critic_attn_layers': num_critic_attn_layers,
            'actor_dropout': actor_dropout,
            'critic_dropout': critic_dropout,
            'actor_dropout_first_only': actor_dropout_first_only,
            'critic_dropout_first_only': critic_dropout_first_only
        }


        self.num_modes = num_modes
        self.none_agg_type = none_agg_type

        self.target_actions = None
        self.fixed_action_mask = None

        self.attention_for_critic = attention_for_critic

        self.no_act_calib = no_act_calib
        self.action_calibration = action_calibration

        self.assumed_num_c = 250
        self.assumed_mean_logit_exp = 50

        if self.none_agg_type == 5:
            self.none_mlp = nn.Sequential(
                self._layer_init((nn.Linear(2, 4))),
                nn.ReLU(),
                self._layer_init((nn.Linear(4, 1))),
            )

        if self.none_agg_type == 6:
            self.none_mlp = nn.Sequential(
                self._layer_init((nn.Linear(2, 8))),
                nn.ReLU(),
                self._layer_init((nn.Linear(8, 4))),
                nn.ReLU(),
                self._layer_init((nn.Linear(4, 1))),
            )


        if network_type == 24:
            self.state_processor = State_Processor_Strat_Comp_Expanded_v24(
                param_depth, obs_depth, comp_depth, gen_context_depth, add_context, dropout, rnn_type, rnn_layers, comp_agg_type, num_heads,
                attention_for_critic, attention_weights_only, num_critic_tokens, none_agg_type, no_action_tokens,
                critic_query_context, add_context_comp, none_agg_num_heads, critic_num_heads, no_action_query_context, self.num_modes+1
            )
        elif network_type == 28:
            self.state_processor = State_Processor_Strat_Comp_Expanded_v28(
                param_depth, obs_depth, comp_depth, gen_context_depth,add_context, dropout, rnn_type, rnn_layers, comp_agg_type, num_heads,
                attention_for_critic, attention_weights_only, num_critic_tokens, none_agg_type, no_action_tokens,
                critic_query_context, add_context_comp, none_agg_num_heads, critic_num_heads, no_action_query_context, self.num_modes+1,
                embed_dim=embed_dim, comp_embed_dim=comp_embed_dim, context_processor_layers=context_processor_layers,
                country_processor_layers=country_processor_layers,
                no_action_actor_layers=no_action_actor_layers, actor_layers=actor_layers,
                critic_layers=critic_layers, pre_comp_layers=pre_comp_layers, comp_layers=comp_layers,
                comp_num_heads=comp_num_heads,
                num_comp_attn_layers=num_comp_attn_layers,
                num_actor_attn_layers=num_actor_attn_layers,
                num_critic_attn_layers=num_critic_attn_layers,
                actor_dropout=actor_dropout,
                critic_dropout=critic_dropout,
                actor_dropout_first_only=actor_dropout_first_only,
                critic_dropout_first_only=critic_dropout_first_only,
            )
        else:
            raise ValueError(f'Unknown network type: {network_type}')

    def forward(self, next_obs, next_competitors, next_playhist, context, action_mask:torch.tensor=None, masking_params: torch.tensor = None):

        self.train()
        action = self.get_action(next_obs, context, next_competitors, next_playhist, action_mask = action_mask, inference=True, return_logits=True, masking_params=masking_params)
        return action

    def _layer_init(self, layer, std=np.sqrt(2), bias_const=0.0):
        torch.nn.init.orthogonal_(layer.weight, std)
        torch.nn.init.constant_(layer.bias, bias_const)
        return layer

    def get_action(self, obs, world_params, competitors, play_hist, action_mask=None, inference=False, return_logits=False, masking_params=None):
        return_val, _, _, _, _ = self.get_action_and_value(obs, world_params, competitors, play_hist, action=None, action_mask=action_mask, inference=inference, return_logits=return_logits, masking_params=masking_params)

        return return_val

    def get_action_and_value(self, obs, world_params, competitors, play_hist, action=None, action_mask=None, inference=False, return_logits=False, masking_params=None):
        # Get processed features of current state
        actor_vals, critic_vals, no_action_vals = self.state_processor(obs, world_params, competitors, play_hist, masking_params)  # Batch-size, # of features, # of countries

        # Flip presences as binary masking
        country_pres_mask = (1 - obs[:,0,:]).to(torch.bool)

        # Create additional mask for batch_processing
        max_num_countries = obs.size(2)

        if masking_params is not None:
            num_countries = (masking_params[:, 0] * 100).to(torch.int32)
        else:
            num_countries = (obs[:, 5, :] > 1e-05).sum(-1).to(torch.int32) + 1 # Use distance being positive as proxy for existing; +1 because home country is always 0

        # Create country mask
        range_tensor = torch.arange(max_num_countries).view(1, -1).to(obs.device)
        country_mask = range_tensor < num_countries.unsqueeze(-1)

        # Create action_batch_mask
        no_action_dummy = torch.ones(obs.size(0), 1).to(obs.device)

        # Replicate country mask for each existing entry mode and no_action too
        c_mask_mul = [country_mask for i in range(0, self.num_modes)]
        c_mask_mul.append(no_action_dummy)

        # Concatenate to create action_mask that masks out inexistant countries
        action_batch_mask = torch.cat(c_mask_mul, dim=-1)


        # If None Aggregation Type demands it, additionally mask out countries, where firm is already present
        if self.none_agg_type in [2,3,4,5]:
            country_mask_adj = country_mask & country_pres_mask
        else:
            country_mask_adj = country_mask


        # Calculate probabilities for each country and mode
        raw_logits = actor_vals  # Batch-size, # mode + nothing, # of countries

        # Multiply country probas with mode probas and stack on top of each other
        raw_active_logits = torch.cat([raw_logits[:, i, :] for i in range(0, raw_logits.size(1) - 1)], dim=-1)

        # Aggregate No Action Logits
        if self.none_agg_type in [0,2,3,4]:
            # Mask out invalid countries
            no_actions = ((raw_logits[:, -1, :] * country_mask_adj).sum(dim=-1, keepdims=True)
                          / (country_mask_adj.sum(dim=-1, keepdims=True) + + 1e-15))
        elif self.none_agg_type in [5,6]:
            # Mask out invalid countries
            no_actions = ((raw_logits[:, -1, :] * country_mask_adj).sum(dim=-1, keepdims=True)
                          / (country_mask_adj.sum(dim=-1, keepdims=True) + + 1e-15))

            # Get number of playable countries as log
            cardinality = torch.log(num_countries).unsqueeze(1)

            # Apply simple MLP to determine no action proba conditional on number of countries
            no_actions_input = torch.cat([no_actions, cardinality], dim=1)
            no_actions = self.none_mlp(no_actions_input)
        elif self.none_agg_type == 7:
            no_actions = no_action_vals[:,1].unsqueeze(1)
            raw_active_logits = raw_active_logits + no_action_vals[:,0].unsqueeze(1)
        elif self.none_agg_type == 8:
            no_actions = no_action_vals[:,1].unsqueeze(1)
        elif self.none_agg_type == 1:
            raise ValueError(f'None Aggregation Type: {self.none_agg_type} is outdated and no longer supported')
        else:
            raise ValueError(f'Unknown None Aggregation Type: {self.none_agg_type}')

        # Combine action mask and batch mask
        if action_mask is not None:
            action_mask = action_mask * action_batch_mask
        else:
            action_mask = torch.ones_like(action_batch_mask)

        # Apply calibration/biasing for the no action logit
        if self.no_act_calib == 0:
            pass
        elif self.no_act_calib == 1:
            # Calibrate based on number of countries
            no_actions = no_actions + torch.log(num_countries.unsqueeze(1) / self.assumed_num_c)
            pass
        elif self.no_act_calib == 2:
            # Calibrate based on number of allowed actions
            num_possible_actions = action_mask.sum(dim=-1, keepdims=True)

            no_actions = no_actions + torch.log(num_possible_actions / self.assumed_num_c)
        elif self.no_act_calib == 3:
            # Calibrate based on number of countries and modes
            no_actions = no_actions + torch.log(num_countries.unsqueeze(1) * self.num_modes / self.assumed_num_c)
            pass
        else:
            raise ValueError(f'Unknown No Action Calibration Type: {self.no_act_calib}')

        # Calibrate active action logits
        if self.action_calibration == 0:
            pass
        elif self.action_calibration == 1:
            mean_logit_exp = torch.exp(raw_active_logits).mean(dim=-1, keepdims=True)
            raw_active_logits = raw_active_logits + torch.log(
                (num_countries.unsqueeze(1) * mean_logit_exp) /
                (self.assumed_num_c * self.assumed_mean_logit_exp)
            )
            pass
        elif self.action_calibration == 2:
            relevant_logits_mean = ((torch.exp(raw_active_logits) * action_mask[:, :-1]).sum(dim=-1, keepdims=True)
                                    / torch.minimum(action_mask[:, :-1].sum(dim=-1, keepdims=True), torch.tensor(1.0)))
            num_possible_actions = action_mask.sum(dim=-1, keepdims=True)


            adjustment_val = torch.log(
                (num_possible_actions * relevant_logits_mean) /
                (self.assumed_num_c * self.assumed_mean_logit_exp)
            )

            adjustment_val = adjustment_val.masked_fill(torch.isnan(adjustment_val), -float('inf'))

            raw_active_logits = raw_active_logits + adjustment_val
        else:
            raise ValueError(f'Unknown Action Calibration Type: {self.action_calibration}')

        # Concatenate logits into final action space
        action_logits = torch.cat([raw_active_logits, no_actions + 1e-15], dim=-1)

        # Apply action mask
        if action_mask is not None:
            #probas += torch.log(action_mask)
            action_logits = action_logits.masked_fill(action_mask == 0, -1e9)

        # Apply logits to Categorical distribution
        probs = Categorical(logits=action_logits)

        # Calculate separate entropy correction if needed
        if self.none_agg_type in [3,4]:
            raw_logits_entr = actor_vals

            if self.none_agg_type == 4:
                raw_logits_entr[:,-1,:] /= max_num_countries

            raw_probas_entr = torch.cat([raw_logits_entr[:, i, :] for i in range(0, raw_logits_entr.size(1))], dim=-1)
            probas_entr = raw_probas_entr

            if action_mask is not None:
                extended_action_mask = torch.cat([action_mask[:, :-1], country_mask_adj], dim=-1)
                probas_entr += torch.log(extended_action_mask)


            # Add very small no action val to ensure there is always a possible action
            no_action_save = torch.ones(probas_entr.size(0), 1).to(probas_entr.device) * 1e-15
            probas_entr = torch.cat([probas_entr, no_action_save], dim=-1)
            probs_entropy = Categorical(logits=probas_entr)

        # If action is not set, sample from distribution
        if action is None:
            if not inference:  # If inference = False
                action = probs.sample()
            else:  # If inference = True
                action = torch.argmax(probs.probs, dim=-1)

        # Calculate log-prob of provided or sampled action
        log_prob = probs.log_prob(action)

        # Aggregate critic logits into value estimate if needed
        if self.attention_for_critic == 4:
            new_value = critic_vals
        else:
            new_value = ((critic_vals.squeeze(1) * country_mask).sum(dim=-1)
                          / country_mask.sum(dim=-1)).unsqueeze(1)

        # Apply entropy correction
        if self.none_agg_type in [3, 4]:
            base_entropy = probs_entropy.entropy()
            entropy_norm_factor = 1 / (torch.log(extended_action_mask.sum(dim=-1) + 1 + 1e-2))
        else:
            base_entropy = probs.entropy()
            entropy_norm_factor = 1 / (torch.log(action_mask.sum(dim=-1) + 1e-2))

        final_entropy = base_entropy * entropy_norm_factor

        # Determine main return object
        if return_logits==True:
            return_val =  probs.logits
        else:
            return_val = action

        return return_val, log_prob, final_entropy, new_value, probs.probs

    def to_dict(self):
        # Move tensors from to CPU
        state_cpu = {k: v.detach().cpu() for k, v in self.state_dict().items()}

        return {'config': self.config, 'state_dict': state_cpu}

    @classmethod
    def from_dict(cls, d):
        model = cls(**d['config'])

        if 'state_dict' in d.keys():
            model.load_state_dict(d["state_dict"])
        model.eval()
        return model

