import numpy as np
import pandas as pd
import copy
import torch

import yaml

import strategies.heuristic_agent as heuristic_agents
import firm_world
from itertools import product
from typing import Mapping, Sequence

FEATURIZER_REGISTRY = {}

def register_featurizer(version):
    def decorator(cls):
        FEATURIZER_REGISTRY[version] = cls()
        return cls
    return decorator

def get_featurizer(version):
    if version not in FEATURIZER_REGISTRY:
        raise ValueError(f"Unsupported version: {version}")
    return FEATURIZER_REGISTRY[version]


@register_featurizer("TCT")
class featurizer_TCT:
    def __init__(self):
        self.context_size = 36
        self.generic_context_component = 25
        self.obs_feature_size = 15
        self.comp_obs_feature_size = 15

    def batchify_obs(self, obs, device):
        """Converts observations to batch of torch tensors."""
        modified_obs = copy.deepcopy(obs)

        # convert to torch
        observations = {
            agent: torch.tensor(np.stack((self.featurize_observations(modified_obs[agent]['observation']['data'],
                                                                 modified_obs[agent]['observation']['lookup'],
                                                                 modified_obs[agent]['context']
                                                                 ),))).float().to(device)
            for agent in modified_obs}

        competitors = {
            agent: torch.tensor(np.stack((self.featurize_competitors(modified_obs[agent]['competitors']),))).float().to(device)
            for agent in modified_obs}

        play_hist = {agent: torch.tensor(np.stack((self.featurize_playhist(modified_obs[agent]['play_hist'], modified_obs[agent]['context']['num_years']),))).float().to(device)
                     for agent in modified_obs}

        action_mask = {
            agent: torch.tensor(np.stack((modified_obs[agent]['action_mask'],))).float().to(device)
            for agent in modified_obs}

        context = {
            agent: torch.tensor(np.stack((self.featurize_context(modified_obs[agent]['context'], modified_obs[agent]['observation']),))).float().to(device)
            for agent in modified_obs}

        return observations, competitors, play_hist, action_mask, context


    def featurize_playhist(self, play_hist: dict, game_length: int):
        playhist_features = []

        # Extract data and column lookup
        play_hist_data = play_hist['data']
        lookup = play_hist['lookup']

        # Iterate through all competitors
        for agent, info in play_hist_data.items():
            new_shape = (info["observation"].shape[0] * 2,) + (self.comp_obs_feature_size,)
            full_aray = np.empty(new_shape)

            # Featurize all observations
            all_features = self.featurize_observations(info["observation"], lookup)

            # Get indices of countries not present
            not_present_indices = info["observation"][:,lookup['presence'],:]==0
            not_present_indices = not_present_indices[:, np.newaxis, :]

            all_features_adjusted = all_features * not_present_indices
            mean_scores = all_features_adjusted.sum(axis=2) / np.maximum(not_present_indices.sum(axis=2),1)


            # Get chosen countries - replace with 0 if no country chosen to avoid indexing error
            adj_indices = np.where(info['country_choice']==-10000, 0, info['country_choice'])
            num_rows = all_features.shape[0]
            selected_features = all_features[np.arange(num_rows), :, adj_indices]

            # Adjust the no action cases
            selected_features[info['country_choice']==-10000, :] = np.ones_like(selected_features[0,:]) * -1

            # Add missing flag
            missing_flag = np.array(info['country_choice'] == -10000, dtype=int)
            selected_features = np.concatenate((selected_features, missing_flag[:,np.newaxis]), axis=1)

            # Create obs flag
            obs_flag = np.ones(mean_scores.shape[0]) * -1
            obs_features = np.concatenate((mean_scores, obs_flag[:,np.newaxis]), axis=1)

            # Create combined array
            full_aray[0::2] = obs_features
            full_aray[1::2] = selected_features

            # Append to list
            playhist_features.append(full_aray)

        # Create full array
        playhist_features = np.stack(playhist_features)

        return playhist_features


    def featurize_competitors(self, competitors: dict):
        competitor_features = []

        # Extract data and column lookup
        comp_data = competitors['data']
        lookup = competitors['lookup']

        # Iterate through all competitors
        for competitor in comp_data:
            # Featurize observations
            features = self.featurize_observations(comp_data[competitor], lookup)
            one_flag = np.ones(shape=(1, features.shape[1]))

            full_features = np.concatenate((features, one_flag), axis=0)
            competitor_features.append(full_features)

        # Combine obs from all comeptitors
        competitor_features = np.stack(competitor_features)

        return competitor_features


    def featurize_observations(self, observations, lookup, context: dict = None):
        squeezed_dimensions = False

        # Create new dim if necessary, to handle both stacked observations and single observations
        if observations.ndim == 2:
            working_obs = observations[np.newaxis, :, :]
            squeezed_dimensions = True
        else:
            working_obs = observations

        if context is None:
            # Calculate market size mean and std for scaling
            market_mean = working_obs[:,lookup['current_market_size'],:].mean(axis=-1)
            market_std = working_obs[:,lookup['current_market_size'],:].std(axis=-1)

            # If Std is Zero, use -10000 as array is likely a placeholder array
            market_std = np.where(market_std == 0, -10000, market_std)

            market_mean = market_mean[:, np.newaxis]
            market_std = market_std[:, np.newaxis]

        else:
            market_mean = 0
            market_std = context['WOS_cost'] * context['saving_rate']

        # Create empty array for newly calculated features
        req_size = self.obs_feature_size if 'previous_profit' in lookup else self.comp_obs_feature_size - 1
        new_features = np.zeros(shape=(working_obs.shape[0], req_size, working_obs.shape[2]), dtype=working_obs.dtype)

        # Calculate features
        new_features[:, 0, :] = working_obs[:, lookup['presence'], :]
        new_features[:, 1, :] = working_obs[:, lookup['presence_duration'], :] / 100
        new_features[:, 2, :] = working_obs[:, lookup['competitor_presence'], :]
        new_features[:, 3, :] = working_obs[:, lookup['commitment'], :]
        new_features[:, 4, :] = (working_obs[:,lookup['current_market_size'],:] - market_mean) / market_std
        new_features[:, 5, :] = working_obs[:, lookup['distance'], :]
        new_features[:, 6, :] = working_obs[:, lookup['govern_qual'], :]
        new_features[:, 7, :] = working_obs[:, lookup['LoF'], :]
        new_features[:, 8, :] = working_obs[:, lookup['app_local_experience'], :]
        new_features[:, 9, :] = working_obs[:, lookup['curr_avail_partn_count'], :] / 10
        new_features[:,10, :] = working_obs[:, lookup['curr_avail_partn_count'], :] / working_obs[:, lookup['ori_avail_partn_count'], :]
        new_features[:,11,:] = working_obs[:, lookup['current_market_size']].argsort(axis=-1) / working_obs.shape[-1]
        new_features[:,12,:] = working_obs[:, lookup['govern_qual']].argsort(axis=-1) / working_obs.shape[-1]
        new_features[:,13,:] = working_obs[:, lookup['distance']].argsort(axis=-1) / working_obs.shape[-1]

        if 'previous_profit' in lookup:
            new_features[:, 14, :] = (working_obs[:,lookup['previous_profit'],:] - market_mean) / market_std


        # Reshape back if adjusted originally
        if squeezed_dimensions:
            new_features = np.squeeze(new_features, axis=0)

        return new_features


    def featurize_context(self, context: dict, observations: dict):
        context_features = [0] * self.context_size

        market_mean = observations['data'][observations['lookup']['current_market_size']].mean()
        market_std = observations['data'][observations['lookup']['current_market_size']].std()

        # Features usable in a generic way (player/ year agnostic)
        context_features[0] = (context['num_countries'] / 100)
        context_features[1] = (context['num_agents'] / 10)

        context_features[2] = (context['curr_year'] / 100)

        context_features[3] = (context['num_years'] / 100)

        # How far advanced are we in the game relatively
        context_features[4] = (context['curr_year'] / context['num_years'])

        # How much of the game is left relatively - Squared to emphasize early rounds in the game
        context_features[5] = ((1 - context['curr_year'] / context['num_years']) ** 2)

        context_features[6] = (context['peak_y_in_ib'] / 100)
        context_features[7] = (context['fma'] / 100)

        context_features[8] = ((context['WOS_cost'] - market_mean) / market_std)
        context_features[9] = ((context['JV_cost'] - market_mean) / market_std)

        context_features[10] = (context['sigma'])
        context_features[11] = (context['saving_rate'])

        context_features[12] = (context['exp_int_uncert_power'])
        context_features[13] = (context['exp_comp_power'])
        context_features[14] = (context['local_global_exch_fact'])

        context_features[15] = (context['LoF_strength'])
        context_features[16] = (context['LoF_decay'])

        context_features[17] = (context['comp_int'])

        context_features[18] = (context['brand_power'])
        context_features[19] = (context['brand_degradation'])

        context_features[20] = (context['partner_scaling_factor'])
        context_features[21] = (context['loc_partn_int_uncert_power'])
        context_features[22] = (context['JV_local_mitigation'])

        context_features[23] = (context['int_uncert_power'])

        # How much does better partner availability help with internal uncertainty
        context_features[24] = (context['partner_scaling_factor'] * context['loc_partn_int_uncert_power'])

        # Features not usaable in a generic way (player or year specific)

        context_features[25] = (context['exp'])
        context_features[26] = (context['mean_LoF_size'])
        context_features[27] = (context['brand_value'])

        # How much is current capital compared to WOS as baseline action (Ingore higher than 5 - just means plentry of money)
        context_features[28] = (np.minimum(context['cumu_profit'] / context['WOS_cost'], 3))

        # Can WOS be affored binaray
        context_features[29] = (1 if context['cumu_profit'] >= context['WOS_cost'] else 0)

        # Can JV be affored binaray
        context_features[30] = (1 if context['cumu_profit'] >= context['JV_cost'] else 0)

        # Current experience relative to importatance for internal uncertainty
        context_features[31] = (context['exp'] * context['exp_int_uncert_power'])

        # Relevance of brand_value given compeition and brand effectiveness
        context_features[32] = (context['comp_int'] * context['brand_power'] * context['brand_value'])

        # Danger of losing brand value
        context_features[33] = (context['comp_int'] * context['brand_power'] * context['brand_value'] * context['brand_degradation'])

        # Relevance of each countries LoF if entered through JV
        context_features[34] = (context['mean_LoF_size'] * context['JV_local_mitigation'])

        # Current wealth share of player
        context_features[35] = context['wealth_share']

        return context_features


@register_featurizer("ROT")
class featurizer_ROT:
    def __init__(self):
        self.context_size = 44
        self.generic_context_component = 33
        self.obs_feature_size = 18
        self.comp_obs_feature_size = 17

    def batchify_obs(self, obs, device):
        """Converts observations to batch of torch tensors."""

        modified_obs = copy.deepcopy(obs)

        # convert to torch
        observations = {
            agent: torch.tensor(np.stack((self.featurize_observations(modified_obs[agent]['observation']['data'],
                                                                 modified_obs[agent]['observation']['lookup'],
                                                                 modified_obs[agent]['context']
                                                                 ),))).float().to(device)
            for agent in modified_obs}

        competitors = {
            agent: torch.tensor(np.stack((self.featurize_competitors(modified_obs[agent]['competitors']),))).float().to(device)
            for agent in modified_obs}

        play_hist = {agent: torch.tensor(np.stack((self.featurize_playhist(modified_obs[agent]['play_hist'], modified_obs[agent]['context']['num_years']),))).float().to(device)
                     for agent in modified_obs}

        action_mask = {
            agent: torch.tensor(np.stack((modified_obs[agent]['action_mask'],))).float().to(device)
            for agent in modified_obs}

        context = {
            agent: torch.tensor(np.stack((self.featurize_context(modified_obs[agent]['context'], modified_obs[agent]['observation']),))).float().to(device)
            for agent in modified_obs}


        return observations, competitors, play_hist, action_mask, context


    def featurize_playhist(self, play_hist: dict, game_length: int):
        playhist_features = []

        # Extract data and column lookup
        play_hist_data = play_hist['data']
        lookup = play_hist['lookup']

        # Iterate through all competitors
        for agent, info in play_hist_data.items():
            new_shape = (info["observation"].shape[0] * 2,) + (self.comp_obs_feature_size,)
            full_aray = np.empty(new_shape)

            # Featurize all observations
            all_features = self.featurize_observations(info["observation"], lookup)

            # Get indices of countries not present
            not_present_indices = info["observation"][:,lookup['presence'],:]==0
            not_present_indices = not_present_indices[:, np.newaxis, :]

            all_features_adjusted = all_features * not_present_indices
            mean_scores = all_features_adjusted.sum(axis=2) / np.maximum(not_present_indices.sum(axis=2),1)

            # Get chosen countries - replace with 0 if no country chosen to avoid indexing error
            adj_indices = np.where(info['country_choice']==-10000, 0, info['country_choice'])
            num_rows = all_features.shape[0]
            selected_features = all_features[np.arange(num_rows), :, adj_indices]

            # Adjust the no action cases
            selected_features[info['country_choice']==-10000, :] = np.ones_like(selected_features[0,:]) * -1

            # Add mode indicator
            mode_indicator = np.array(info['mode_choice'])
            selected_features = np.concatenate((selected_features, mode_indicator[:, np.newaxis]), axis=1)

            # Create obs flag (used as equivalent of mode indicator)
            obs_flag = np.ones((mean_scores.shape[0], 1)) * -1
            obs_features = np.concatenate((mean_scores, obs_flag), axis=1)

            # Create combined array
            full_aray[0::2] = obs_features
            full_aray[1::2] = selected_features

            # Append to list
            playhist_features.append(full_aray)

        # Create full array
        playhist_features = np.stack(playhist_features)

        return playhist_features


    def featurize_competitors(self, competitors: dict):
        competitor_features = []

        # Extract data and column lookup
        comp_data = competitors['data']
        lookup = competitors['lookup']

        # Iterate through all competitors
        for competitor in comp_data:
            # Featurize observations
            features = self.featurize_observations(comp_data[competitor], lookup)
            one_flag = np.ones(shape=(1, features.shape[1]))

            full_features = np.concatenate((features, one_flag), axis=0)
            competitor_features.append(full_features)

        # Combine obs from all comeptitors
        competitor_features = np.stack(competitor_features)

        return competitor_features


    def featurize_observations(self, observations, lookup, context: dict = None):
        squeezed_dimensions = False

        # Create new dim if necessary, to handle both stacked observations and single observations
        if observations.ndim == 2:
            working_obs = observations[np.newaxis, :, :]
            squeezed_dimensions = True
        else:
            working_obs = observations

        if context is None:
            # Calculate market size mean and std for scaling
            market_mean = working_obs[:,lookup['current_market_size'],:].mean(axis=-1)
            market_std = working_obs[:,lookup['current_market_size'],:].std(axis=-1)

            # If Std is Zero, use -10000 as array is likely a placeholder array
            market_std = np.where(market_std == 0, -10000, market_std)

            market_mean = market_mean[:, np.newaxis]
            market_std = market_std[:, np.newaxis]

        else:
            market_mean = 0
            market_std = context['WOS_cost'] * context['saving_rate']

        # Create empty array for newly calculated features
        req_size = self.obs_feature_size if 'previous_profit' in lookup else self.comp_obs_feature_size - 1
        new_features = np.zeros(shape=(working_obs.shape[0], req_size, working_obs.shape[2]), dtype=working_obs.dtype)

        # Calculate features
        new_features[:, 0, :] = working_obs[:, lookup['presence'], :]
        new_features[:, 1, :] = working_obs[:, lookup['presence_duration'], :] / 100
        new_features[:, 2, :] = working_obs[:, lookup['competitor_presence'], :]
        new_features[:, 3, :] = working_obs[:, lookup['commitment'], :]
        new_features[:, 4, :] = (working_obs[:,lookup['current_market_size'],:] - market_mean) / market_std
        new_features[:, 5, :] = working_obs[:, lookup['distance'], :]
        new_features[:, 6, :] = working_obs[:, lookup['govern_qual'], :]
        new_features[:, 7, :] = working_obs[:, lookup['LoF'], :]
        new_features[:, 8, :] = working_obs[:, lookup['app_local_experience'], :]
        new_features[:, 9, :] = working_obs[:, lookup['curr_avail_partn_count'], :] / 10
        new_features[:,10, :] = working_obs[:, lookup['curr_avail_partn_count'], :] / working_obs[:, lookup['ori_avail_partn_count'], :]
        new_features[:,11,:] = working_obs[:, lookup['current_market_size']].argsort(axis=-1) / working_obs.shape[-1]
        new_features[:,12,:] = working_obs[:, lookup['govern_qual']].argsort(axis=-1) / working_obs.shape[-1]
        new_features[:,13,:] = working_obs[:, lookup['distance']].argsort(axis=-1) / working_obs.shape[-1]
        new_features[:,14,:] = working_obs[:, lookup['option_premium'], :]
        new_features[:, 15, :] = working_obs[:, lookup['option_premium_annual'], :]

        if 'previous_profit' in lookup:
            new_features[:, 16, :] = (working_obs[:,lookup['previous_profit'],:] - market_mean) / market_std

        if 'option_expiry_t'  in lookup:
            new_features[:, 17, :] = working_obs[:, lookup['option_expiry_t'], :] / 10

        # Reshape back if adjusted originally
        if squeezed_dimensions:
            new_features = np.squeeze(new_features, axis=0)

        return new_features


    def featurize_context(self, context: dict, observations: dict):
        context_features = [0] * self.context_size

        market_mean = observations['data'][observations['lookup']['current_market_size']].mean()
        market_std = observations['data'][observations['lookup']['current_market_size']].std()

        total_rounds_index = context['curr_year'] * context['num_sub_rounds'] + (context['curr_sub_round']-1)
        total_rounds = (context['num_years'] * context['num_sub_rounds'])

        # Features usable in a generic way (player/ year agnostic)
        context_features[0] = (context['num_countries'] / 100)
        context_features[1] = (context['num_agents'] / 10)

        context_features[2] = (total_rounds_index / 100)
        context_features[3] = (context['curr_year'] / 100)
        context_features[4] = (context['curr_sub_round'] / 100)

        context_features[5] = (total_rounds / 100)
        context_features[6] = (context['num_years'] / 100)
        context_features[7] = (context['num_sub_rounds'] / 100)

        # How far advanced are we in the game relatively
        context_features[8] = (total_rounds_index / total_rounds)
        context_features[9] = (context['curr_year'] / context['num_years'])
        context_features[10] = (context['curr_sub_round'] / context['num_sub_rounds'])

        # How much of the game is left relatively - Squared to emphasize early rounds in the game
        context_features[11] = ((1 - context['curr_year'] / context['num_years']) ** 2)

        context_features[12] = (context['peak_y_in_ib'] / 100)
        context_features[13] = (context['fma'] / 100)

        context_features[14] = ((context['WOS_cost'] - market_mean) / market_std)
        context_features[15] = ((context['JV_cost'] - market_mean) / market_std)

        context_features[16] = (context['sigma'])
        context_features[17] = (context['saving_rate'])

        context_features[18] = (context['exp_int_uncert_power'])
        context_features[19] = (context['exp_comp_power'])
        context_features[20] = (context['local_global_exch_fact'])

        context_features[21] = (context['LoF_strength'])
        context_features[22] = (context['LoF_decay'])

        context_features[23] = (context['comp_int'])

        context_features[24] = (context['brand_power'])
        context_features[25] = (context['brand_degradation'])

        context_features[26] = (context['partner_scaling_factor'])
        context_features[27] = (context['loc_partn_int_uncert_power'])
        context_features[28] = (context['JV_local_mitigation'])

        context_features[29] = (context['int_uncert_power'])

        # How much does better partner availability help with internal uncertainty
        context_features[30] = (context['partner_scaling_factor'] * context['loc_partn_int_uncert_power'])

        # Option premium in world
        context_features[31] = (context['option_premium_base'])
        context_features[32] = (context['option_duration'] / 10)

        # Features not usaable in a generic way (player or year specific)
        context_features[33] = (context['exp'])
        context_features[34] = (context['mean_LoF_size'])
        context_features[35] = (context['brand_value'])

        # How much is current capital compared to WOS as baseline action (Ingore higher than 5 - just means plentry of money)
        context_features[36] = (np.minimum(context['cumu_profit'] / context['WOS_cost'], 3))

        # Can WOS be affored binaray
        context_features[37] = (1 if context['cumu_profit'] >= context['WOS_cost'] else 0)

        # Can JV be affored binaray
        context_features[38] = (1 if context['cumu_profit'] >= context['JV_cost'] else 0)

        # Current experience relative to importatance for internal uncertainty
        context_features[39] = (context['exp'] * context['exp_int_uncert_power'])

        # Relevance of brand_value given compeition and brand effectiveness
        context_features[40] = (context['comp_int'] * context['brand_power'] * context['brand_value'])

        # Danger of losing brand value
        context_features[41] = (context['comp_int'] * context['brand_power'] * context['brand_value'] * context['brand_degradation'])

        # Relevance of each countries LoF if entered through JV
        context_features[42] = (context['mean_LoF_size'] * context['JV_local_mitigation'])

        # Current wealth share of player
        context_features[43] = context['wealth_share']

        return context_features



def batchify(x, device, rl_agent):
    """Converts PZ style returns to batch of torch arrays."""

    # convert to torch
    x = torch.tensor(x[rl_agent]).to(device)

    return x


def unbatchify(x):
    """Converts np array to PZ style arguments."""

    actions = {agent: x[agent].cpu().numpy()[0] if type(x[agent]) == torch.Tensor else x[agent] for agent in x}

    return actions


def apply_padding(base_array, max_size, nmbr_modes, padding_value: int = -1, extra_action: bool = False):
    """Applies padding to np array to make smaller worlds compatible with larger NN"""
    # Calculate number of countries in current firm_world
    val = (base_array.size(1) - extra_action) / nmbr_modes
    actual_size = int(val)
    batch_size = base_array.size(0)

    # Check validity
    if val != actual_size:
        raise ValueError(f'Length of base array cannot be resolved to valid integer')
    if actual_size > max_size:
        raise ValueError(f'Base array is larger than provided max size')

    # Create padding for each mode from original to max length of countries with desired padding_value
    new_array = torch.ones([batch_size, max_size * nmbr_modes + extra_action]) * padding_value

    for i in range(0, nmbr_modes):
        new_array[:, (max_size * i):(max_size * i + actual_size)] = base_array[:, (actual_size * i):(actual_size * (i + 1))]

    # If array contains a field for no_action, keep original value
    if extra_action:
        new_array[:, -1] = base_array[:, -1]

    return new_array

def play_full_game(env, agents, device, store_obs: bool = False):
    # For storing all agent actions
    agent_actions = {a: None for a in env.possible_agents}

    result_dict = {}
    result_dict['cumu_rewards'] = {a: 0 for a in env.possible_agents}
    result_dict['final_rewards'] = {a: None for a in env.possible_agents}
    result_dict['final_wealths'] = {a: None for a in env.possible_agents}
    result_dict['active_action_count'] = {a: {'WOS': 0, 'JV': 0, 'JV_Opt': 0, 'Exit': 0, 'Nothing': 0} for a in env.possible_agents}

    featurizer = get_featurizer(env.version)

    obs, infos = env.reset()

    steps = 0
    terms = [False]
    truncs = [False]
    rewards = {a: 0 for a in env.possible_agents}

    if store_obs:
        all_obs = {agent: {'next_obs': [],
                   'next_competitors': [],
                   'next_playhist': [],
                   'action_mask': [],
                   'context': [],
                   } for agent in env.possible_agents}

    # The state -> action -> reward, next-state loop
    while not any(terms) and not any(truncs):

        # Convert observations to torch tensors and get the action and
        next_obs, next_competitors, next_playhist, action_mask, context = featurizer.batchify_obs(obs, device)

        if store_obs:
            for agent in env.possible_agents:
                all_obs[agent]['next_obs'].append(next_obs[agent])
                all_obs[agent]['next_competitors'].append(next_competitors[agent])
                all_obs[agent]['next_playhist'].append(next_playhist[agent])
                all_obs[agent]['action_mask'].append(action_mask[agent])
                all_obs[agent]['context'].append(context[agent])


        # Get actions for  all agent
        for agent in env.possible_agents:
            # Check type of agent to supply required data correctly
            if agents[agent].agent_type == 'RL':
                agent_actions[agent] = agents[agent].get_action(
                    next_obs[agent], context[agent], next_competitors[agent], next_playhist[agent],
                    action_mask=action_mask[agent], inference=True)
            elif agents[agent].agent_type == 'static':
                agent_actions[agent] = agents[agent].get_action(
                    obs[agent]['observation'], obs[agent]['context'], obs[agent]['competitors'],
                    obs[agent]['play_hist'],
                    action_mask=obs[agent]['action_mask'])
            elif agents[agent].agent_type == 'MCTS':
                agent_actions[agent] = agents[agent].get_action(env, obs, rewards, infos, agent, truncs)
            elif agents[agent].agent_type == 'LLM':
                agent_actions[agent] = agents[agent].get_action(
                    obs[agent]['observation'], obs[agent]['context'], obs[agent]['competitors'],
                    obs[agent]['play_hist'],
                    action_mask=obs[agent]['action_mask'],
                    game_id = env.id, game_version = env.version, modes = env.entry_mode_index)
            else:
                print('Error. Unknown agent type!')

            # Check if action is not the do nothing action
            mode = agent_actions[agent] // env.countries

            if mode == 0:
                result_dict['active_action_count'][agent]['WOS'] += 1
            elif mode == 1:
                result_dict['active_action_count'][agent]['JV'] += 1
            elif mode == 2:
                result_dict['active_action_count'][agent]['JV_Opt'] += 1
            elif mode == 3:
                result_dict['active_action_count'][agent]['Exit'] += 1
            elif mode == 4:
                result_dict['active_action_count'][agent]['Nothing'] += 1
            else:
                pass

            #if agent_actions[agent] != env.countries * 2:
            #    active_action_count[agent] += 1

        obs, rewards, terms, truncs, infos = env.step(unbatchify(agent_actions))
        terms = [terms[a] for a in terms]
        truncs = [truncs[a] for a in truncs]

        for a in env.possible_agents:
            result_dict['cumu_rewards'][a] += rewards[a]

        steps += 1

    # Store the final wealth and rewards in the respective list
    for a in env.possible_agents:
        result_dict['final_wealths'][a] = infos[a]
        result_dict['final_rewards'][a] = rewards[a]

    for agent in agents.values():
        if agent.agent_type == 'LLM':
            agent.reset_chat_history()

    # If store_obs is true conactatenate the list of tensors and save
    if store_obs:
        for agent in all_obs.keys():
            for key, data in all_obs[agent].items():
                all_obs[agent][key] = torch.cat(data, dim=0).cpu()

        # Use env path for saving
        if env.path is not None:
            torch.save(all_obs, env.path / f'{env.id}_obs.pt')
        else:
            raise UserWarning('Store Obs was set to true, but no environment path is set - obs will not be stored')

    return result_dict

def evaluate(env, agents, tested_agent, device, benchmark_agent=None, store_obs: bool = False):

    evaluations = ['baseline', 'benchmark']

    if benchmark_agent is None:
        Heuristic_Agent = heuristic_agents.get_heuristic_agent_class(env.version)
        benchmark_agent = Heuristic_Agent(device=device)

    # Initialize dict to store result metrics from playthroughs
    results_dict_full = {}

    # Create duplicate dict of agents so that swapping of policies does not affect main dict
    all_agents = {agent: policy for agent, policy in agents.items()}

    # Put agents in evaluation mode
    for policy in all_agents.values():
        if policy.agent_type == 'RL':
            policy.eval()

    # Remember original policy for tested agent
    original_agent = all_agents[tested_agent]

    # Store original env id
    original_id = env.id

    # Go through evaluations
    for eval_type in evaluations:
        # Insert original or benchmark agent, depending on evaluation
        if eval_type == 'baseline':
            all_agents[tested_agent] = original_agent
        else:
            all_agents[tested_agent] = benchmark_agent
            env.id = f'{original_id}_benchmark'

        # Play full game with set of agents
        results_dict = play_full_game(env, all_agents, device, store_obs)

        # Store the cumulative profits in the respective list
        for metric in results_dict.keys():
            # Create new dict for metric if not existing
            if metric not in results_dict_full.keys():
                results_dict_full[metric] = {}

            for a in results_dict[metric].keys():
                results_dict_full[metric][a + '-' + eval_type] = results_dict[metric][a]

    # Restore original environment id
    env.id = original_id

    return results_dict_full


def evaluate_envs(world_batch, agents, tested_agents, device = 'cpu',
                  FirmWorldVersion: str = 'TCT',
                  benchmark_agent = None,
                  aggregate_agents = False,
                  store_obs: bool = False,
                  print_details = False,
                  print_profit_metrics = False,
                  print_reward_metrics = False,
                  print_sub_scores = False):
    """
    Evaluates performance across a batch of worlds.

    agents: Dict of agent instances to use for the respective player position.
    tested_agents: List of player positions, which should be evaluated.
    aggregate_agents: Boolean whether to treat all tested agents as a single instance when calculating aggregate metrics.

    Returns aggregate metrics for each tested agent and results for each world.
    """
    results_list = []

    # FirmWorld Class to use in case FirmWorld objects still need to be created
    FirmWorldEnv = firm_world.get_simulation_class(FirmWorldVersion)

    # Iterate through trained worlds
    for ind, env in enumerate(world_batch):
        # Check if env is a config dict only - in that case initialize the actual environment
        if isinstance(env, dict):
            env = FirmWorldEnv(**env)

        # test all agents in tested agents, but only if they exist in the environment
        agents_to_check = [agent for agent in tested_agents if agent in env.possible_agents]

        for agent in agents_to_check:
            eval_results = evaluate(env=env, agents=agents, tested_agent=agent, device=device, benchmark_agent=benchmark_agent, store_obs=store_obs)

            if print_details:
                print("")
                print(f"Final Wealth performance for {agent} on world {ind} at {eval_results['final_wealths'][f'{agent}-baseline'] / eval_results['final_wealths'][f'{agent}-benchmark'] * 100:.2f}%")
                print(f"Final Reward performance for {agent} on world {ind} at {eval_results['final_rewards'][f'{agent}-baseline'] / eval_results['final_rewards'][f'{agent}-benchmark'] * 100:.2f}%")
                print(f"Final Rewards at {eval_results['final_rewards'][f'{agent}-baseline']} (Agent)")

            results_list.append(
                {'countries': env.countries, 'seed': env.seed, 'num_firms': env.num_firms, 'num_years': env.years,
                 'tested_agent': agent,
                 'baseline_wealths': eval_results['final_wealths'][f"{agent}-baseline"],
                 'benchmark_wealths': eval_results['final_wealths'][f"{agent}-benchmark"],
                 'baseline_rewards': eval_results['final_rewards'][f"{agent}-baseline"],
                 'benchmark_rewards': eval_results['final_rewards'][f"{agent}-benchmark"]
                 })

    # Print line break after all world details if printed
    if print_details:
        print('\n')

    # Print if set
    if print_profit_metrics or print_reward_metrics:
        print('Summary:')

    # Condense results
    results_df = pd.DataFrame(results_list)

    # Calculate aggregate metrics
    result_metrics = {}

    # Create list to calculate results by world level
    lookup_list = [{'list_ref': ['__all__'], 'col_name': 'all_worlds', 'text_name': 'all_worlds'},
                   {'list_ref': results_df['countries'].unique(), 'col_name': 'countries', 'text_name': 'countries'},
                   {'list_ref': results_df['num_firms'].unique(), 'col_name': 'num_firms', 'text_name': 'agents'},
                   {'list_ref': results_df['num_years'].unique(), 'col_name': 'num_years', 'text_name': 'years'}
                   ]

    for agent in tested_agents:
        if aggregate_agents:
            subset_agent = results_df
            metric_owner = 'all_agents'
        else:
            subset_agent = results_df[results_df['tested_agent'] == agent]
            metric_owner = agent
            if subset_agent.empty:
                result_metrics[metric_owner] = {}
                continue

        result_metrics[metric_owner] = {}

        for param_set in lookup_list:
            result_metrics[metric_owner][param_set['col_name']] = {}
            for target_value in param_set['list_ref']:
                if param_set['col_name'] == 'all_worlds':
                    subset = subset_agent
                else:
                    subset = subset_agent[subset_agent[param_set['col_name']] == target_value]

                if subset.empty:
                    result_metrics[metric_owner][param_set['col_name']][target_value] = {}
                    continue

                metrics = {}

                # Calculate total performance lead
                metrics['total_wealth_ratio'] = subset['baseline_wealths'].sum() / subset['benchmark_wealths'].sum() * 100
                metrics['total_reward_ratio'] = subset['baseline_rewards'].sum() / subset['benchmark_rewards'].sum() * 100

                # Calculate average performance lead
                metrics['mean_wealth_ratio'] = (subset['baseline_wealths'] / subset['benchmark_wealths']).mean() * 100
                metrics['mean_reward_ratio'] = (subset['baseline_rewards'] / subset['benchmark_rewards']).mean() * 100

                # Calculate geometric mean performance lead
                metrics['geo_wealth_ratio'] = np.exp(np.log((subset['baseline_wealths'] / subset['benchmark_wealths'])).mean()) * 100
                metrics['geo_reward_ratio'] = np.exp(np.log((subset['baseline_rewards'] / subset['benchmark_rewards'])).mean()) * 100

                # Calculate win outperformance rates
                metrics['wealth_outperf_rate'] = (subset['baseline_wealths'] > subset['benchmark_wealths']).mean() * 100
                metrics['reward_outperf_rate'] = (subset['baseline_rewards'] > subset['benchmark_rewards']).mean() * 100

                # Number of games evaluated
                metrics['game_count'] = len(subset)

                # Mean profits and rewards
                metrics['mean_wealths'] = subset['baseline_wealths'].mean()
                metrics['mean_rewards'] = subset['baseline_rewards'].mean()

                # Store result metrics
                result_metrics[metric_owner][param_set['col_name']][target_value] = metrics

                # If loop is at main results or if sub scores should be printed
                if (param_set['col_name'] == 'all_worlds') or print_sub_scores:
                    result_set = result_metrics[metric_owner][param_set['col_name']][target_value]

                    if print_profit_metrics or print_reward_metrics:
                        print('\n')

                    if print_profit_metrics:
                        print(f"Wealths {metric_owner}, {param_set['text_name']} == {target_value} | "
                              f"Ratio of Sums: {result_set['total_wealth_ratio']:.2f}% ; "
                              f"Mean of Ratios: {result_set['mean_wealth_ratio']:.2f}% ; "
                              f"Geo Mean of Ratios: {result_set['geo_wealth_ratio']:.2f}% ; "
                              f"Outperformance Rate: {result_set['wealth_outperf_rate']:.2f}%")

                    if print_reward_metrics:
                        print(f"Rewards {metric_owner}, {param_set['text_name']} == {target_value} | "
                              f"Ratio of Sums: {result_set['total_reward_ratio']:.2f}% ; "
                              f"Mean of Ratios: {result_set['mean_reward_ratio']:.2f}% ; "
                              f"Geo Mean of Ratios: {result_set['geo_reward_ratio']:.2f}% ; "
                              f"Outperformance Rate: {result_set['reward_outperf_rate']:.2f}%")

        # Break loop if agents are aggregated
        if aggregate_agents:
            break

    # Separate main and sub scores
    main_scores = {}
    sub_scores = {}

    for agent in result_metrics.keys():
        # Remove main score from result dict and assign to new dict
        main_score = result_metrics[agent].pop('all_worlds')
        main_scores[agent] = main_score['__all__']

        # Separately store sub_scores too
        sub_scores[agent] = result_metrics[agent]

    return main_scores, sub_scores, results_df


def create_world_batch(num_countries: list, num_years: list, num_firms: list,
                       num_seeds: int,
                       FirmWorldVersion: str,
                       create_objects: bool = True,
                       start_seed: int = 0, reuse_seeds: bool = False,
                       data_dict: Mapping[str, int | float | Sequence[float]] = {},
                       reward_type='PROFIT_RATIO_REWARD',
                       save_results: bool = False,
                       output_path: str = None,
                       use_config_as_id: bool = False
                       ):
    """
    Creates Environment Objects based on factorial of input parameters.

    Return List of Environment Objects and List of Config Tuples

    """

    # Get FirmWorld Class based on simulation verison
    FirmWorldEnv = firm_world.get_simulation_class(FirmWorldVersion)

    world_configs_raw = []

    if reuse_seeds:
        # Create single seed range that is reused for each combination of countries, years, firms
        all_seeds = list(range(start_seed, start_seed + num_seeds))

        for countries, firms, years, seed in product(num_countries, num_years, num_firms, all_seeds):
            world_configs_raw.append((countries, firms, years, seed))
    else:
        # Get all possible world combinations that were provided
        base_configs = list(product(num_countries, num_years, num_firms))

        # Create seed list: For each factor combination, use the number of specified seeds
        all_seeds = list(range(start_seed, start_seed + len(base_configs) * num_seeds))

        # Expand the base_config seed list with the specified number of seeds
        for i, base_config in enumerate(base_configs):
            seed_slice = all_seeds[i * num_seeds: (i + 1) * num_seeds]
            for seed in seed_slice:
                world_configs_raw.append((*base_config, seed))


    # Create list of envs and configs
    world_batch = []
    world_batch_configs = []

    for index, config in enumerate(world_configs_raw):
        id = None
        if use_config_as_id:
            id = f'{config[0]}_{config[1]}_{config[2]}_{config[3]}'

        world_config = dict(
            num_countries=config[0],
            num_years=config[1],
            num_firms=config[2],
            seed=config[3],
            data_dict=data_dict,
            reward_type=reward_type,
            path=output_path, save_results=save_results, id = id
        )

        world_batch_configs.append(world_config)

        # Only create firmworld objects if specified - large batches could cause memory issues
        if create_objects:
            world_batch.append(FirmWorldEnv(**world_config))

    return world_batch, world_batch_configs


class EarlyStopping:
    def __init__(self, patience=5, delta=0.0, mode='min', smoothing_window: int = 0):
        self.patience = patience
        self.delta = delta
        self.mode = mode
        self.smoothing_window = smoothing_window

        self.best_score = None # best raw score
        self.best_smoothed = None  # best *smoothed* score
        self.counter = 0
        self.early_stop = False
        self.best_model = None

        self.score_history = []

    def _is_improvement(self, current, best):
        if self.mode == 'min':
            return current < best - self.delta
        else:
            return current > best + self.delta

    def _smoothed_score(self):
        """Return moving average over last smoothing_window scores, or last score if no smoothing."""
        if self.smoothing_window > 0:
            if len(self.score_history) < self.smoothing_window:
                return None  # not enough history yet
            window = self.score_history[-self.smoothing_window:]
            return float(np.mean(window))
        return float(self.score_history[-1])

    def __call__(self, current_score, model):
        new_best = False

        # record score
        self.score_history.append(float(current_score))

        if self.best_score is None:
            self.best_score = current_score
            self.best_model = copy.deepcopy(model)
            self.best_model.state_processor.comp_rnn.flatten_parameters()
            new_best = True
        else:
            if self._is_improvement(current_score, self.best_score):
                self.best_score = current_score
                self.best_model = copy.deepcopy(model)
                self.best_model.state_processor.comp_rnn.flatten_parameters()
                new_best = True

        # --- compute smoothed score for stopping ---
        smoothed = self._smoothed_score()


        # if smoothing is enabled but we don't have enough samples yet -> never stop
        if smoothed is None:
            return False, new_best, self.best_model

        # --- early stopping decision based on smoothed score ---
        if self.best_smoothed is None:
            self.best_smoothed = smoothed
            self.counter = 0
            return False, new_best, self.best_model

        if self._is_improvement(smoothed, self.best_smoothed):
            self.best_smoothed = smoothed
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop, new_best, self.best_model


def get_firmworld_dims(sim_version='TCT'):
    # Set up classes and functions based on sim version to be used
    FirmWorldEnv = firm_world.get_simulation_class(sim_version)
    featurizer = get_featurizer(sim_version)

    # Create sample training world to extract observation dimensions
    sample_env = FirmWorldEnv()

    # Get number of actions, obs_depth and context_depth
    obs, info = sample_env.reset()
    next_obs, competitors, play_hist, action_mask, context = featurizer.batchify_obs(obs, 'cpu')

    # Store all dimensionality
    dimensions = {}

    dimensions['num_actions'] = sample_env.action_space(sample_env.possible_agents[0]).n
    dimensions['obs_depth'] = next_obs['firm_0'].size(1)
    dimensions['comp_depth'] = competitors['firm_0'].size(-2)
    dimensions['playhist_depth'] = play_hist['firm_0'].size(-1)
    dimensions['context_depth'] = context['firm_0'].size(1)
    dimensions['num_modes'] = len(sample_env.entry_modes)
    dimensions['gen_context_depth'] = featurizer.generic_context_component

    return dimensions

def load_yaml_config(sim_version='TCT', path=''):
    # Load generic dimensions from simulation version
    firmworld_dims = get_firmworld_dims(sim_version=sim_version)

    # Load YAML config
    with open(path, 'r') as stream:
        yaml_config = yaml.safe_load(stream)

    # Assign parameters based on sim_world version
    yaml_config['num_modes'] = firmworld_dims['num_modes']
    yaml_config['obs_depth'] = firmworld_dims['obs_depth']
    yaml_config['comp_depth'] = firmworld_dims['comp_depth']
    yaml_config['param_depth'] = firmworld_dims['context_depth']
    yaml_config['gen_context_depth'] = firmworld_dims['gen_context_depth']

    config_dict = {'config': yaml_config}

    return config_dict
