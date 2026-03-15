import numpy as np
import torch
from torch.distributions import Categorical

AGENT_REGISTRY = {}

# REMINDER: Finalize on new version
new_version = False
fixed_horizon = False

def register_heuristic_agent(sim_id):
    def decorator(cls):
        AGENT_REGISTRY[sim_id] = cls  # store class, not instance
        return cls
    return decorator

def get_heuristic_agent_class(sim_id):
    if sim_id not in AGENT_REGISTRY:
        raise ValueError(f"Unknown simulation id: {sim_id}")
    return AGENT_REGISTRY[sim_id]

@register_heuristic_agent("TCT")
class Heuristic_Agent():
    def __init__(self, decision_rule = 'ROI_max', device='cpu'):
        self.agent_type = 'static'
        self.decision_rule = decision_rule
        self.device = device

    def get_action(self, obs, world_params, competitors, play_hist, action_mask=None, inference=False):
        # Calculate value estimates for all actions
        action_vals = self.estimate_action_values(obs, world_params)

        # Only select available actions
        if action_mask is not None:
            action_vals = action_vals * action_mask

        # Find action maximising estimated payoff
        action = torch.argmax(action_vals, dim=-1)

        action = action.to(self.device).unsqueeze(0)

        # Return selected action
        return action

    def get_action_probas(self, obs, world_params, competitors, play_hist, action_mask=None, inference=False):
        # Calculate value estimates for all actions
        action_vals = self.estimate_action_values(obs, world_params)

        # Only select available actions
        if action_mask is not None:
            action_vals = action_vals + torch.log(torch.tensor(action_mask))

        # Normalize valid action logits
        mask = torch.tensor(action_mask).to(torch.bool)
        mean_val = action_vals[mask].mean()
        std_val = action_vals[mask].std(correction=0).clamp_min(1e-6)
        action_vals_norm = (action_vals - mean_val) / std_val

        # Calculate probas based on standardized logits
        probs = torch.nn.functional.softmax(action_vals_norm, dim=-1)

        return probs

    def estimate_action_values(self, obs, world_params):

        # Duplicate to account for later entry mode in calculations
        lookup= obs['lookup']

        # Duplicate obs for both modes
        extended_obs = torch.cat([torch.tensor(obs['data']) for i in range(2)], dim=-1)

        # Create flags to be used for mode specific deductions
        ones = torch.ones([len(obs['data'][0])])
        zeros = torch.zeros([len(obs['data'][0])])

        WOS_flag = torch.cat([ones, zeros], dim=-1)
        JV_flag = torch.cat([zeros, ones], dim=-1)

        # Use market size as baseline
        base_profits = extended_obs[lookup['current_market_size']] * WOS_flag + extended_obs[lookup['current_market_size']] / 2 * JV_flag
        country_mode_profits = base_profits.clone().detach()

        # Get local experiences
        app_local_exp = extended_obs[lookup['app_local_experience']]

        # Get important context parameters
        total_years = world_params['num_years']
        current_year = world_params['curr_year']

        expansion_cost_WOS = world_params['WOS_cost']
        expansion_cost_JV = world_params['JV_cost']

        saving_rate = world_params['saving_rate']

        int_exp = world_params['exp']
        exp_exch = world_params['local_global_exch_fact']
        mean_lof = world_params['mean_LoF_size']
        local_partner_power = world_params['loc_partn_int_uncert_power']
        JV_mitigation = world_params['JV_local_mitigation']
        int_uncert_weighted = world_params['exp'] * world_params['exp_int_uncert_power']
        exp_comp_weight = world_params['exp_comp_power']


        # Cost per action
        cost_per_action = WOS_flag * expansion_cost_WOS + JV_flag * expansion_cost_JV

        # Deduct estimated competition losses
        # Assume int exp at the exchangability factor is applicable experience level
        if new_version:
            brand_weighted = world_params['brand_power'] * world_params['brand_value']
            comp_loss_estimate = base_profits * world_params['comp_int'] * (1 - brand_weighted) * (1- app_local_exp * exp_comp_weight) * extended_obs[lookup['competitor_presence']]
        else:
            comp_weighted = world_params['comp_int'] * world_params['brand_power'] * world_params['brand_value']
            comp_loss_estimate = base_profits * comp_weighted * (1 - int_exp * exp_exch) * extended_obs[lookup['competitor_presence']]
        country_mode_profits -= comp_loss_estimate

        # Deduct LoF losses
        # Note: LoF is still deducted at the base profit level
        if new_version:
            LoF_loss_estimate = country_mode_profits * extended_obs[lookup['LoF']] * mean_lof
        else:
            LoF_loss_estimate = base_profits * extended_obs[lookup['LoF']] * mean_lof

        LoF_loss_estimate = LoF_loss_estimate * (1- JV_flag * JV_mitigation)

        country_mode_profits -= LoF_loss_estimate

        # Deduct internal uncertainty losses
        # Use own experience as proxy for local partner quality
        int_uncert_loss = extended_obs[lookup['distance']] * (WOS_flag * country_mode_profits * (1-int_uncert_weighted)
                           + JV_flag * country_mode_profits * (1- int_exp * local_partner_power))

        country_mode_profits -= int_uncert_loss

        # Deduct external uncertainty losses
        # Use square of ext uncertainty factor to account for combination of lower probability and lower size
        ext_uncert_loss = torch.pow(1-extended_obs[lookup['govern_qual']],2) * country_mode_profits * (1- JV_flag * JV_mitigation)
        country_mode_profits -= ext_uncert_loss

        # Testing showed best performance when selecting markets purely for profits
        net_profit = country_mode_profits * (total_years + 10 -current_year) - cost_per_action

        ROI = (WOS_flag * (country_mode_profits / cost_per_action) +
               JV_flag * ((0.5 * country_mode_profits / cost_per_action) + 0.5 * saving_rate))

        # Add no action at savings rate

        if self.decision_rule == 'value_max':
            vals = torch.cat([country_mode_profits, torch.ones([1]) * 1e-5],
                             dim=-1)
        elif self.decision_rule == 'ROI_max':
            vals = torch.cat([ROI, torch.ones([1]) * saving_rate],
                                dim=-1)
        elif self.decision_rule == 'ROI_max_boosted':
            boost = WOS_flag * 2 + JV_flag * 1.5
            vals = torch.cat([ROI * boost, torch.ones([1]) * saving_rate],
                                dim=-1)
        elif self.decision_rule == 'ROI_halfed':
            adjusted_base = (country_mode_profits + base_profits) / 2
            ROI = (WOS_flag * (adjusted_base / cost_per_action) +
                   JV_flag * ((0.5 * adjusted_base / cost_per_action) + 0.5 * saving_rate))
            vals = torch.cat([ROI, torch.ones([1]) * saving_rate],
                                dim=-1)
        elif self.decision_rule == 'mixed':
            vals_1 = torch.cat([country_mode_profits, torch.ones([1]) * 1e-5],
                             dim=-1)
            vals_1 = (vals_1 - vals_1.mean()) / vals_1.std()


            vals_2 = torch.cat([ROI, torch.ones([1]) * saving_rate],
                                dim=-1)

            vals_2 = (vals_2 - vals_1.mean()) / vals_2.std()

            vals = 0.5 * (vals_1 + vals_2)
            min = vals.min()
            vals = vals - min + 1e-2
            pass
        elif self.decision_rule == 'WOS_only':
            vals = torch.cat([country_mode_profits * WOS_flag, torch.ones([1]) * 1e-5],
                dim=-1)
        else:
            vals = torch.cat([torch.zeros_like(country_mode_profits), torch.ones([1]) * 1e-5],
                dim=-1)

        return vals

@register_heuristic_agent("ROT")
class Heuristic_Agent_ROT():
    def __init__(self, decision_rule = 'threshold_based', threshold=0.3, device='cpu'):
        # Potential rules: option_only, no_option_only, threshold_based
        self.agent_type = 'static'
        self.decision_rule = decision_rule
        self.threshold = threshold
        self.device = device

        if new_version == False:
            # Use original threshold
            self.threshold = 20

    def get_action(self, obs, world_params, competitors, play_hist, action_mask=None, inference=False):
        # Calculate value estimates for all actions
        action_vals = self.estimate_action_values(obs, world_params)

        # Only select available actions
        if action_mask is not None:
            action_vals = action_vals + torch.log(torch.tensor(action_mask))

        # Find action maximising estimated payoff
        action = torch.argmax(action_vals, dim=-1)

        action = action.to(self.device).unsqueeze(0)

        # Return selected action
        return action

    def get_action_probas(self, obs, world_params, competitors, play_hist, action_mask=None, inference=False):
        # Calculate value estimates for all actions
        action_vals = self.estimate_action_values(obs, world_params)

        # Only select available actions
        if action_mask is not None:
            action_vals = action_vals + torch.log(torch.tensor(action_mask))

        # Normalize valid action logits ( Use action_vals > 0 for masking, so that JV vs JV_Opt gets ignored even if technically legal)
        mask = action_vals > 0
        mean_val = action_vals[mask].mean()
        std_val = action_vals[mask].std(correction=0).clamp_min(1e-6)
        action_vals_norm = (action_vals - mean_val) / std_val

        # Calculate probas based on standardized logits
        probs = torch.nn.functional.softmax(action_vals_norm, dim=-1)

        return probs


    def estimate_action_values(self, obs, world_params):

        # Duplicate to account for later entry mode in calculations
        lookup= obs['lookup']

        total_obs = torch.tensor(obs['data'])
        base_profits = total_obs[lookup['current_market_size']]

        WOS_profits = base_profits.clone().detach()
        JV_profits = base_profits.clone().detach() * 0.5

        app_local_exp = total_obs[lookup['app_local_experience']]

        # Get important context parameters
        expansion_cost_WOS = world_params['WOS_cost']
        expansion_cost_JV = world_params['JV_cost']

        saving_rate = world_params['saving_rate']


        int_exp = world_params['exp']
        exp_exch = world_params['local_global_exch_fact']
        mean_lof = world_params['mean_LoF_size']
        local_partner_power = world_params['loc_partn_int_uncert_power']
        JV_mitigation = world_params['JV_local_mitigation']
        int_uncert_weighted = world_params['exp'] * world_params['exp_int_uncert_power']
        exp_comp_weight = world_params['exp_comp_power']


        # Deduct estimated competition losses
        # Assume int exp at the exchangability factor is applicable experience level
        if new_version:
            brand_weighted = world_params['brand_power'] * world_params['brand_value']
            comp_loss_estimate = base_profits * world_params['comp_int'] * (1 - brand_weighted) * (
                        1 - app_local_exp * exp_comp_weight) * total_obs[lookup['competitor_presence']]
        else:
            comp_weighted = world_params['comp_int'] * world_params['brand_power'] * world_params['brand_value']
            comp_loss_estimate = base_profits * comp_weighted * (1 - int_exp * exp_exch) * total_obs[lookup['competitor_presence']]

        WOS_profits -= comp_loss_estimate
        JV_profits -= comp_loss_estimate

        # Deduct LoF losses
        WOS_profits = WOS_profits - (WOS_profits * total_obs[lookup['LoF']] * mean_lof)
        JV_profits = JV_profits - (JV_profits * total_obs[lookup['LoF']] * mean_lof * (1 - JV_mitigation))

        # Deduct internal uncertainty losses
        # Use own experience as proxy for local partner quality
        WOS_profits = WOS_profits - (WOS_profits * total_obs[lookup['distance']] * (1 - int_uncert_weighted))
        JV_profits = JV_profits - (JV_profits * total_obs[lookup['distance']] * (1- int_exp * local_partner_power))

        # Deduct external uncertainty losses
        # Use square of ext uncertainty factor to account for combination of lower probability and lower size
        WOS_profits = WOS_profits - (WOS_profits * torch.pow(1-total_obs[lookup['govern_qual']],2))
        JV_profits = JV_profits - (JV_profits * torch.pow(1 - total_obs[lookup['govern_qual']], 2)  * (1- JV_mitigation))


        WOS_presences = total_obs[lookup['commitment']] == 1
        JV_presences = total_obs[lookup['commitment']] == 0.5
        no_presences = total_obs[lookup['commitment']] == 0

        # Upgrade cost & and exit again
        upgrade_cost = expansion_cost_WOS - expansion_cost_JV

        # We assume the cost of WOS expansion as the reference investment.
        # If the actual investment of an action is smaller, the remainder is invested in the savings rate;
        # this serves to make investments comparable
        baseline_cost = expansion_cost_WOS
        baseline_profit = baseline_cost * saving_rate

        # ROI of a Joint Venture (taking a full WOS investment as baseline)
        # You get: JV profits and interest on the delta between baseline and JV cost
        # You give up:
        JV_Payoff = JV_profits + (baseline_cost - expansion_cost_JV) * saving_rate

        # ROI of investing in a WOS
        # You get: WOS profits
        # You give up:
        WOS_New_Payoff = no_presences * (WOS_profits)

        # Payoff of upgrading to a WOS if JV already exists -> Represents gain from having
        # You get: WOS profits and interest on the delta between baseline and upgrade cost
        # You give up: The JV profits
        WOS_Upgrade_Payoff =  JV_presences * (WOS_profits + (baseline_cost - upgrade_cost) * saving_rate
                                              - JV_profits)

        # WOS total
        WOS_Payoff = WOS_New_Payoff + WOS_Upgrade_Payoff

        # Calculate ROI of Exit
        # You get: Interest on the returned JV cost + the baseline
        # You give up: The JV profits
        Exit_Payoff = (baseline_cost + expansion_cost_JV) * saving_rate - JV_profits

        # Do Nothing Payoff
        Do_Nothing_Payoff = torch.ones([1]) * baseline_profit

        placeholder = torch.ones_like(WOS_profits) * 0 #-float('inf')

        # Create final output
        if self.decision_rule == 'option_only':
            vals = torch.cat([
                WOS_Payoff,
                placeholder,
                JV_Payoff,
                Exit_Payoff,
                Do_Nothing_Payoff], dim=-1)
        elif self.decision_rule == 'no_option_only':
            vals = torch.cat([
                WOS_Payoff,
                JV_Payoff,
                placeholder,
                Exit_Payoff,
                Do_Nothing_Payoff], dim=-1)
        elif self.decision_rule == 'threshold_based':
            # Calculate Payoff for JV with option
            risk_factor = ((1 - total_obs[lookup['govern_qual']]) + total_obs[lookup['distance']] + world_params['comp_int']) / 3
            risk_to_cost_factor = risk_factor / total_obs[lookup['option_premium']]

            if fixed_horizon:
                risk_to_cost_factor = risk_to_cost_factor / np.sqrt(world_params['option_duration'])


            #print(f'Mean: {torch.mean(risk_to_cost_factor)}, Std: {torch.std(risk_to_cost_factor)}, Min: {torch.min(risk_to_cost_factor)}, Max: {torch.max(risk_to_cost_factor)}')

            use_option = risk_to_cost_factor >= self.threshold
            no_option = risk_to_cost_factor < self.threshold

            vals = torch.cat([
                WOS_Payoff,
                JV_Payoff * no_option,
                JV_Payoff * use_option,
                Exit_Payoff,
                Do_Nothing_Payoff], dim=-1)
        else:
            raise ValueError(f'Unknown Decision Rule Type: {self.decision_rule}')

        return vals