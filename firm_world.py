import numpy as np
import os
import json
import random

import uuid
import copy

from typing import Mapping, Sequence, Optional

from gymnasium.spaces import Discrete, Box
from pettingzoo.utils.env import ParallelEnv

from pathlib import Path

# Indicator between expeirment version and final version
new_version = False
fixed_horizon = False

init_time = 0
assign_act_time = 0
calc_profits_time = 0
create_obs_time = 0
create_rewards_time = 0

SIMULATION_REGISTRY = {}

def register_simulation(sim_id):
    def decorator(cls):
        SIMULATION_REGISTRY[sim_id] = cls  # store class, not instance
        return cls
    return decorator

def get_simulation_class(sim_id):
    if sim_id not in SIMULATION_REGISTRY:
        raise ValueError(f"Unknown simulation id: {sim_id}")
    return SIMULATION_REGISTRY[sim_id]

@register_simulation("TCT")
class FirmWorldEnv_New(ParallelEnv):
    def __init__(self, num_countries: int = 50, num_years: int = 50,
                 reward_type: str = 'PROFIT_RATIO_REWARD', num_firms: int = 3,
                 data_dict: Mapping[str, int | float | Sequence[float]] = {},
                 save_results: bool = False,
                 path: Optional[Path] = None,
                 id: Optional[str] = None,
                 seed: int = 0,
                 print_actions: bool = False):
        # Version of Firmworld in order to apply correct strategy
        self.version = "TCT"

        # Path for saving results, env parameters, model files, etc.
        self.path = path
        self.save_results = save_results
        self.print_actions = print_actions

        # Set random seed for consistency in the created Env
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)

        # Generate game ID
        if id is not None:
            self.id = id
        else:
            self.id = str(uuid.uuid4())

        # Data dictionary for setting the parameters of the simulation
        self.data_dict = data_dict

        # Set reward type for the environment
        if reward_type in ['PROFIT_RATIO_REWARD', 'RANK_REWARD', 'DENSE', 'SPARSE_PROFITS', 'SCALED_SPARSE_PROFITS']:
            self.reward_type = reward_type
        else:
            raise ValueError(f"Unknown reward type: {reward_type}.")

        self.int_reward_scale = (1 if self.data_dict.get('int_reward_scale')
                          is None else self.data_dict.get('int_reward_scale'))

        self.aux_reward_scale = (1 if self.data_dict.get('aux_reward_scale')
                          is None else self.data_dict.get('aux_reward_scale'))

        self.aux_reward_lookback = (None if self.data_dict.get('aux_reward_lookback')
                          is None else self.data_dict.get('aux_reward_lookback'))

        # Competition intensity calculation type
        self.granular_comp_loss = (False if self.data_dict.get('granular_comp_loss')
                          is None else self.data_dict.get('granular_comp_loss'))

        # Set a fixed floating-point precision for all the arrays created
        self.dtype = np.float32

        # Number of countries in the simulated world
        self.countries = num_countries

        # Time - Number of years the simulation runs for
        self.years = num_years

        # Number of sub-rounds per year -> Always 1 in this env version
        self.num_sub_rounds = 1

        # Possible agents in the simulation are the number of firms
        self.possible_agents = ["firm_%d" % firm for firm in range(num_firms)]

        self.agents = self.possible_agents[:]

        self.num_firms = num_firms

        self.agent_index = {agent: index for index, agent in enumerate(self.agents)}

        # Possible entry modes
        # WOS = Wholly Owned subsidiary, JV = Joint Venture
        self.entry_modes = ['WOS', 'JV']

        self.entry_mode_index = {mode: index for index, mode in enumerate(self.entry_modes)}

        # Resource commitment ratio for each entry mode
        self.entry_mode_comm = ({'WOS': 1, 'JV': 0.5} if self.data_dict.get('mode_commitments') is None
                                    else self.data_dict.get('mode_commitments'))


        # Minimum capital required to enter a new market
        self.base_min_cap = np.random.randint(4000, 8000)
        if self.data_dict.get('min_cap') is not None:
            self.base_min_cap = self.data_dict.get('min_cap')

        self.min_cap = {mode: self.base_min_cap * commitment for mode, commitment in self.entry_mode_comm.items()}

        # Create mask to check budget constraints for each mode
        budget_list = []
        for mode in self.entry_modes:
            budget_list.append(np.array([self.min_cap[mode]] * num_countries))

        # Attach zero for no-action (which is alwayys free)
        budget_list.append(np.array([0]))
        self.budget_mask = np.concatenate(budget_list)

        # Start capital value for all firms (intialized during reset)
        self.initial_capital = np.random.randint(500, 3500)
        if self.data_dict.get('initial_capital') is not None:
            self.initial_capital = self.data_dict.get('initial_capital')

        # Correlation Matrix
        z = (np.linspace(-0.5, 0.5, self.countries, dtype=self.dtype
                         ).reshape(-1, 1) -
             np.linspace(-1.5, -0.5, self.countries, dtype=self.dtype))

        self.correlation = (np.triu(z, 0) + np.triu(z, 0).T -
                            np.eye(self.countries))

        # Set competitive intensity
        if self.granular_comp_loss:
            # c: Competitive Intensity (0 < c < 1/(num_firms-1))
            self.comp_int = (np.random.uniform(0, 1.0/max(num_firms-1, 1)) )
        else:
            # c: Competitive Intensity (0 < c < 1)
            self.comp_int = (np.random.uniform(0, 1.0))

        if self.data_dict.get('comp_int') is not None:
            self.comp_int = self.data_dict.get('comp_int')

        # a: First mover's advantage in years
        self.fma = np.random.randint(1, 16)
        if self.data_dict.get('fma')is not None:
            self.fma = self.data_dict.get('fma')

        # Governance quality index of country used for external uncertainty calculation
        self.govern_qual = np.random.uniform(0, 1, self.countries)
        if self.data_dict.get('govern_qual')is not None:
            self.govern_qual = np.array(self.data_dict.get('govern_qual'))

        # Λ: Liability of Foreignness
        self.LoF_strength = np.random.uniform(0.5, 0.8)
        if self.data_dict.get('LoF_strength') is not None:
            self.LoF_strength = self.data_dict.get('LoF_strength')

        self.LoF = np.power(1 - self.correlation, 1 / self.LoF_strength)

        self.LoF_decay = np.random.uniform(0.7, 0.9)
        if self.data_dict.get('LoF_decay') is not None:
            self.LoF_decay = self.data_dict.get('LoF_decay')

        # 𝛼: Mean of the normal distribution
        self.alpha = np.random.uniform(0.8, 1.2)
        if self.data_dict.get('alpha')is not None:
            self.alpha = self.data_dict.get('alpha')

        # μ: Size of countries
        self.countries_size_spread = np.random.uniform(300, 1500)
        if self.data_dict.get('countries_size_spread')is not None:
            self.countries_size_spread = self.data_dict.get('countries_size_spread')

        self.countries_size = np.random.uniform(500, 500 + self.countries_size_spread, self.countries)
        if self.data_dict.get('countries_size')is not None:
            self.countries_size = np.array(self.data_dict.get('countries_size'))

        # Std of shocks
        self.sigma = np.random.uniform(3, 7)
        if self.data_dict.get('sigma') is not None:
            self.sigma = self.data_dict.get('sigma')

        # Static growth rate for all markets; default = 0
        self.base_growth = 0

        # Create random trajectories for economic development and external uncertainty events
        self.create_trajectories()

        # Randomly initialize country of origin for each firm
        self.firms = dict(zip(
            self.agents, np.random.choice(self.countries, len(self.agents),
                                          replace=False)))
        for agent in self.agents:
            if self.data_dict.get(agent) is not None:
                self.firms[agent] = self.data_dict.get(agent)

        # Create arrays representing LoF and correlations experienced by each player
        self.players_LoF = np.zeros(shape=(self.num_firms, self.countries), dtype=self.dtype)
        self.players_corr = np.zeros(shape=(self.num_firms, self.countries), dtype=self.dtype)

        for agent, index in self.agent_index.items():
            self.players_LoF[index, :] = self.LoF[self.firms[agent], :]
            self.players_corr[index, :] = self.correlation[self.firms[agent], :]


        # Factors based on country size and parametrization representing number of available local partners for each country
        size_factor = self.countries_size / np.min(self.countries_size)
        self.partner_scaling_factor = np.random.uniform(5, 8)
        if self.data_dict.get('partner_scaling_factor') is not None:
            self.partner_scaling_factor = self.data_dict.get('partner_scaling_factor')

        available_partners = (self.partner_scaling_factor * size_factor).astype(np.int32)

        # Integrity scores for each available partner in each country
        self.partner_lists = []
        for country in range(0, self.countries):
            self.partner_lists.append(np.random.uniform(0, 1, available_partners[country]))

        # Mitigating impact of JV on external uncertainty and LoF
        self.JV_local_mitigation = np.random.uniform(0.2, 0.5)
        if self.data_dict.get('JV_local_mitigation') is not None:
             self.JV_local_mitigation = self.data_dict.get('JV_local_mitigation')

        # Interchangeability of local and global experience
        self.local_global_exch_fact = np.random.uniform(0, 1)
        if self.data_dict.get('local_global_exch_fact') is not None:
            self.local_global_exch_fact = self.data_dict.get('local_global_exch_fact')

        # Power of experience to offset competitve pressures
        self.exp_comp_power = np.random.uniform(0, 0.5)
        if self.data_dict.get('exp_comp_power') is not None:
            self.exp_comp_power = self.data_dict.get('exp_comp_power')

        # Max years in international business that bring learning (i.e. if value=25 then from 26 years no additional benefit is gained)
        self.peak_y_in_ib = np.random.uniform(20, 50)
        if self.data_dict.get('peak_y_in_ib') is not None:
            self.peak_y_in_ib = self.data_dict.get('peak_y_in_ib')

        # Importance of share of foreign assets relative to years in IB for experience calculation
        self.foreign_asset_weight = np.random.uniform(0.3, 0.7)
        if self.data_dict.get('foreign_asset_weight') is not None:
            self.foreign_asset_weight = self.data_dict.get('foreign_asset_weight')

        # Define the strength of internal uncertainty
        # REMINDER: FINALIZE TO NEW VERSION

        if new_version:
            self.int_uncert_power = np.random.uniform(1.2, 1.4)
            if self.data_dict.get('int_uncert_power') is not None:
                self.int_uncert_power = self.data_dict.get('int_uncert_power')
        else:
            self.int_uncert_power = 1.3

        # Power of local partner integrity on internal uncertainty; At full integrity, 1=Full Mitigation, 0 = No mitigation
        self.loc_partn_int_uncert_power = np.random.uniform(0.6, 0.9)
        if self.data_dict.get('loc_partn_int_uncert_power') is not None:
            self.loc_partn_int_uncert_power = self.data_dict.get('loc_partn_int_uncert_power')

        # Power of experience on internal uncertainty through control (WOS); At full experience, 1=Full Mitigation, 0 = No Mitigation
        self.exp_int_uncert_power = np.random.uniform(0.6, 0.9)
        if self.data_dict.get('exp_int_uncert_power') is not None:
            self.exp_int_uncert_power = self.data_dict.get('exp_int_uncert_power')

        # Parameter to control the power of branding in offsetting competitive intensity
        self.brand_power = np.random.uniform(0, 1)
        if self.data_dict.get('brand_power') is not None:
            self.brand_power = self.data_dict.get('brand_power')

        # Specifies the degree to which brand erodes form free-riding local partners
        self.brand_degradation = np.random.uniform(0.5, 0.8)
        if self.data_dict.get('brand_degradation') is not None:
            self.brand_degradation = self.data_dict.get('brand_degradation')

        # Risk-free saving rate
        self.saving_rate = np.random.uniform(0.08, 0.18)
        if self.data_dict.get('saving_rate') is not None:
            self.saving_rate = self.data_dict.get('saving_rate')

        # Initialize game variables and create dummy observations
        self.reset_game_variables()
        self.create_observations()


        # Store dimensionality of observations, context and action_space
        self.observation_spaces = {agent: Box(shape=(len(obs['observation']), self.countries),
                                   low = -np.inf, high = np.inf, dtype = self.dtype)
                                              for agent, obs in self.observations.items()}

        self.context_spaces = {agent: Discrete(len(obs['context'])) for agent, obs in self.observations.items()}

        self.action_spaces = {agent: Discrete(len(obs['action_mask'])) for agent, obs in self.observations.items()}

    def reset(self, seed=None, reset_trajectories=False):
        np.random.seed(self.seed if seed is None else seed)
        random.seed(self.seed if seed is None else seed)

        # Reset trajectories for economic development and external uncertainty
        if reset_trajectories:
            self.create_trajectories()

        # Reset all game variables from previous gameplays
        self.reset_game_variables()

        # Update player stats
        self.update_player_stats()

        # Create observations for all players
        self.create_observations()

        # Create info dict with current cumulative profits + value of investments
        infos = {agent: self.wealth[agent_i, self.t] for agent, agent_i in self.agent_index.items()}

        return self.observations, infos

    def step(self, actions):
        rewards = dict(zip(self.agents, [0] * len(self.agents)))
        infos = dict(zip(self.agents, [0] * len(self.agents)))

        terminations = {a: False for a in self.agents}
        truncations = {a: False for a in self.agents}

        current_profits = np.zeros(self.num_firms, dtype=self.dtype)

        self.sel_country = {a: None for a in self.agents}
        self.sel_mode = {a: None for a in self.agents}

        # Increment simulation time-step (year)
        self.t += 1

        # Indicator whether a valid action was taken (i.e., no terminations or do-nothing)
        valid_active_action = {a: False for a in self.agents}

        # Validate submitted actions and populate
        # Carry forward countries-present-at from the previous year
        self.p[:,:, self.t] = self.p[:,:, self.t - 1]
        self.p_comm[:, :, self.t] = self.p_comm[:, :, self.t - 1]

        # Shuffle agents for fairness in local partner selection, if multiple firms enter same country with JV
        agents_shuffeled = list(self.agent_index.items())
        random.shuffle(agents_shuffeled)

        for agent, agent_i in agents_shuffeled:
            if actions[agent] is None:
                # The agent is/has been dead
                terminations[agent] = True
                current_profits[agent] = None
            elif self.action_mask_budget[agent_i, actions[agent]] == 0:
                # Invalid action - Firm already cannot afford action or is already present
                terminations[agent] = True
                print('Warning: Invalid action posted')
            else:  # Valid action
                if actions[agent] == self.countries * len(self.entry_modes):  # None Action - Do nothing
                    pass
                else:
                    # Actions represent stacked array for each country x entry_mode combination
                    # Using the modulo operator with total number of countries allows to extract the country only
                    self.sel_country[agent] = actions[agent] % self.countries
                    # Dividing by the total number of countries and rounding down, provides the index of the entry mode, which is used to retrieve entry mode name
                    self.sel_mode[agent] = self.entry_modes[int(np.floor(actions[agent]/self.countries))]

                    valid_active_action[agent] = True

                    # Deduct expansion cost from current holdings
                    self.cumu_profit[agent_i] -= self.min_cap[self.sel_mode[agent]]

                    # Update the indicator variable and action-mask based on the new country entered
                    self.p[agent_i, self.sel_country[agent], self.t] = 1
                    self.p_comm[agent_i, self.sel_country[agent], self.t] = self.entry_mode_comm[self.sel_mode[agent]]

                    # Update action mask for each entry mode for given country
                    for mode, ind in self.entry_mode_index.items():
                        self.action_mask[agent_i, self.sel_country[agent]+ind*self.countries] = 0

                    # If JV is used as entry mode
                    if self.sel_mode[agent] == 'JV':
                        # Check if local partners are still available
                        if self.avail_partner[self.sel_country[agent]].size > 0:
                            # Choose local partner at random, whereas more experience enables better choice
                            # Compare quality with mean and square ratios, to overemphasize very good partners and deprioritize very bad ones
                            importances = np.power(self.avail_partner[self.sel_country[agent]] / self.avail_partner[self.sel_country[agent]].mean(), 2)
                            skill_weights = importances / importances.sum()
                            random_weights = np.ones_like(self.avail_partner[self.sel_country[agent]]) / len(self.avail_partner[self.sel_country[agent]])

                            # Calculate probabilties as weighted average of skilled choice and random choice, weighted by international experience
                            weights = self.int_exp[agent_i] * skill_weights + (1-self.int_exp[agent_i]) * random_weights
                            choice = np.random.choice(np.arange(self.avail_partner[self.sel_country[agent]].size), p=weights)

                            # Assign integrity score of chosen local partner for that respective country
                            self.chosen_partners_integrity[agent_i, self.sel_country[agent]] = self.avail_partner[self.sel_country[agent]][choice]

                            # Delete chosen partner from list of available partners
                            self.avail_partner[self.sel_country[agent]] = np.delete(self.avail_partner[self.sel_country[agent]], choice)
                        else:
                            # If no partners available anymore, assign a bad partner
                            self.chosen_partners_integrity[agent_i, self.sel_country[agent]] = 0.01


        # Calculate payoffs from country presences
        int_profits = self.calculate_payoffs()

        # Store country wise round profits
        self.country_round_profits = int_profits

        # Calculate current profits for the agent
        self.total_round_gains = np.sum(int_profits, axis=1)
        current_profits += self.total_round_gains

        # Calculate interest gains
        interest_gains = self.cumu_profit * self.saving_rate
        current_profits += interest_gains

        # Add all profits to agents' budgets
        self.cumu_profit += current_profits

        if self.print_actions:
            print(f"\nRound {self.t}")
            for agent, agent_i in self.agent_index.items():
                print_string = ""
                if valid_active_action[agent]:
                    print_string += f"{agent}: Country {self.sel_country[agent]}, Mode {self.sel_mode[agent]}"
                elif self.action_mask_budget[agent_i, :].sum() > 1:
                    print_string += f"{agent}: No action by choice"
                else:
                    print_string += f"{agent}: No action by force"

                print_string += f", Country Profits: {self.total_round_gains[agent_i]:.0f}"
                print_string += f", Interest Profits: {interest_gains[agent_i]:.0f}"
                print_string += f", Capital New: {self.cumu_profit[agent_i]:.0f}"
                print(print_string)



        # Update player statistics for experience values and brand value
        self.update_player_stats()

        # Adjust action mask for budget constraints
        self.action_mask_budget = (self.cumu_profit[:, np.newaxis] >= self.budget_mask) * self.action_mask

        if self.reward_type == 'PROFIT_RATIO_REWARD':
            # Calculate change in wealth share for each agent
            wealth_delta = self.wealth_share[:, self.t] - self.wealth_share[:, self.t - 1]

            wealth_outperformance = {}
            # Assign rewards to all firms based as a ratio of their profits and potential auxiliary rewards
            for agent, agent_i in self.agent_index.items():
                # Check if agent outperformed saving rate (if lookback is set)
                wealth_outperformance[agent] = 0
                if self.aux_reward_lookback is not None:
                    if self.t >= self.aux_reward_lookback:
                        wealth_outperformance[agent] = (np.power(self.wealth[agent_i, self.t] /
                                                        self.wealth[agent_i, self.t - self.aux_reward_lookback],
                                                                 1/ self.aux_reward_lookback)
                                                        - self.saving_rate - 1)

                # Assign total intermediary rewards based - scale by scaling factor
                rewards[agent] = (wealth_delta[agent_i] * self.int_reward_scale
                                  + wealth_outperformance[agent] * self.aux_reward_scale)


        # Create observations (directly alters self.observations)
        self.create_observations()

        # Check if the episode is over & create rewards
        if self.t + 1 == self.years:
            # Indicate end of episode for all agents
            truncations = {a: True for a in self.agents}

            if self.reward_type == 'PROFIT_RATIO_REWARD':
                # If there are any negative profits in the episode, adjust all
                # profits by adding the absolute value of the smallest negative
                # profit to all profits
                base_profits = self.cumu_profit
                if np.min(self.cumu_profit) < 0:
                    base_profits += np.abs(np.min(self.cumu_profit))

                total_profits = base_profits + self.total_round_gains / self.saving_rate
                game_total = np.sum(total_profits)

                # Assign rewards to all firms based as a ratio of their profits
                for agent, agent_i in self.agent_index.items():
                    rewards[agent] = total_profits[agent_i] / game_total * self.num_firms
            else:
                raise ValueError(f"Unknown reward type: {self.reward_type}.")


        for agent, agent_i in self.agent_index.items():
            # Create info dict with current cumulative profits + value of investments
            infos[agent] = self.wealth[agent_i, self.t]

            # Keep track of yearly profits for logging
            if self.save_results:
                self.yearly_profits[agent][self.t] = current_profits[agent_i]
                self.yearly_cumu_profits[agent][self.t] = self.cumu_profit[agent_i]
                self.yearly_country_profits[agent][self.t] = int_profits[agent_i, :]
                self.yearly_rewards[agent][self.t] = rewards[agent]
                self.yearly_int_exp[agent][self.t] = self.int_exp[agent_i]
                self.yearly_local_exp[agent][self.t] = self.local_exp[agent_i]
                self.yearly_app_local_exp[agent][self.t] = self.app_local_exp[agent_i]
                self.yearly_brand_value[agent][self.t] = self.brand_value[agent_i]
                self.yearly_action[agent][self.t, 0] = actions[agent]
                self.yearly_action_mask[agent][self.t] = self.action_mask[agent_i]
                self.yearly_action_mask_budget[agent][self.t] = self.action_mask_budget[agent_i]

        if (self.t + 1 == self.years) & self.save_results:
            self.save_env()

        return self.observations, rewards, terminations, truncations, infos

    def reset_game_variables(self):
        # Indicator variables for representing presence of a firm in a country
        self.p = np.zeros(shape=(self.num_firms, self.countries, self.years), dtype=int)

        # Commitment variables for representing presence of a firm in a country
        self.p_comm = np.zeros(shape=(self.num_firms, self.countries, self.years), dtype=self.dtype)

        # Mark countries of origin for firms
        for agent, index in self.agent_index.items():
            self.p[index, self.firms[agent], 0] = 1
            self.p_comm[index, self.firms[agent], 0] = 1

        # Create integrity of chosen partners
        self.chosen_partners_integrity = np.zeros(shape=(self.num_firms, self.countries), dtype=self.dtype)


        # Action mask for indicating valid actions (countries a firm can enter with each entry mode) at a time-step
        # +1 added for no action case
        self.action_mask = np.ones(shape=(self.num_firms, self.countries * len(self.entry_modes) + 1), dtype=int)

        # Create action mask with budget considering budget constraints
        self.action_mask_budget = np.ones(shape=(self.num_firms, self.countries * len(self.entry_modes) + 1), dtype=int)

        # Remove home country of each firm as valid action
        for agent, index in self.agent_index.items():
            for mode, ind in self.entry_mode_index.items():
                self.action_mask[index, self.firms[agent] + ind * self.countries] = 0

        # Initialize cumulative profits of firms at the beginning of an episode (Initial Capital)
        self.cumu_profit = np.ones(self.num_firms, dtype=self.dtype) * self.initial_capital

        # Adjust action mask for budget constraints
        self.action_mask_budget = (self.cumu_profit[:, np.newaxis] >= self.budget_mask) * self.action_mask

        # Create play history for each agent
        self.play_history = {agent: {'observation': np.ones(shape=(self.years, 11, self.countries), dtype=self.dtype) * -10000,
                                     'country_choice': np.ones(self.years, dtype=int) * -10000,
                                     'mode_choice': np.ones(self.years, dtype=int) * -10000
                                     }
                             for agent in self.agents}

        # Internationalization experience of firms
        self.int_exp = np.zeros(self.num_firms, dtype=self.dtype)

        # Local market experience for each firm
        self.local_exp = np.zeros(shape=(self.num_firms, self.countries), dtype=self.dtype)

        # Applicable local experience calculated from local and any additional global experience if transferable
        self.app_local_exp = np.zeros(shape=(self.num_firms, self.countries), dtype=self.dtype)

        # Initialize brand value for each player; Starts at perfect brand initially
        self.brand_value = np.ones(self.num_firms, dtype=self.dtype)

        # Episode time (years) counter
        self.t = 0
        self.sub_round = self.num_sub_rounds

        # Restore available partners
        self.avail_partner = copy.deepcopy(self.partner_lists)

        # Variables to store selected country and mode in eeach round
        self.sel_country = {a: None for a in self.agents}
        self.sel_mode = {a: None for a in self.agents}

        self.observations = {a: {} for a in self.agents}

        # Caluclate profit from home country to evaluate wealth state
        int_profits = self.calculate_payoffs()
        self.country_round_profits = np.zeros_like(int_profits)
        self.total_round_gains = np.sum(int_profits, axis=1)

        # Keep track of total wealth per player
        self.wealth_share = np.zeros(shape=(self.num_firms, self.years), dtype=self.dtype)
        self.wealth = np.zeros(shape=(self.num_firms, self.years), dtype=self.dtype)

        if self.save_results:
            self.yearly_profits = {a: np.zeros((self.years)) for a in
                                   self.agents}
            self.yearly_cumu_profits = {a: np.zeros((self.years)) for a in
                                   self.agents}
            self.yearly_country_profits = {a: np.zeros((self.years, self.countries)) for a in
                                       self.agents}
            self.yearly_rewards = {a: np.zeros((self.years)) for a in
                                        self.agents}
            self.yearly_int_exp = {a: np.zeros((self.years)) for a in
                                   self.agents}
            self.yearly_local_exp = {a: np.zeros((self.years, self.countries)) for a in
                                   self.agents}
            self.yearly_app_local_exp = {a: np.zeros((self.years, self.countries)) for a in
                                   self.agents}
            self.yearly_brand_value = {a: np.ones((self.years)) for a in
                                   self.agents}
            self.yearly_action = {a: np.zeros((self.years, self.num_sub_rounds)) for a in
                               self.agents}
            self.yearly_action_mask = {a: np.ones((self.years, self.countries * len(self.entry_modes) + 1)) for a in
                                   self.agents}
            self.yearly_action_mask_budget = {a: np.ones((self.years, self.countries * len(self.entry_modes) + 1)) for a in
                                       self.agents}

    def create_trajectories(self):
        # Π: Initialize/Reset Market Size - For all the countries and all years
        self.Pi = np.zeros(shape=(self.countries, self.years),
                           dtype=self.dtype)

        # Calculate Market Size for year-0; do not accept values below 0.1, to avoid negative countries
        self.Pi[:, 0] = np.maximum(np.random.multivariate_normal(
            mean=[self.alpha] * self.countries,
            cov=self.correlation), 0.1) * self.countries_size

        # Sample and iteratively calculate Market Size for the entire episode
        for t in range(1, self.years):
            # Sample base shocks with mean zero, covariance based on countries' correlations
            base_shocks = np.random.multivariate_normal(
                mean=[0] * self.countries, cov=self.correlation) * self.sigma / 100

            # Adjust negative shocks based on governance quality; 1 +  half of governance quality produced reasonably sized results
            adjusted_shocks = ((base_shocks >= 0) * base_shocks +
                               -np.power(-((base_shocks < 0) * base_shocks), (1 + self.govern_qual / 2)))

            # Calculate new market size as result
            self.Pi[:, t] = self.Pi[:, t-1] * (1 + self.base_growth + adjusted_shocks)

        if self.data_dict.get('Pi') is not None:
            self.Pi = np.array(self.data_dict.get('Pi'))

        # Relative size of countries across the world in each time step
        self.country_weights = self.Pi / self.Pi.sum(axis=0)

        # Create trajectory of external uncertainty realizations
        self.ext_uncertainty_probas = np.random.uniform(0, 1, [self.countries, self.years])

        # Create trajectory of free-riding losses
        self.free_riding_probas = np.random.uniform(0, 1, [self.countries, self.years])

        pass

    def create_observations(self):
        current_market_size = self.Pi[:, self.t]

        # Calculate country observations for each agent

        presence = self.p[:, :, self.t]
        commitment = self.p_comm[:, :, self.t]
        distance = 1 - self.players_corr

        # Presence of competitor in a country, as a sum of presence of all
        # other firms in each country
        competitor_presence = np.sum(self.p[:, :, self.t], axis=0)[np.newaxis, :] - self.p[:, :, self.t]

        # Normalize competitor presence
        competitor_presence = competitor_presence / max(self.num_firms - 1, 1)

        # Calculate number of currently and originally available local partners
        curr_avail_partn_count = np.array([len(arr) for arr in self.avail_partner])
        ori_avail_partn_count = np.array([len(arr) for arr in self.partner_lists])

        # Presence durations
        duration = np.sum(self.p[:, :, :], axis=-1)


        # Create step observations
        country_obs_dict = {
            'presence': presence,
            'presence_duration': duration,
            'competitor_presence': competitor_presence,
            'commitment': commitment,
            'current_market_size': current_market_size[np.newaxis, :].repeat(self.num_firms, axis=0),
            'distance': distance,
            'govern_qual': self.govern_qual[np.newaxis, :].repeat(self.num_firms, axis=0),
            'LoF': self.players_LoF,
            'app_local_experience': self.app_local_exp,
            'curr_avail_partn_count': curr_avail_partn_count[np.newaxis, :].repeat(self.num_firms, axis=0),
            'ori_avail_partn_count': ori_avail_partn_count[np.newaxis, :].repeat(self.num_firms, axis=0),
            'previous_profit': self.country_round_profits
        }

        # Create np array
        country_obs_lookup = {key: index for index, (key, value) in enumerate(country_obs_dict.items())}
        country_obs = np.stack(list(country_obs_dict.values()), axis=1)

        # Subset for comp perspective, where previous profits should not show up
        exclude = {'previous_profit'}
        country_obs_dict_comp = {k: v for k, v in country_obs_dict.items() if k not in exclude}
        country_obs_lookup_comp = {key: index for index, (key, value) in enumerate(country_obs_dict_comp.items())}
        country_obs_comp = np.stack(list(country_obs_dict_comp.values()), axis=1)


        # Create playhist of each player
        for agent, agent_i in self.agent_index.items():
            if self.t + 1 < self.years:
                self.play_history[agent]["observation"][self.t +1] = country_obs_comp[agent_i,:,:]
            if self.t > 0:
                self.play_history[agent]["country_choice"][self.t] = self.sel_country[agent] if self.sel_country[agent] is not None else -10000
                self.play_history[agent]["mode_choice"][self.t] = self.entry_mode_index[self.sel_mode[agent]] if self.sel_mode[agent] is not None else -10000

        # Calculate mean LoF effect size over remainder of game for countries entered now
        mean_LoF_size = (1 - self.LoF_decay ** (self.years - self.t)) / (1 - self.LoF_decay) / (self.years - self.t)

        # Clearl old observations
        self.observations = {a: {} for a in self.agents}

        for agent, agent_i in self.agent_index.items():
            # Load country observations of current agent
            self.observations[agent]['observation'] = {'data': country_obs[agent_i,:,:], 'lookup': country_obs_lookup}

            # Load play history of opponents
            self.observations[agent]['play_hist'] = {
                'data': {competitor: self.play_history[competitor] for competitor in self.agents if competitor != agent}
                if self.num_firms > 1 \
                else {'NoComp': [{"observation": np.ones_like(self.play_history[agent]["observation"]) * -10000,
                                  "country_choice": None, "mode_choice": None}]},
                'lookup': country_obs_lookup_comp}

            # Load country observations for competing agents
            self.observations[agent]['competitors'] =  {
                'data': {comp: country_obs_comp[comp_i,:,:] for comp, comp_i in self.agent_index.items() if comp != agent}
                if self.num_firms > 1 else {'NoComp': np.ones_like(country_obs_comp[agent_i,:,:]) * -10000},
                'lookup': country_obs_lookup_comp}

            # Create action mask
            self.observations[agent]['action_mask'] = self.action_mask_budget[agent_i,:]

            # Create environment context observations
            self.observations[agent]['context'] = {
                # Foundational game size - 2
                'num_countries': self.countries, # How many countries are there in the game
                'num_agents': self.num_firms, # How many competitors are in the game

                # Time related variables - 4
                'num_years': self.years, # How long is the game
                'curr_year': self.t, # How many periods played
                'peak_y_in_ib': self.peak_y_in_ib,  # How many years in IB will give maximum experience benefit
                'fma': self.fma,  # How long does the first mover advantage last

                # Cost consideration variables - 4
                'WOS_cost': self.min_cap['WOS'], #- self.Pi[:, self.t].mean()) / self.Pi[:, self.t].std(), # How much is expansion cost relative to mean market sizes
                'JV_cost': self.min_cap['JV'], #- self.Pi[:, self.t].mean()) / self.Pi[:, self.t].std(),# How much is expansion cost relative to mean market sizes
                'cumu_profit': self.cumu_profit[agent_i],
                'wealth_share': self.wealth_share[agent_i, self.t],

                # Market dynamics - 2
                'sigma': (self.sigma - 3) / (7-3), # How strong are random shocks, scaled to parametric min-max range
                'saving_rate': self.saving_rate, # What is savings rate on unused income

                # Experience related scores - 4
                'exp': self.int_exp[agent_i],  # How much experience does agent currently have
                'exp_int_uncert_power': self.exp_int_uncert_power,  # How strong is the mitigating effect of experience on internal uncertainty
                'exp_comp_power': self.exp_comp_power,  # How much use is experience to offset competitive effects
                'local_global_exch_fact': self.local_global_exch_fact,  # How much use is global experience to local competition and LoF

                # LoF / Local Learning - 3
                'LoF_strength': self.LoF_strength,  # How strong are LoF
                'LoF_decay': self.LoF_decay,  # How fast to LoF decay
                'mean_LoF_size': mean_LoF_size, # How much LoF will on average be experienced for the remainder of the game

                # Competition & Branding - 4
                'comp_int': self.comp_int, # How strong is competitive intensity
                'brand_value': self.brand_value[agent_i], # How strong is brand at the moment
                'brand_power': self.brand_power, # How relevant is brand value to competition
                'brand_degradation': self.brand_degradation, # How strongly do free-riding partners degrade brand

                # JV advantageousness - 4
                'int_uncert_power': self.int_uncert_power, # Strength of internal uncertainty
                'partner_scaling_factor': (self.partner_scaling_factor-3) / (6 - 3), # How many partners are available in each country; higher value means easier to get good partners
                'loc_partn_int_uncert_power': self.loc_partn_int_uncert_power, # How strong is the mitigating effect of a good partner on internal uncertainty
                'JV_local_mitigation': self.JV_local_mitigation, # How much mitigation does a JV bring to external uncertainty and LoF
            }

    def calculate_payoffs(self):
        # Calculate profits
        # Select presences
        presences = self.p[:,:, self.t]
        comms = self.p_comm[:,:, self.t]

        # Calculate types of presences for each agent in each country
        JV_presences = (presences - comms) / 0.5
        WOS_presences = comms // 1

        # Calculate baseline profits
        pi_i_t = self.Pi[np.newaxis, :, self.t] * comms

        ### Calculate competition losses
        # Calculate mitigations of competitive intensity from brand value and experience
        brand_offset = (1-(self.brand_power * self.brand_value))
        exp_offset = (1- (self.exp_comp_power * self.app_local_exp))
        comp_int_mitigation = brand_offset[:, np.newaxis] * exp_offset

        # Get all the markets entered by the current agent as the first entrant
        time_in_market = np.sum(self.p[:,:,:self.t], axis=-1)

        max_val = np.max(time_in_market, axis=0)
        second_max_val = np.partition(time_in_market, -2, axis=0)[-2, :]

        # Check if time in market matches max, but doesn't match second max (which implies simultaneous entry)
        first_to_market = ((time_in_market == max_val[np.newaxis,:]) & (time_in_market != second_max_val[np.newaxis,:]))

        # Baseline losses from competition
        comp_loss_base = pi_i_t * self.comp_int * comp_int_mitigation

        # Calculate time in market vs FMA; if player is already longer than FMA in market, FMA does not help
        remaining_fma = np.clip(time_in_market / self.fma, 0, 1.0)

        # Deduct competition losses
        if self.granular_comp_loss:
            # Sum across players and subtract each player; gives for each player total FMA against each other player
            full_fma = np.sum(remaining_fma, axis=0)[np.newaxis,:] - remaining_fma

            # Num competitors in market
            num_competitors_in_market = np.sum(presences, axis=0)[np.newaxis, :] - presences

            # Where first to market, subtract losses based on respective FMA
            comp_loss_first = first_to_market * comp_loss_base * full_fma

            # Where not first to market subtract full for each player
            comp_loss_last = (1-first_to_market) * comp_loss_base * num_competitors_in_market

        else:
            # Calculate competition loss as NOT first to market
            # Take the FMA, with the most impact always excluding the player who was first
            max_fma = np.max(remaining_fma * (~first_to_market), axis = 0)

            # Subtract based on the most highly competing player
            comp_loss_first = first_to_market * comp_loss_base * max_fma

            # Subtract full in any way
            comp_loss_last = (1 - first_to_market) * comp_loss_base



        # Calculate intermediate profit after deduction from competition and LoF
        int_profits = pi_i_t \
                      - comp_loss_first \
                      - comp_loss_last

        # Calculate LoF loss
        lof_loss = int_profits * self.players_LoF \
                    * (1-self.app_local_exp) \
                    * (1 - JV_presences * self.JV_local_mitigation)

        int_profits -= lof_loss

        # Calculate degree of internal uncertainty (1 = high uncertainty, 0 = low uncertainty)
        base_uncertainty = (1 - self.players_corr) ** self.int_uncert_power

        # Calculate mitigation effects of internal uncertainty
        # - for JV entries the integrity score of the chosen local partner is used
        # - for WOS entries, current experience is used
        mitig_effects = JV_presences * self.chosen_partners_integrity * self.loc_partn_int_uncert_power \
                      + WOS_presences * np.minimum(self.int_exp * self.exp_int_uncert_power,1)[:, np.newaxis]

        # Loss from internal uncertainty is profit * times base uncertainty, reduced by size of experience
        internal_uncertainty_loss = int_profits * base_uncertainty * (1-mitig_effects)

        int_profits -= internal_uncertainty_loss

        # Calculate losses from external uncertainty
        external_uncertainty = 1 - self.govern_qual

        # Realization of adverse host country actions
        proba = self.ext_uncertainty_probas[:, self.t]

        # Calculation of external uncertainty loss
        external_uncertainty_loss = int_profits * \
                                    (external_uncertainty >= proba)[np.newaxis,:] *\
                                    external_uncertainty * \
                                    (1 - JV_presences * self.JV_local_mitigation)

        int_profits -= external_uncertainty_loss

        return int_profits

    def update_player_stats(self):
        # Select presences
        presences = self.p[:, :, self.t]
        comms = self.p_comm[:,:, self.t]
        time_in_market = np.sum(self.p[:,:,:self.t+1], axis=-1)
        JV_presences = (presences - comms) / 0.5

        # Calculate new international experience
        # Calculate % of foreign assets, by looking at commitments (i.e., JV accounts less than WOS)
        foreign_assets = np.sum(comms, axis=1) - 1
        foreign_assets_perc = foreign_assets / (foreign_assets + 1)

        # Calculate years in IB - which is each year, in which there is presence in more than 1 country (home country)
        years_in_int_bus = np.sum(np.sum(self.p[:, :, :self.t+1], axis=1) > 1, axis=-1)

        # Calculate experience as weighted average from years in IB (capped by max) and foreign assets
        # Experience only starts after enough countries have been entered for meaningful learning
        self.int_exp = (
                (1 - self.foreign_asset_weight) * np.clip(years_in_int_bus / self.peak_y_in_ib, 0, 1)
                + self.foreign_asset_weight * np.clip(foreign_assets_perc, 0, 1)
        )

        # Calculate host country experience as inverse of decayed LoF impact
        self.local_exp = 1 - self.LoF_decay ** time_in_market

        # Calculate applicable local experience: Local experience, + the any additionally available global experience at the interchangability factor
        self.app_local_exp = (self.local_exp +
                              np.maximum(self.int_exp[:, np.newaxis] - self.local_exp, 0) * self.local_global_exch_fact)

        # Calculate losses in brand value for JV locations
        brand_losses = JV_presences * (
                    (self.free_riding_probas[:, self.t][np.newaxis, :] >= self.chosen_partners_integrity) *
                    ((1 - self.chosen_partners_integrity) * self.country_weights[:, self.t][np.newaxis,
                                                            :] * self.brand_degradation))

        # Deduct brand value - note that brand value cannot go below zero
        self.brand_value = np.maximum(self.brand_value - np.sum(brand_losses, axis=1), 0)

        # Calculate wealth share of agent in world

        # If there are any negative profits in the episode, adjust all profits by adding the absolute value of the smallest negative profit to all profits
        base_profits = self.cumu_profit
        if np.min(self.cumu_profit) < 0:
            base_profits += np.abs(np.min(self.cumu_profit))

        total_profits = base_profits + self.total_round_gains / self.saving_rate
        game_total = np.sum(total_profits)


        # Assign rewards to all firms based as a ratio of their profits
        for agent, agent_i in self.agent_index.items():
            self.wealth[agent_i, self.t] = total_profits[agent_i]
            self.wealth_share[agent_i, self.t] = total_profits[agent_i] / game_total * self.num_firms

    def save_env(self):
        # Create dict with Env parameters
        env_dict = dict()

        # env_dict[''] = self.
        env_dict['env_id'] = self.id
        env_dict['world_version'] = self.version
        env_dict['reward_type'] = self.reward_type
        env_dict['granular_comp_loss'] = self.granular_comp_loss
        env_dict['entry_modes'] = self.entry_modes
        env_dict['entry_mode_comm'] = self.entry_mode_comm
        env_dict['entry_mode_index'] = self.entry_mode_index

        env_dict['possible_agents'] = self.possible_agents
        env_dict['agent_index'] = self.agent_index

        env_dict['num_countries'] = self.countries
        env_dict['num_years'] = self.years
        env_dict['num_sub_rounds'] = self.num_sub_rounds
        env_dict['num_firms'] = self.num_firms
        env_dict['seed'] = self.seed
        env_dict['comp_int'] = self.comp_int
        env_dict['fma'] = self.fma
        env_dict['base_min_cap'] = self.base_min_cap
        env_dict['min_cap'] = self.min_cap
        env_dict['saving_rate'] = self.saving_rate
        env_dict['alpha'] = self.alpha
        env_dict['countries_size_spread'] = self.countries_size_spread
        env_dict['countries_size'] = self.countries_size.tolist()
        env_dict['sigma'] = self.sigma
        env_dict['base_growth'] = self.base_growth
        env_dict['Pi'] = self.Pi.tolist()
        env_dict['correlation'] = self.correlation.tolist()
        env_dict['LoF_strength'] = self.LoF_strength
        env_dict['LoF'] = self.LoF.tolist()
        env_dict['LoF_decay'] = self.LoF_decay
        env_dict['partner_scaling_factor'] = self.partner_scaling_factor
        env_dict['govern_qual'] = self.govern_qual.tolist()
        env_dict['ext_uncertainty_probas'] = self.ext_uncertainty_probas.tolist()
        env_dict['JV_local_mitigation'] = self.JV_local_mitigation
        env_dict['peak_y_in_ib'] = self.peak_y_in_ib
        env_dict['foreign_asset_weight'] = self.foreign_asset_weight
        env_dict['local_global_exch_fact'] = self.local_global_exch_fact
        env_dict['exp_comp_power'] = self.exp_comp_power
        env_dict['brand_power'] = self.brand_power
        env_dict['brand_degradation'] = self.brand_degradation
        env_dict['exp_int_uncert_power'] = self.exp_int_uncert_power
        env_dict['loc_partn_int_uncert_power'] = self.loc_partn_int_uncert_power
        env_dict['int_uncert_power'] = self.int_uncert_power
        env_dict['initial_capital'] = self.initial_capital

        # Convert each country's partner list and chosen partners from np array to list
        env_dict['partner_lists'] = [country_partner_list.tolist() for country_partner_list in self.partner_lists]

        # Convert np arrays to list for each agent and then store to main file
        p = dict()
        p_comm = dict()
        yearly_profits = dict()
        yearly_cumu_profits = dict()
        yearly_country_profits = dict()
        yearly_rewards = dict()
        yearly_int_exp = dict()
        yearly_local_exp = dict()
        yearly_app_local_exp = dict()
        yearly_brand_value = dict()
        yearly_action = dict()
        yearly_action_mask = dict()
        yearly_action_mask_budget = dict()
        home_countries = dict()
        chosen_partners_integrity = dict()
        wealth = dict()
        wealth_share = dict()

        for agent, agent_i in self.agent_index.items():
            home_countries[agent] = int(self.firms[agent])

            chosen_partners_integrity[agent] = self.chosen_partners_integrity[agent_i, :].tolist()

            p[agent] = self.p[agent_i,:,:].tolist()
            p_comm[agent] = self.p_comm[agent_i,:,:].tolist()
            yearly_profits[agent] = self.yearly_profits[agent].tolist()
            yearly_cumu_profits[agent] = self.yearly_cumu_profits[agent].tolist()
            yearly_country_profits[agent] = self.yearly_country_profits[agent].tolist()
            yearly_rewards[agent] = self.yearly_rewards[agent].tolist()
            yearly_int_exp[agent] = self.yearly_int_exp[agent].tolist()
            yearly_local_exp[agent] = self.yearly_local_exp[agent].tolist()
            yearly_app_local_exp[agent] = self.yearly_app_local_exp[agent].tolist()
            yearly_brand_value[agent] = self.yearly_brand_value[agent].tolist()
            yearly_action[agent] = self.yearly_action[agent].tolist()
            yearly_action_mask[agent] = self.yearly_action_mask[agent].tolist()
            yearly_action_mask_budget[agent] = self.yearly_action_mask_budget[agent].tolist()

            wealth[agent] = self.wealth[agent_i, :].tolist()
            wealth_share[agent] = self.wealth_share[agent_i, :].tolist()


        env_dict['p'] = p
        env_dict['p_comm'] = p_comm
        env_dict['yearly_profits'] = yearly_profits
        env_dict['yearly_cumu_profits'] = yearly_cumu_profits
        env_dict['yearly_country_profits'] = yearly_country_profits
        env_dict['yearly_rewards'] = yearly_rewards
        env_dict['yearly_int_exp'] = yearly_int_exp
        env_dict['yearly_local_exp'] = yearly_local_exp
        env_dict['yearly_app_local_exp'] = yearly_app_local_exp
        env_dict['yearly_int_exp'] = yearly_int_exp
        env_dict['yearly_brand_value'] = yearly_brand_value
        env_dict['yearly_action'] = yearly_action
        env_dict['yearly_action_mask'] = yearly_action_mask
        env_dict['yearly_action_mask_budget'] = yearly_action_mask_budget
        env_dict['home_countries'] = home_countries

        env_dict['chosen_partners_integrity'] = chosen_partners_integrity

        env_dict['wealth'] = wealth
        env_dict['wealth_share'] = wealth_share

        # Create folder if not existing
        if not os.path.exists(Path(self.path)):
            os.makedirs(Path(self.path))

        # Dump Env parameters in JSON file
        with open(Path(self.path) / f'{self.id}.dat', 'w') as jf:
            json.dump(env_dict, jf, indent=4)

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def get_data_dict(self):
        # Create data dict for all variables independent of year, country, player parametrization

        data_dict = dict()

        data_dict['granular_comp_loss'] = self.granular_comp_loss
        data_dict['mode_commitments'] = self.entry_mode_comm
        data_dict['min_cap'] = self.base_min_cap
        data_dict['initial_capital'] = self.initial_capital
        data_dict['comp_int'] = self.comp_int
        data_dict['fma'] = self.fma
        data_dict['govern_qual'] = self.govern_qual
        data_dict['LoF_strength'] = self.LoF_strength
        data_dict['LoF_decay'] = self.LoF_decay
        data_dict['alpha'] = self.alpha
        data_dict['countries_size_spread'] = self.countries_size_spread
        data_dict['sigma'] = self.sigma
        data_dict['partner_scaling_factor'] = self.partner_scaling_factor
        data_dict['JV_local_mitigation'] = self.JV_local_mitigation
        data_dict['local_global_exch_fact'] = self.local_global_exch_fact
        data_dict['exp_comp_power'] = self.exp_comp_power
        data_dict['peak_y_in_ib'] = self.peak_y_in_ib
        data_dict['foreign_asset_weight'] = self.foreign_asset_weight
        data_dict['int_uncert_power'] = self.int_uncert_power
        data_dict['loc_partn_int_uncert_power'] = self.loc_partn_int_uncert_power
        data_dict['exp_int_uncert_power'] = self.exp_int_uncert_power
        data_dict['brand_power'] = self.brand_power
        data_dict['brand_degradation'] = self.brand_degradation
        data_dict['saving_rate'] = self.saving_rate
        data_dict['countries_size'] = self.countries_size.tolist()

        return data_dict


@register_simulation("ROT")
class FirmWorldEnv_ROT(ParallelEnv):
    def __init__(self, num_countries: int = 50, num_years: int = 50, num_sub_rounds: int = 2,
                 reward_type: str = 'PROFIT_RATIO_REWARD', num_firms: int = 3,
                 data_dict: Mapping[str, int | float | Sequence[float] | dict] = {},
                 save_results: bool = False,
                 path: Optional[Path] = None,
                 id: Optional[str] = None,
                 seed: int = 0,
                 print_actions: bool = False):
        # Version of Firmworld in order to apply correct strategy
        self.version = "ROT"

        # Path for saving results, env parameters, model files, etc.
        self.path = path
        self.save_results = save_results
        self.print_actions = print_actions

        # Set random seed for consistency in the created Env
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)

        # Generate game ID
        if id is not None:
            self.id = id
        else:
            self.id = str(uuid.uuid4())

        # Data dictionary for setting the parameters of the simulation
        self.data_dict = data_dict

        # Set reward type for the environment
        if reward_type in ['PROFIT_RATIO_REWARD', 'RANK_REWARD', 'DENSE', 'SPARSE_PROFITS', 'SCALED_SPARSE_PROFITS']:
            self.reward_type = reward_type
        else:
            raise ValueError(f"Unknown reward type: {reward_type}.")

        self.int_reward_scale = (1 if self.data_dict.get('int_reward_scale')
                          is None else self.data_dict.get('int_reward_scale'))

        self.aux_reward_scale = (1 if self.data_dict.get('aux_reward_scale')
                          is None else self.data_dict.get('aux_reward_scale'))

        self.aux_reward_lookback = (None if self.data_dict.get('aux_reward_lookback')
                          is None else self.data_dict.get('aux_reward_lookback'))

        # Competition intensity calculation type
        self.granular_comp_loss = (False if self.data_dict.get('granular_comp_loss')
                          is None else self.data_dict.get('granular_comp_loss'))

        # Set a fixed floating-point precision for all the arrays created
        self.dtype = np.float32

        # Number of countries in the simulated world
        self.countries = num_countries

        # Time - Number of years the simulation runs for
        self.years = num_years

        # Number of subrounds per year
        self.num_sub_rounds = num_sub_rounds

        # Possible agents in the simulation are the number of firms
        self.possible_agents = ["firm_%d" % firm for firm in range(num_firms)]

        self.agents = self.possible_agents[:]

        self.num_firms = num_firms

        self.agent_index = {agent: index for index, agent in enumerate(self.agents)}

        # Possible entry modes
        # WOS = Wholly Owned subsidiary, JV = Joint Venture, JV_Opt = Joint Venture with Real Option to grow or exit, Exit = Leave market, if already preset
        self.entry_modes = ['WOS', 'JV', 'JV_Opt', 'Exit']

        self.entry_mode_index = {mode: index for index, mode in enumerate(self.entry_modes)}

        # Resource commitment ratio for each entry mode
        self.entry_mode_pres = {'WOS': 1, 'JV': 1, 'JV_Opt': 1, 'Exit': 0}

        self.entry_mode_comm = ({'WOS': 1, 'JV': 0.5, 'JV_Opt': 0.5, 'Exit': 0} if self.data_dict.get('mode_commitments') is None
                                    else self.data_dict.get('mode_commitments'))

        # Create Matrix indicating, which mode is active/ inactive after the respective mode is chosen
        self.mode_to_mode_matrix = {
            'WOS': {'WOS': 0, 'JV': 0, 'JV_Opt': 0, 'Exit': 0},
            'JV': {'WOS': 0, 'JV': 0, 'JV_Opt': 0, 'Exit': 0},
            'JV_Opt': {'WOS': 1, 'JV': 0, 'JV_Opt': 0, 'Exit': 1},
            'Exit': {'WOS': 1, 'JV': 1, 'JV_Opt': 1, 'Exit': 0},
        }

        # Deactivate entry modes if specified
        self.actions_activated = np.ones(shape=(self.num_firms, self.countries * len(self.entry_modes) + 1), dtype=int)

        if self.data_dict.get('agent_wise_mode_deact') is not None:
            self.agent_wise_mode_deact = self.data_dict.get('agent_wise_mode_deact')

            # For each agent, go through list of mentioned entry modes  and deactivate in the mask
            for agent in self.agent_wise_mode_deact.keys():
                for mode in self.agent_wise_mode_deact[agent]:
                    self.actions_activated[
                        self.agent_index[agent],
                        self.entry_mode_index[mode]*self.countries : (self.entry_mode_index[mode]+1)*self.countries
                    ] = 0
        else:
            self.agent_wise_mode_deact = {}

        if self.data_dict.get('global_mode_deact') is not None:
            self.global_mode_deact = self.data_dict.get('global_mode_deact')

            # Go through list of mentioned entry modes  and deactivate in the mask for all agents
            for mode in self.global_mode_deact:
                self.actions_activated[
                    :,
                    self.entry_mode_index[mode] * self.countries: (self.entry_mode_index[mode] + 1) * self.countries
                ] = 0
        else:
            self.global_mode_deact = {}

        # Start capital value for all firms (intialized during reset)
        self.initial_capital = np.random.randint(500, 3500)
        if self.data_dict.get('initial_capital') is not None:
            self.initial_capital = self.data_dict.get('initial_capital')

        # Correlation Matrix
        z = (np.linspace(-0.5, 0.5, self.countries, dtype=self.dtype
                         ).reshape(-1, 1) -
             np.linspace(-1.5, -0.5, self.countries, dtype=self.dtype))

        self.correlation = (np.triu(z, 0) + np.triu(z, 0).T -
                            np.eye(self.countries))

        # Set competitive intensity
        if self.granular_comp_loss:
            # c: Competitive Intensity (0 < c < 1/(num_firms-1))
            self.comp_int = (np.random.uniform(0, 1.0/max(num_firms-1, 1)) )
        else:
            # c: Competitive Intensity (0 < c < 1)
            self.comp_int = (np.random.uniform(0, 1.0))

        if self.data_dict.get('comp_int') is not None:
            self.comp_int = self.data_dict.get('comp_int')

        # a: First mover's advantage in years
        self.fma = np.random.randint(1, 16)
        if self.data_dict.get('fma')is not None:
            self.fma = self.data_dict.get('fma')

        # Governance quality index of country used for external uncertainty calculation
        self.govern_qual = np.random.uniform(0, 1, self.countries)
        if self.data_dict.get('govern_qual')is not None:
            self.govern_qual = np.array(self.data_dict.get('govern_qual'))

        # Λ: Liability of Foreignness
        self.LoF_strength = np.random.uniform(0.5, 0.8)
        if self.data_dict.get('LoF_strength') is not None:
            self.LoF_strength = self.data_dict.get('LoF_strength')

        self.LoF = np.power(1 - self.correlation, 1 / self.LoF_strength)

        self.LoF_decay = np.random.uniform(0.7, 0.9)
        if self.data_dict.get('LoF_decay') is not None:
            self.LoF_decay = self.data_dict.get('LoF_decay')

        # 𝛼: Mean of the normal distribution
        self.alpha = np.random.uniform(0.8, 1.2)
        if self.data_dict.get('alpha')is not None:
            self.alpha = self.data_dict.get('alpha')

        # μ: Size of countries
        self.countries_size_spread = np.random.uniform(300, 1500)
        if self.data_dict.get('countries_size_spread')is not None:
            self.countries_size_spread = self.data_dict.get('countries_size_spread')

        self.countries_size = np.random.uniform(500, 500 + self.countries_size_spread, self.countries)
        if self.data_dict.get('countries_size')is not None:
            self.countries_size = np.array(self.data_dict.get('countries_size'))

        # Std of shocks
        self.sigma = np.random.uniform(3, 7)
        if self.data_dict.get('sigma') is not None:
            self.sigma = self.data_dict.get('sigma')

        # Static growth rate for all markets; default = 0
        self.base_growth = 0

        # Create random trajectories for economic development and external uncertainty events
        self.create_trajectories()

        # Randomly initialize country of origin for each firm
        self.firms = dict(zip(
            self.agents, np.random.choice(self.countries, len(self.agents),
                                          replace=False)))
        for agent in self.agents:
            if self.data_dict.get(agent) is not None:
                self.firms[agent] = self.data_dict.get(agent)

        # Create arrays representing LoF and correlations experienced by each player
        self.players_LoF = np.zeros(shape=(self.num_firms, self.countries), dtype=self.dtype)
        self.players_corr = np.zeros(shape=(self.num_firms, self.countries), dtype=self.dtype)

        for agent, index in self.agent_index.items():
            self.players_LoF[index, :] = self.LoF[self.firms[agent], :]
            self.players_corr[index, :] = self.correlation[self.firms[agent], :]


        # Factors based on country size and parametrization representing number of available local partners for each country
        size_factor = self.countries_size / np.min(self.countries_size)
        self.partner_scaling_factor = np.random.uniform(5, 8)
        if self.data_dict.get('partner_scaling_factor') is not None:
            self.partner_scaling_factor = self.data_dict.get('partner_scaling_factor')

        available_partners = (self.partner_scaling_factor * size_factor).astype(np.int32)

        # Integrity scores for each available partner in each country
        self.partner_lists = []
        for country in range(0, self.countries):
            self.partner_lists.append(np.random.uniform(0, 1, available_partners[country]))

        # Mitigating impact of JV on external uncertainty and LoF
        self.JV_local_mitigation = np.random.uniform(0.2, 0.5)
        if self.data_dict.get('JV_local_mitigation') is not None:
             self.JV_local_mitigation = self.data_dict.get('JV_local_mitigation')

        # Interchangeability of local and global experience
        self.local_global_exch_fact = np.random.uniform(0, 1)
        if self.data_dict.get('local_global_exch_fact') is not None:
            self.local_global_exch_fact = self.data_dict.get('local_global_exch_fact')

        # Power of experience to offset competitve pressures
        self.exp_comp_power = np.random.uniform(0, 0.5)
        if self.data_dict.get('exp_comp_power') is not None:
            self.exp_comp_power = self.data_dict.get('exp_comp_power')

        # Max years in international business that bring learning (i.e. if value=25 then from 26 years no additional benefit is gained)
        self.peak_y_in_ib = np.random.uniform(20, 50)
        if self.data_dict.get('peak_y_in_ib') is not None:
            self.peak_y_in_ib = self.data_dict.get('peak_y_in_ib')

        # Importance of share of foreign assets relative to years in IB for experience calculation
        self.foreign_asset_weight = np.random.uniform(0.3, 0.7)
        if self.data_dict.get('foreign_asset_weight') is not None:
            self.foreign_asset_weight = self.data_dict.get('foreign_asset_weight')

        # Define the strength of internal uncertainty
        # REMINDER: FINALIZE TO NEW VERSION
        if new_version:
            self.int_uncert_power = np.random.uniform(1.2, 1.4)
            if self.data_dict.get('int_uncert_power') is not None:
                self.int_uncert_power = self.data_dict.get('int_uncert_power')
        else:
            self.int_uncert_power = 1.3

        # Power of local partner integrity on internal uncertainty; At full integrity, 1=Full Mitigation, 0 = No mitigation
        self.loc_partn_int_uncert_power = np.random.uniform(0.6, 0.9)
        if self.data_dict.get('loc_partn_int_uncert_power') is not None:
            self.loc_partn_int_uncert_power = self.data_dict.get('loc_partn_int_uncert_power')

        # Power of experience on internal uncertainty through control (WOS); At full experience, 1=Full Mitigation, 0 = No Mitigation
        self.exp_int_uncert_power = np.random.uniform(0.6, 0.9)
        if self.data_dict.get('exp_int_uncert_power') is not None:
            self.exp_int_uncert_power = self.data_dict.get('exp_int_uncert_power')

        # Parameter to control the power of branding in offsetting competitive intensity
        self.brand_power = np.random.uniform(0, 1)
        if self.data_dict.get('brand_power') is not None:
            self.brand_power = self.data_dict.get('brand_power')

        # Specifies the degree to which brand erodes form free-riding local partners
        self.brand_degradation = np.random.uniform(0.5, 0.8)
        if self.data_dict.get('brand_degradation') is not None:
            self.brand_degradation = self.data_dict.get('brand_degradation')

        # Risk-free saving rate
        self.saving_rate = np.random.uniform(0.08, 0.18)
        if self.data_dict.get('saving_rate') is not None:
            self.saving_rate = self.data_dict.get('saving_rate')

        if new_version==False:
            self.option_duration = 0

            # Maximum option cost
            self.option_premium_base = np.random.uniform(0.02, 0.05)
            if self.data_dict.get('option_premium_base') is not None:
                self.option_premium_base = self.data_dict.get('option_premium_base')

            # Option cost is modulated by competitive intensity, which drives overall risk
            effective_comp_int = self.comp_int if self.granular_comp_loss else self.comp_int * max(num_firms-1, 1)

            # Option cost per country reflects general country stability and overall competitive intensity
            self.option_premia = (1-self.govern_qual) * effective_comp_int * self.option_premium_base

        # Minimum capital required to enter a new market
        self.base_min_cap = np.random.randint(4000, 8000)
        if self.data_dict.get('min_cap') is not None:
            self.base_min_cap = self.data_dict.get('min_cap')

        self.min_cap = {mode: self.base_min_cap * commitment for mode, commitment in self.entry_mode_comm.items()}

        # Exit option provides the negative investment cost of a JV
        self.min_cap['Exit'] = - self.base_min_cap * self.entry_mode_comm['JV']

        if new_version:
            if fixed_horizon:
                self.option_duration = np.random.randint(3, 7)
                if self.data_dict.get('option_duration') is not None:
                    self.option_duration = self.data_dict.get('option_duration')

                # Maximum option cost
                self.option_premium_base = np.random.uniform(0.9, 1.51)
                if self.data_dict.get('option_premium_base') is not None:
                    self.option_premium_base = self.data_dict.get('option_premium_base')

                # Option cost is modulated by competitive intensity, which drives overall risk
                if self.granular_comp_loss:
                    effective_comp_int = self.comp_int * max(num_firms - 1, 1)
                else:
                    effective_comp_int = self.comp_int * np.sqrt(num_firms)

                # Option cost per country reflects general country stability and overall competitive intensity
                self.option_premia = ((1 - self.govern_qual)) * effective_comp_int * np.sqrt(self.option_duration) * self.option_premium_base
            else:
                self.option_duration = 0
                # Maximum option cost
                self.option_premium_base = np.random.uniform(0.65, 1.35)
                if self.data_dict.get('option_premium_base') is not None:
                    self.option_premium_base = self.data_dict.get('option_premium_base')

                # Option cost is modulated by competitive intensity, which drives overall risk
                if self.granular_comp_loss:
                    effective_comp_int = self.comp_int * max(num_firms - 1, 1)
                else:
                    effective_comp_int = self.comp_int * np.sqrt(num_firms)
                # Option cost per country reflects general country stability and overall competitive intensity
                self.option_premia = ((1 - self.govern_qual)) * effective_comp_int * self.option_premium_base

        # Create mask to check budget constraints for each mode
        budget_dicts = {}
        for mode in self.entry_modes:
            budget_dicts[mode] = np.array([self.min_cap[mode]] * num_countries)

        if new_version == False or (new_version and fixed_horizon):
            # Add risk-premium
            budget_dicts['JV_Opt'] = budget_dicts['JV_Opt'] * (1 + self.option_premia)

        # Attach zero for no-action (which is alwayys free)
        budget_dicts['No_Action'] = np.array([0])

        self.budget_mask_generic = np.concatenate(list(budget_dicts.values()))

        # Initialize game variables and create dummy observations
        self.reset_game_variables()
        self.create_observations()

        # Store dimensionality of observations, context and action_space
        self.observation_spaces = {agent: Box(shape=(len(obs['observation']), self.countries),
                                   low = -np.inf, high = np.inf, dtype = self.dtype)
                                              for agent, obs in self.observations.items()}

        self.context_spaces = {agent: Discrete(len(obs['context'])) for agent, obs in self.observations.items()}

        self.action_spaces = {agent: Discrete(len(obs['action_mask'])) for agent, obs in self.observations.items()}

    def reset(self, seed=None, reset_trajectories=False):
        np.random.seed(self.seed if seed is None else seed)
        random.seed(self.seed if seed is None else seed)

        # Reset trajectories for economic development and external uncertainty
        if reset_trajectories:
            self.create_trajectories()

        # Reset all game variables from previous gameplays
        self.reset_game_variables()

        # Update player stats
        self.update_player_stats()

        # Create observations for all players
        self.create_observations()

        # Create info dict with current cumulative profits + value of investments
        infos = {agent: self.wealth[agent_i, self.t] for agent, agent_i in self.agent_index.items()}

        return self.observations, infos

    def step(self, actions):
        rewards = dict(zip(self.agents, [0] * len(self.agents)))
        infos = dict(zip(self.agents, [0] * len(self.agents)))

        terminations = {a: False for a in self.agents}
        truncations = {a: False for a in self.agents}

        current_profits = np.zeros(self.num_firms, dtype=self.dtype)

        self.sel_country = {a: None for a in self.agents}
        self.sel_mode = {a: None for a in self.agents}

        # If first sub-round was played, increment simulation time-step (year)
        if self.sub_round == self.num_sub_rounds:
            # Update year counter
            self.t += 1
            self.sub_round = 0

            # Carry forward countries-present-at from the previous year
            self.p[:, :, self.t] = self.p[:, :, self.t - 1]
            self.p_exited_JVs[:, :, self.t] = self.p_exited_JVs[:, :, self.t - 1]
            self.p_comm[:, :, self.t] = self.p_comm[:, :, self.t - 1]

            if new_version:
                if fixed_horizon == False:
                    self.p_JV_Opt[:, :, self.t] = self.p_JV_Opt[:, :, self.t - 1]

            # Used to store mode and country
            self.sel_action_round = {a: [] for a in self.agents}

            # Used to store action indices
            self.round_actions = np.ones((self.num_firms, self.num_sub_rounds)) * -1

        self.sub_round += 1

        # Indicator whether a valid action was taken (i.e., no terminations or do-nothing)
        valid_active_action = {a: False for a in self.agents}

        # Validate submitted actions and populate

        # Shuffle agents for fairness in local partner selection, if multiple firms enter same country with JV
        agents_shuffeled = list(self.agent_index.items())
        random.shuffle(agents_shuffeled)

        # Process the submitted actions
        for agent, agent_i in agents_shuffeled:
            if actions[agent] is None:
                # The agent is/has been dead
                terminations[agent] = True
                current_profits[agent] = None
            elif self.action_mask_budget[agent_i, actions[agent]] == 0:
                # Invalid action - Firm already cannot afford action or is already present
                terminations[agent] = True
                print('Warning: Invalid action posted')
            else:  # Valid action
                # Store action for later saving
                self.round_actions[agent_i, self.sub_round - 1] = actions[agent]

                if actions[agent] == self.countries * len(self.entry_modes):  # None Action - Do nothing
                    pass
                else:
                    # Actions represent stacked array for each country x entry_mode combination
                    # Using the modulo operator with total number of countries allows to extract the country only
                    self.sel_country[agent] = actions[agent] % self.countries
                    # Dividing by the total number of countries and rounding down, provides the index of the entry mode, which is used to retrieve entry mode name
                    self.sel_mode[agent] = self.entry_modes[int(np.floor(actions[agent]/self.countries))]

                    valid_active_action[agent] = True

                    # Deduct expansion cost (or negative exit compensation) from current holdings
                    self.cumu_profit[agent_i] -= self.budget_mask[agent_i, actions[agent]]

                    # If mode is a JV with option, adjust cost of WOS
                    if self.sel_mode[agent] == 'JV_Opt':
                        self.budget_mask[agent_i, self.sel_country[agent] + self.entry_mode_index['WOS'] * self.countries] = (
                                (self.entry_mode_comm['WOS'] - self.entry_mode_comm['JV']) * self.min_cap['WOS'])

                        if new_version:
                            if fixed_horizon:
                                # Flag expiry date of the option for the player and that country
                                self.JV_Opt_expiry[agent_i, self.sel_country[agent]] = self.t + self.option_duration
                            else:
                                # Flag that JV with option was chosen
                                self.p_JV_Opt[agent_i, self.sel_country[agent], self.t] = 1
                    else:
                        if new_version:
                            if fixed_horizon:
                                # If any other action than JV with Option for a specific country - reset the flag
                                self.JV_Opt_expiry[agent_i, self.sel_country[agent]] = -1
                            else:
                                # If any other action than JV with Option, reset flag
                                self.p_JV_Opt[agent_i, self.sel_country[agent], self.t] = 0

                    if self.sel_mode[agent] == 'Exit':
                        # If mode is Exit, reset WOS cost to full price
                        self.budget_mask[agent_i, self.sel_country[agent] + self.entry_mode_index['WOS'] * self.countries] = self.min_cap['WOS']

                        # In case of exit assign the local presence to a dummy MNE, for the purpose of competition loss calculation (inclusive of current year)
                        self.p_exited_JVs[0, self.sel_country[agent], :self.t+1] = np.maximum(
                            self.p_exited_JVs[0, self.sel_country[agent], :self.t+1],
                            self.p[agent_i, self.sel_country[agent], :self.t+1]
                        )

                    # If country is left or full commitment, reset the partners integrity score
                    if self.sel_mode in ['Exit', 'WOS']:
                        self.chosen_partners_integrity[agent_i, self.sel_country[agent]] = 0

                    # Update the indicator variable based on the new country entered (or exited)
                    self.p[agent_i, self.sel_country[agent], self.t] = self.entry_mode_pres[self.sel_mode[agent]]
                    self.p_comm[agent_i, self.sel_country[agent], self.t] = self.entry_mode_comm[self.sel_mode[agent]]

                    # Store the actions executed by a player in this round
                    self.sel_action_round[agent].append({'country': self.sel_country[agent],
                                                         'mode': self.sel_mode[agent]})

                    # Disable any further action for the same country to prevent double actions through subrounds
                    for mode, ind in self.entry_mode_index.items():
                        self.action_mask[agent_i, self.sel_country[agent] + ind * self.countries] = 0

                    # If JV is used as entry mode
                    if self.sel_mode[agent] in ['JV', 'JV_Opt']:
                        # Check if local partners are still available
                        if self.avail_partner[self.sel_country[agent]].size > 0:
                            # Choose local partner at random, whereas more experience enables better choice
                            # Compare quality with mean and square ratios, to overemphasize very good partners and deprioritize very bad ones
                            importances = np.power(self.avail_partner[self.sel_country[agent]] / self.avail_partner[self.sel_country[agent]].mean(), 2)
                            skill_weights = importances / importances.sum()
                            random_weights = np.ones_like(self.avail_partner[self.sel_country[agent]]) / len(self.avail_partner[self.sel_country[agent]])

                            # Calculate probabilties as weighted average of skilled choice and random choice, weighted by international experience
                            weights = self.int_exp[agent_i] * skill_weights + (1-self.int_exp[agent_i]) * random_weights
                            choice = np.random.choice(np.arange(self.avail_partner[self.sel_country[agent]].size), p=weights)

                            # Assign integrity score of chosen local partner for that respective country
                            self.chosen_partners_integrity[agent_i, self.sel_country[agent]] = self.avail_partner[self.sel_country[agent]][choice]

                            # Delete chosen partner from list of available partners
                            self.avail_partner[self.sel_country[agent]] = np.delete(self.avail_partner[self.sel_country[agent]], choice)
                        else:
                            # If no partners available anymore, assign a bad partner
                            self.chosen_partners_integrity[agent_i, self.sel_country[agent]] = 0.01

        # Only calculate profits if sub round counter was reset to 0
        if self.sub_round == self.num_sub_rounds:
            if fixed_horizon:
                # Check options that expire this round
                expired_options = self.JV_Opt_expiry == self.t
                agent_i_list, country_list = np.where(expired_options)

                reverse_agent_index = {value: key for key, value in self.agent_index.items()}

                # Iterate over expired options - and treat it as an automatic change from JV_Opt to JV
                for agent_i, country_id in zip(agent_i_list, country_list):
                    self.sel_action_round[reverse_agent_index[agent_i]].append({'country': country_id,
                                                         'mode': 'JV'})

                    # Reset expiry
                    self.JV_Opt_expiry[agent_i, country_id] = -1


            # Update action mask to allow any allowed action again
            for agent, agent_i in self.agent_index.items():
                for action_tuple in self.sel_action_round[agent]:
                    for mode, ind in self.entry_mode_index.items():
                        self.action_mask[agent_i, action_tuple['country'] + ind * self.countries] = \
                        self.mode_to_mode_matrix[action_tuple['mode']][mode]


            # Calculate payoffs from country presences
            int_profits = self.calculate_payoffs()

            # Store country wise round profits
            self.country_round_profits = int_profits

            # Calculate current profits for the agent
            self.total_round_gains = np.sum(int_profits, axis=1)
            current_profits += self.total_round_gains

            # Calculate interest gains
            interest_gains = self.cumu_profit * self.saving_rate
            current_profits += interest_gains

            # Add all profits to agents' budgets
            self.cumu_profit += current_profits

            if self.print_actions:
                print(f"\nRound {self.t}")
                for agent, agent_i in self.agent_index.items():
                    print_string = ""
                    if valid_active_action[agent]:
                        print_string += f"{agent}: Country {self.sel_country[agent]}, Mode {self.sel_mode[agent]}"
                    elif self.action_mask_budget[agent_i, :].sum() > 1:
                        print_string += f"{agent}: No action by choice"
                    else:
                        print_string += f"{agent}: No action by force"

                    print_string += f", Country Profits: {self.total_round_gains[agent_i]:.0f}"
                    print_string += f", Interest Profits: {interest_gains[agent_i]:.0f}"
                    print_string += f", Capital New: {self.cumu_profit[agent_i]:.0f}"
                    print(print_string)

            # Update player statistics for experience values and brand value
            self.update_player_stats()

        # Adjust action mask for budget constraints and deactivated actions
        self.action_mask_budget = (self.cumu_profit[:, np.newaxis] >= self.budget_mask) * self.action_mask * self.actions_activated

        if (self.reward_type == 'PROFIT_RATIO_REWARD') and (self.sub_round == self.num_sub_rounds):
            # Calculate change in wealth share for each agent
            wealth_delta = self.wealth_share[:, self.t] - self.wealth_share[:, self.t - 1]

            wealth_outperformance = {}
            # Assign rewards to all firms based as a ratio of their profits and potential auxiliary rewards
            for agent, agent_i in self.agent_index.items():
                # Check if agent outperformed saving rate (if lookback is set)
                wealth_outperformance[agent] = 0
                if self.aux_reward_lookback is not None:
                    if self.t >= self.aux_reward_lookback:
                        wealth_outperformance[agent] = (np.power(self.wealth[agent_i, self.t] /
                                                        self.wealth[agent_i, self.t - self.aux_reward_lookback],
                                                                 1/ self.aux_reward_lookback)
                                                        - self.saving_rate - 1)

                # Assign total intermediary rewards based - scale by scaling factor
                rewards[agent] = (wealth_delta[agent_i] * self.int_reward_scale
                                  + wealth_outperformance[agent] * self.aux_reward_scale)

        # Create observations (directly alters self.observations)
        self.create_observations()

        # Check if the episode is over & create rewards
        if (self.t + 1 == self.years) and (self.sub_round == self.num_sub_rounds):
            # Indicate end of episode for all agents
            truncations = {a: True for a in self.agents}

            if self.reward_type == 'PROFIT_RATIO_REWARD':
                # If there are any negative profits in the episode, adjust all
                # profits by adding the absolute value of the smallest negative
                # profit to all profits
                base_profits = self.cumu_profit
                if np.min(self.cumu_profit) < 0:
                    base_profits += np.abs(np.min(self.cumu_profit))

                total_profits = base_profits + self.total_round_gains / self.saving_rate
                game_total = np.sum(total_profits)

                # Assign rewards to all firms based as a ratio of their profits
                for agent, agent_i in self.agent_index.items():
                    rewards[agent] = total_profits[agent_i] / game_total * self.num_firms
            else:
                raise ValueError(f"Unknown reward type: {self.reward_type}.")


        for agent, agent_i in self.agent_index.items():
            # Create info dict with current cumulative profits + value of investments
            if self.sub_round == self.num_sub_rounds:
                infos[agent] = self.wealth[agent_i, self.t]
            else:
                infos[agent] = self.wealth[agent_i, self.t-1]

            # Keep track of yearly profits for logging
            if self.save_results and self.sub_round == self.num_sub_rounds:
                self.yearly_profits[agent][self.t] = current_profits[agent_i]
                self.yearly_cumu_profits[agent][self.t] = self.cumu_profit[agent_i]
                self.yearly_country_profits[agent][self.t] = int_profits[agent_i, :]
                self.yearly_rewards[agent][self.t] = rewards[agent]
                self.yearly_int_exp[agent][self.t] = self.int_exp[agent_i]
                self.yearly_local_exp[agent][self.t] = self.local_exp[agent_i]
                self.yearly_app_local_exp[agent][self.t] = self.app_local_exp[agent_i]
                self.yearly_chosen_partners_integrity[agent][self.t] = self.chosen_partners_integrity[agent_i, :]
                self.yearly_brand_value[agent][self.t] = self.brand_value[agent_i]
                self.yearly_action[agent][self.t,:] = self.round_actions[agent_i,:]
                self.yearly_action_mask[agent][self.t] = self.action_mask[agent_i]
                self.yearly_action_mask_budget[agent][self.t] = self.action_mask_budget[agent_i]

                if new_version and fixed_horizon:
                    self.yearly_option_expiry_t[agent][self.t] = self.JV_Opt_expiry[agent_i, :]


        if (self.t + 1 == self.years) & self.save_results & (self.sub_round == self.num_sub_rounds):
            self.save_env()

        return self.observations, rewards, terminations, truncations, infos

    def reset_game_variables(self):
        # Indicator variables for representing presence of a firm in a country
        self.p = np.zeros(shape=(self.num_firms, self.countries, self.years), dtype=int)

        # Placeholder for presences of JVs, that were abandoned by the original MNE
        self.p_exited_JVs = np.zeros(shape=(1, self.countries, self.years), dtype=int)

        # Commitment variables for representing presence of a firm in a country
        self.p_comm = np.zeros(shape=(self.num_firms, self.countries, self.years), dtype=self.dtype)

        if new_version:
            if fixed_horizon:
                self.JV_Opt_expiry = np.ones(shape=(self.num_firms, self.countries), dtype=self.dtype) * -1
            else:
                # Indicator for JV presences with options
                self.p_JV_Opt = np.zeros(shape=(self.num_firms, self.countries, self.years), dtype=self.dtype)

        # Mark countries of origin for firms
        for agent, index in self.agent_index.items():
            self.p[index, self.firms[agent], 0] = 1
            self.p_comm[index, self.firms[agent], 0] = 1

        # Create integrity of chosen partners
        self.chosen_partners_integrity = np.zeros(shape=(self.num_firms, self.countries), dtype=self.dtype)


        # Action mask for indicating valid actions (countries a firm can enter with each entry mode) at a time-step
        # +1 added for no action case
        self.action_mask = np.ones(shape=(self.num_firms, self.countries * len(self.entry_modes) + 1), dtype=int)

        # Exit is not available per default
        self.action_mask[:, self.countries * self.entry_mode_index['Exit'] : self.countries * self.entry_mode_index['Exit'] + self.countries] = 0

        # Create action mask with budget considering budget constraints
        self.action_mask_budget = np.ones(shape=(self.num_firms, self.countries * len(self.entry_modes) + 1), dtype=int)

        # Create budget mask for each player from the generic template
        self.budget_mask = np.tile(self.budget_mask_generic, (self.num_firms, 1))

        # Remove home country of each firm as valid action
        for agent, index in self.agent_index.items():
            for mode, ind in self.entry_mode_index.items():
                self.action_mask[index, self.firms[agent] + ind * self.countries] = 0

        # Initialize cumulative profits of firms at the beginning of an episode (Initial Capital)
        self.cumu_profit = np.ones(self.num_firms, dtype=self.dtype) * self.initial_capital

        # Adjust action mask for budget constraints
        self.action_mask_budget = (self.cumu_profit[:, np.newaxis] >= self.budget_mask) * self.action_mask * self.actions_activated

        # Create play history for each agent
        self.play_history = {agent: {'observation': np.ones(shape=(self.years * self.num_sub_rounds, 13, self.countries), dtype=self.dtype) * -10000,
                                     'country_choice': np.ones(self.years * self.num_sub_rounds, dtype=int) * -10000,
                                     'mode_choice': np.ones(self.years * self.num_sub_rounds, dtype=int) * -10000
                                     }
                             for agent in self.agents}

        # Internationalization experience of firms
        self.int_exp = np.zeros(self.num_firms, dtype=self.dtype)

        # Local market experience for each firm
        self.local_exp = np.zeros(shape=(self.num_firms, self.countries), dtype=self.dtype)

        # Applicable local experience calculated from local and any additional global experience if transferable
        self.app_local_exp = np.zeros(shape=(self.num_firms, self.countries), dtype=self.dtype)

        # Initialize brand value for each player; Starts at perfect brand initially
        self.brand_value = np.ones(self.num_firms, dtype=self.dtype)

        # Episode time (years) counter
        self.t = 0
        self.sub_round = self.num_sub_rounds

        # Restore available partners
        self.avail_partner = copy.deepcopy(self.partner_lists)

        # Variables to store selected country and mode in eeach round
        self.sel_country = {a: None for a in self.agents}
        self.sel_mode = {a: None for a in self.agents}

        self.observations = {a: {} for a in self.agents}

        # Caluclate profit from home country to evaluate wealth state
        int_profits = self.calculate_payoffs()
        self.country_round_profits = np.zeros_like(int_profits)
        self.total_round_gains = np.sum(int_profits, axis=1)

        # Keep track of total wealth per player
        self.wealth_share = np.zeros(shape=(self.num_firms, self.years), dtype=self.dtype)
        self.wealth = np.zeros(shape=(self.num_firms, self.years), dtype=self.dtype)

        if self.save_results:
            self.yearly_profits = {a: np.zeros((self.years)) for a in
                                   self.agents}
            self.yearly_cumu_profits = {a: np.zeros((self.years)) for a in
                                   self.agents}
            self.yearly_country_profits = {a: np.zeros((self.years, self.countries)) for a in
                                       self.agents}
            self.yearly_rewards = {a: np.zeros((self.years)) for a in
                                        self.agents}
            self.yearly_int_exp = {a: np.zeros((self.years)) for a in
                                   self.agents}
            self.yearly_local_exp = {a: np.zeros((self.years, self.countries)) for a in
                                   self.agents}
            self.yearly_app_local_exp = {a: np.zeros((self.years, self.countries)) for a in
                                   self.agents}
            self.yearly_chosen_partners_integrity = {a: np.zeros((self.years, self.countries)) for a in
                                         self.agents}
            self.yearly_brand_value = {a: np.ones((self.years)) for a in
                                   self.agents}
            self.yearly_action = {a: np.zeros((self.years, self.num_sub_rounds)) for a in
                               self.agents}
            self.yearly_action_mask = {a: np.ones((self.years, self.countries * len(self.entry_modes) + 1)) for a in
                                   self.agents}
            self.yearly_action_mask_budget = {a: np.ones((self.years, self.countries * len(self.entry_modes) + 1)) for a in
                                       self.agents}

            if new_version and fixed_horizon:
                self.yearly_option_expiry_t = {a: np.ones((self.years, self.countries)) * -1 for a in
                                               self.agents}

    def create_trajectories(self):
        # Π: Initialize/Reset Market Size - For all the countries and all years
        self.Pi = np.zeros(shape=(self.countries, self.years),
                           dtype=self.dtype)

        # Calculate Market Size for year-0; do not accept values below 0.1, to avoid negative countries
        self.Pi[:, 0] = np.maximum(np.random.multivariate_normal(
            mean=[self.alpha] * self.countries,
            cov=self.correlation), 0.1) * self.countries_size

        # Sample and iteratively calculate Market Size for the entire episode
        for t in range(1, self.years):
            # Sample base shocks with mean zero, covariance based on countries' correlations
            base_shocks = np.random.multivariate_normal(
                mean=[0] * self.countries, cov=self.correlation) * self.sigma / 100

            # Adjust negative shocks based on governance quality; 1 +  half of governance quality produced reasonably sized results
            adjusted_shocks = ((base_shocks >= 0) * base_shocks +
                               -np.power(-((base_shocks < 0) * base_shocks), (1 + self.govern_qual / 2)))

            # Calculate new market size as result
            self.Pi[:, t] = self.Pi[:, t-1] * (1 + self.base_growth + adjusted_shocks)

        if self.data_dict.get('Pi') is not None:
            self.Pi = np.array(self.data_dict.get('Pi'))

        # Relative size of countries across the world in each time step
        self.country_weights = self.Pi / self.Pi.sum(axis=0)

        # Create trajectory of external uncertainty realizations
        self.ext_uncertainty_probas = np.random.uniform(0, 1, [self.countries, self.years])

        # Create trajectory of free-riding losses
        self.free_riding_probas = np.random.uniform(0, 1, [self.countries, self.years])

    def create_observations(self):
        current_market_size = self.Pi[:, self.t]

        # Calculate country observations for each agent
        presence = self.p[:, :, self.t]
        commitment = self.p_comm[:, :, self.t]
        distance = 1 - self.players_corr

        # Presence of competitor in a country, as a sum of presence of all
        # other firms in each country
        all_p = np.concatenate((self.p, self.p_exited_JVs), axis=0)
        competitor_presence = np.sum(all_p[:, :, self.t], axis=0)[np.newaxis, :] - self.p[:, :, self.t]

        # Normalize competitor presence (num_firms +1 for generic local player, -1 for oneself)
        competitor_presence = competitor_presence / max(self.num_firms, 1)

        # Calculate number of currently and originally available local partners
        curr_avail_partn_count = np.array([len(arr) for arr in self.avail_partner])
        ori_avail_partn_count = np.array([len(arr) for arr in self.partner_lists])

        # Presence durations
        duration = np.sum(self.p[:, :, :], axis=-1)

        # Countries without option are flagged with -1 -> create boolean array and subtract current time from end time where option exists
        active_option_flag = self.JV_Opt_expiry >= 0
        option_expiry_t = self.JV_Opt_expiry - (active_option_flag * self.t)

        # Create step observations
        country_obs_dict = {
            'presence': presence,
            'presence_duration': duration,
            'competitor_presence': competitor_presence,
            'commitment': commitment,
            'current_market_size': current_market_size[np.newaxis, :].repeat(self.num_firms, axis=0),
            'distance': distance,
            'govern_qual': self.govern_qual[np.newaxis, :].repeat(self.num_firms, axis=0),
            'LoF': self.players_LoF,
            'app_local_experience': self.app_local_exp,
            'curr_avail_partn_count': curr_avail_partn_count[np.newaxis, :].repeat(self.num_firms, axis=0),
            'ori_avail_partn_count': ori_avail_partn_count[np.newaxis, :].repeat(self.num_firms, axis=0),
            'previous_profit': self.country_round_profits,
            'option_premium': self.option_premia[np.newaxis, :].repeat(self.num_firms, axis=0),
            'option_premium_annual': self.option_premia[np.newaxis, :].repeat(self.num_firms, axis=0) / np.sqrt(self.option_duration),
            'option_expiry_t': option_expiry_t
        }

        # Create np array
        country_obs_lookup = {key: index for index, (key, value) in enumerate(country_obs_dict.items())}
        country_obs = np.stack(list(country_obs_dict.values()), axis=1)

        # Subset for comp perspective, where previous profits should not show up
        exclude = {'previous_profit', 'option_expiry_t'}
        country_obs_dict_comp = {k: v for k, v in country_obs_dict.items() if k not in exclude}
        country_obs_lookup_comp = {key: index for index, (key, value) in enumerate(country_obs_dict_comp.items())}
        country_obs_comp = np.stack(list(country_obs_dict_comp.values()), axis=1)

        # Create playhist of each player
        play_hist_index = self.t * self.num_sub_rounds + (self.sub_round - 1)
        for agent, agent_i in self.agent_index.items():
            if self.t + 1 < self.years:
                self.play_history[agent]["observation"][play_hist_index +1] = country_obs_comp[agent_i,:,:]
            if self.t > 0:
                self.play_history[agent]["country_choice"][play_hist_index] = self.sel_country[agent] if self.sel_country[agent] is not None else -10000
                self.play_history[agent]["mode_choice"][play_hist_index] = self.entry_mode_index[self.sel_mode[agent]] if self.sel_mode[agent] is not None else -10000

        # Calculate mean LoF effect size over remainder of game for countries entered now
        mean_LoF_size = (1 - self.LoF_decay ** (self.years - self.t)) / (1 - self.LoF_decay) / (self.years - self.t)

        # Clearl old observations
        self.observations = {a: {} for a in self.agents}

        for agent, agent_i in self.agent_index.items():
            # Load country observations of current agent
            self.observations[agent]['observation'] = {'data': country_obs[agent_i,:,:], 'lookup': country_obs_lookup}

            # Load play history of opponents
            self.observations[agent]['play_hist'] = {
                'data': {competitor: self.play_history[competitor] for competitor in self.agents if competitor != agent}
                if self.num_firms > 1 \
                else {'NoComp': [{"observation": np.ones_like(self.play_history[agent]["observation"]) * -10000,
                                  "country_choice": None, "mode_choice": None}]},
                'lookup': country_obs_lookup_comp}

            # Load country observations for competing agents
            self.observations[agent]['competitors'] =  {
                'data': {comp: country_obs_comp[comp_i,:,:] for comp, comp_i in self.agent_index.items() if comp != agent}
                if self.num_firms > 1 else {'NoComp': np.ones_like(country_obs_comp[agent_i,:,:]) * -10000},
                'lookup': country_obs_lookup_comp}

            # Create action mask
            self.observations[agent]['action_mask'] = self.action_mask_budget[agent_i,:]

            # Create environment context observations
            self.observations[agent]['context'] = {
                # Foundational game size - 2
                'num_countries': self.countries, # How many countries are there in the game
                'num_agents': self.num_firms, # How many competitors are in the game

                # Time related variables - 6
                'num_years': self.years, # How long is the game
                'num_sub_rounds': self.num_sub_rounds, # How many subrounds are played each year
                'curr_year': self.t, # How many periods played
                'curr_sub_round': self.sub_round, # Current sub_round
                'peak_y_in_ib': self.peak_y_in_ib,  # How many years in IB will give maximum experience benefit
                'fma': self.fma,  # How long does the first mover advantage last

                # Cost consideration variables - 5
                'WOS_cost': self.min_cap['WOS'], #- self.Pi[:, self.t].mean()) / self.Pi[:, self.t].std(), # How much is expansion cost relative to mean market sizes
                'JV_cost': self.min_cap['JV'], #- self.Pi[:, self.t].mean()) / self.Pi[:, self.t].std(),# How much is expansion cost relative to mean market sizes
                'option_premium_base': self.option_premium_base,
                'cumu_profit': self.cumu_profit[agent_i],
                'wealth_share': self.wealth_share[agent_i, self.t],

                # Market dynamics - 2
                'sigma': (self.sigma - 3) / (7-3), # How strong are random shocks, scaled to parametric min-max range
                'saving_rate': self.saving_rate, # What is savings rate on unused income
                'option_duration': self.option_duration, # Number of years that an option lasts

                # Experience related scores - 4
                'exp': self.int_exp[agent_i],  # How much experience does agent currently have
                'exp_int_uncert_power': self.exp_int_uncert_power,  # How strong is the mitigating effect of experience on internal uncertainty
                'exp_comp_power': self.exp_comp_power,  # How much use is experience to offset competitive effects
                'local_global_exch_fact': self.local_global_exch_fact,  # How much use is global experience to local competition and LoF

                # LoF / Local Learning - 3
                'LoF_strength': self.LoF_strength,  # How strong are LoF
                'LoF_decay': self.LoF_decay,  # How fast to LoF decay
                'mean_LoF_size': mean_LoF_size, # How much LoF will on average be experienced for the remainder of the game

                # Competition & Branding - 4
                'comp_int': self.comp_int, # How strong is competitive intensity
                'brand_value': self.brand_value[agent_i], # How strong is brand at the moment
                'brand_power': self.brand_power, # How relevant is brand value to competition
                'brand_degradation': self.brand_degradation, # How strongly do free-riding partners degrade brand

                # JV advantageousness - 4
                'int_uncert_power': self.int_uncert_power,  # Strength of internal uncertainty
                'partner_scaling_factor': (self.partner_scaling_factor-3) / (6 - 3), # How many partners are available in each country; higher value means easier to get good partners
                'loc_partn_int_uncert_power': self.loc_partn_int_uncert_power, # How strong is the mitigating effect of a good partner on internal uncertainty
                'JV_local_mitigation': self.JV_local_mitigation, # How much mitigation does a JV bring to external uncertainty and LoF
            }

    def calculate_payoffs(self):
        # Calculate profits
        # Select presences
        presences = self.p[:,:, self.t]
        comms = self.p_comm[:,:, self.t]

        # Calculate types of presences for each agent in each country
        JV_presences = (presences - comms) / 0.5
        WOS_presences = comms // 1

        # Calculate baseline profits
        pi_i_t = self.Pi[np.newaxis, :, self.t] * comms

        ### Calculate competition losses
        # Calculate mitigations of competitive intensity from brand value and experience
        brand_offset = (1-(self.brand_power * self.brand_value))
        exp_offset = (1- (self.exp_comp_power * self.app_local_exp))
        comp_int_mitigation = brand_offset[:, np.newaxis] * exp_offset

        # Get all the markets entered by the current agent as the first entrant
        p_w_locals = np.concatenate([self.p, self.p_exited_JVs], axis = 0)
        time_in_market_w_locals = (np.cumprod(np.flip(p_w_locals[:,:,:self.t], axis = -1), -1).sum(axis=-1)
                                   * p_w_locals[:,:,self.t])


        time_in_market = (np.cumprod(np.flip(self.p[:,:,:self.t], axis = -1), -1).sum(axis=-1)
                          * self.p[:,:,self.t])

        max_val = np.max(time_in_market_w_locals, axis=0)
        second_max_val = np.partition(time_in_market_w_locals, -2, axis=0)[-2, :]

        # Check if time in market matches max, but doesn't match second max (which implies simultaneous entry)
        first_to_market = ((time_in_market == max_val[np.newaxis,:]) & (time_in_market != second_max_val[np.newaxis,:]))

        # Baseline losses from competition
        comp_loss_base = pi_i_t * self.comp_int * comp_int_mitigation

        # Calculate time in market vs FMA; if player is already longer than FMA in market, FMA does not help
        remaining_fma = np.clip(time_in_market / self.fma, 0, 1.0)

        # Deduct competition losses
        if self.granular_comp_loss:
            # Sum across players and subtract each player; gives for each player total FMA against each other player
            full_fma = np.sum(remaining_fma, axis=0)[np.newaxis,:] - remaining_fma

            # Num competitors in market
            num_competitors_in_market = np.sum(p_w_locals[:,:, self.t], axis=0)[np.newaxis, :] - presences

            # Where first to market, subtract losses based on respective FMA
            comp_loss_first = first_to_market * comp_loss_base * full_fma

            # Where not first to market subtract full for each player
            comp_loss_last = (1-first_to_market) * comp_loss_base * num_competitors_in_market

        else:
            # Calculate competition loss as NOT first to market
            # Take the FMA, with the most impact always excluding the player who was first
            max_fma = np.max(remaining_fma * (~first_to_market), axis = 0)

            # Subtract based on the most highly competing player
            comp_loss_first = first_to_market * comp_loss_base * max_fma

            # Subtract full in any way
            comp_loss_last = (1 - first_to_market) * comp_loss_base



        # Calculate intermediate profit after deduction from competition and LoF
        int_profits = pi_i_t \
                      - comp_loss_first \
                      - comp_loss_last

        # Calculate LoF loss
        lof_loss = int_profits * self.players_LoF \
                    * (1-self.app_local_exp) \
                    * (1 - JV_presences * self.JV_local_mitigation)

        int_profits -= lof_loss

        # Calculate degree of internal uncertainty (1 = high uncertainty, 0 = low uncertainty)
        base_uncertainty = (1 - self.players_corr) ** self.int_uncert_power

        # Calculate mitigation effects of internal uncertainty
        # - for JV entries the integrity score of the chosen local partner is used
        # - for WOS entries, current experience is used
        mitig_effects = JV_presences * self.chosen_partners_integrity * self.loc_partn_int_uncert_power \
                      + WOS_presences * np.minimum(self.int_exp * self.exp_int_uncert_power,1)[:, np.newaxis]

        # Loss from internal uncertainty is profit * times base uncertainty, reduced by size of experience
        internal_uncertainty_loss = int_profits * base_uncertainty * (1-mitig_effects)
        int_profits -= internal_uncertainty_loss

        # Calculate losses from external uncertainty
        external_uncertainty = 1 - self.govern_qual

        # Realization of adverse host country actions
        proba = self.ext_uncertainty_probas[:, self.t]

        # Calculation of external uncertainty loss
        external_uncertainty_loss = int_profits * \
                                    (external_uncertainty >= proba)[np.newaxis,:] *\
                                    external_uncertainty * \
                                    (1 - JV_presences * self.JV_local_mitigation)

        int_profits -= external_uncertainty_loss

        if new_version and fixed_horizon==False:
            # Calculate cost for options
            options_cost = self.p_JV_Opt[:,:,self.t] * self.option_premia * self.min_cap['JV_Opt']

            # Cap options at the profit amount, to avoid negative profits
            options_cost = np.minimum(int_profits, options_cost)

            # Deduct cost
            int_profits -= options_cost

        return int_profits

    def update_player_stats(self):
        # Select presences
        presences = self.p[:, :, self.t]
        comms = self.p_comm[:,:, self.t]
        time_in_market = np.sum(self.p[:,:,:self.t+1], axis=-1)
        JV_presences = (presences - comms) / 0.5


        # Calculate new international experience
        # Calculate % of foreign assets, by looking at commitments (i.e., JV accounts less than WOS)
        foreign_assets = np.sum(comms, axis=1) - 1
        foreign_assets_perc = foreign_assets / (foreign_assets + 1)

        # Calculate years in IB - which is each year, in which there is presence in more than 1 country (home country)
        years_in_int_bus = np.sum(np.sum(self.p[:, :, :self.t+1], axis=1) > 1, axis=-1)

        # Calculate experience as weighted average from years in IB (capped by max) and foreign assets
        # Experience only starts after enough countries have been entered for meaningful learning
        self.int_exp = (
                (1 - self.foreign_asset_weight) * np.clip(years_in_int_bus / self.peak_y_in_ib, 0, 1)
                + self.foreign_asset_weight * np.clip(foreign_assets_perc, 0, 1)
        )

        # Calculate host country experience as inverse of decayed LoF impact
        self.local_exp = 1 - self.LoF_decay ** time_in_market

        # Calculate applicable local experience: Local experience, + the any additionally available global experience at the interchangability factor
        self.app_local_exp = (self.local_exp +
                              np.maximum(self.int_exp[:, np.newaxis] - self.local_exp, 0) * self.local_global_exch_fact)

        # Calculate losses in brand value for JV locations
        brand_losses = JV_presences * (
                    (self.free_riding_probas[:, self.t][np.newaxis, :] >= self.chosen_partners_integrity) *
                    ((1 - self.chosen_partners_integrity) * self.country_weights[:, self.t][np.newaxis,
                                                            :] * self.brand_degradation))

        # Deduct brand value - note that brand value cannot go below zero
        self.brand_value = np.maximum(self.brand_value - np.sum(brand_losses, axis=1), 0)

        # Calculate wealth share of agent in world

        # If there are any negative profits in the episode, adjust all profits by adding the absolute value of the smallest negative profit to all profits
        base_profits = self.cumu_profit
        if np.min(self.cumu_profit) < 0:
            base_profits += np.abs(np.min(self.cumu_profit))

        total_profits = base_profits + self.total_round_gains / self.saving_rate
        game_total = np.sum(total_profits)


        # Assign rewards to all firms based as a ratio of their profits
        for agent, agent_i in self.agent_index.items():
            self.wealth[agent_i, self.t] = total_profits[agent_i]
            self.wealth_share[agent_i, self.t] = total_profits[agent_i] / game_total * self.num_firms

    def save_env(self):
        # Create dict with Env parameters
        env_dict = dict()

        # env_dict[''] = self.
        env_dict['env_id'] = self.id
        env_dict['world_version'] = self.version
        env_dict['reward_type'] = self.reward_type
        env_dict['granular_comp_loss'] = self.granular_comp_loss
        env_dict['entry_modes'] = self.entry_modes
        env_dict['entry_mode_comm'] = self.entry_mode_comm
        env_dict['entry_mode_index'] = self.entry_mode_index

        env_dict['possible_agents'] = self.possible_agents
        env_dict['agent_index'] = self.agent_index
        env_dict['agent_wise_mode_deact'] = self.agent_wise_mode_deact
        env_dict['global_mode_deact'] = self.global_mode_deact
        env_dict['num_countries'] = self.countries
        env_dict['num_years'] = self.years
        env_dict['num_sub_rounds'] = self.num_sub_rounds
        env_dict['num_firms'] = self.num_firms
        env_dict['seed'] = self.seed
        env_dict['comp_int'] = self.comp_int
        env_dict['fma'] = self.fma
        env_dict['base_min_cap'] = self.base_min_cap
        env_dict['min_cap'] = self.min_cap
        env_dict['saving_rate'] = self.saving_rate
        env_dict['option_premium_base'] = self.option_premium_base
        env_dict['option_premia'] = self.option_premia.tolist()
        env_dict['alpha'] = self.alpha
        env_dict['countries_size_spread'] = self.countries_size_spread
        env_dict['countries_size'] = self.countries_size.tolist()
        env_dict['sigma'] = self.sigma
        env_dict['base_growth'] = self.base_growth
        env_dict['Pi'] = self.Pi.tolist()
        env_dict['correlation'] = self.correlation.tolist()
        env_dict['LoF_strength'] = self.LoF_strength
        env_dict['LoF'] = self.LoF.tolist()
        env_dict['LoF_decay'] = self.LoF_decay
        env_dict['partner_scaling_factor'] = self.partner_scaling_factor
        env_dict['govern_qual'] = self.govern_qual.tolist()
        env_dict['ext_uncertainty_probas'] = self.ext_uncertainty_probas.tolist()
        env_dict['JV_local_mitigation'] = self.JV_local_mitigation
        env_dict['peak_y_in_ib'] = self.peak_y_in_ib
        env_dict['foreign_asset_weight'] = self.foreign_asset_weight
        env_dict['local_global_exch_fact'] = self.local_global_exch_fact
        env_dict['exp_comp_power'] = self.exp_comp_power
        env_dict['brand_power'] = self.brand_power
        env_dict['brand_degradation'] = self.brand_degradation
        env_dict['exp_int_uncert_power'] = self.exp_int_uncert_power
        env_dict['loc_partn_int_uncert_power'] = self.loc_partn_int_uncert_power
        env_dict['int_uncert_power'] = self.int_uncert_power
        env_dict['initial_capital'] = self.initial_capital

        if new_version and fixed_horizon:
            env_dict['option_duration'] = self.option_duration

        # Convert each country's partner list and chosen partners from np array to list
        env_dict['partner_lists'] = [country_partner_list.tolist() for country_partner_list in self.partner_lists]

        # Convert np arrays to list for each agent and then store to main file
        p = dict()
        p_comm = dict()

        if new_version and fixed_horizon == False:
            p_JV_Opt = dict()

        if new_version and fixed_horizon:
            yearly_option_expiry_t = dict()

        yearly_profits = dict()
        yearly_cumu_profits = dict()
        yearly_country_profits = dict()
        yearly_rewards = dict()
        yearly_int_exp = dict()
        yearly_local_exp = dict()
        yearly_app_local_exp = dict()
        yearly_brand_value = dict()
        yearly_action = dict()
        yearly_action_mask = dict()
        yearly_action_mask_budget = dict()
        home_countries = dict()
        chosen_partners_integrity = dict()
        wealth = dict()
        wealth_share = dict()

        for agent, agent_i in self.agent_index.items():
            home_countries[agent] = int(self.firms[agent])

            chosen_partners_integrity[agent] = self.yearly_chosen_partners_integrity[agent].tolist()

            p[agent] = self.p[agent_i,:,:].tolist()
            p_comm[agent] = self.p_comm[agent_i,:,:].tolist()

            if new_version and fixed_horizon==False:
                p_JV_Opt[agent] = self.p_JV_Opt[agent_i, :, :].tolist()

            yearly_profits[agent] = self.yearly_profits[agent].tolist()
            yearly_cumu_profits[agent] = self.yearly_cumu_profits[agent].tolist()
            yearly_country_profits[agent] = self.yearly_country_profits[agent].tolist()
            yearly_rewards[agent] = self.yearly_rewards[agent].tolist()
            yearly_int_exp[agent] = self.yearly_int_exp[agent].tolist()
            yearly_local_exp[agent] = self.yearly_local_exp[agent].tolist()
            yearly_app_local_exp[agent] = self.yearly_app_local_exp[agent].tolist()
            yearly_brand_value[agent] = self.yearly_brand_value[agent].tolist()
            yearly_action[agent] = self.yearly_action[agent].tolist()
            yearly_action_mask[agent] = self.yearly_action_mask[agent].tolist()
            yearly_action_mask_budget[agent] = self.yearly_action_mask_budget[agent].tolist()

            if new_version and fixed_horizon:
                yearly_option_expiry_t[agent] = self.yearly_option_expiry_t[agent].tolist()

            wealth[agent] = self.wealth[agent_i,:].tolist()
            wealth_share[agent] = self.wealth_share[agent_i,:].tolist()


        env_dict['p'] = p
        env_dict['p_comm'] = p_comm

        if new_version and fixed_horizon==False:
            env_dict['p_JV_Opt'] = p_JV_Opt

        if new_version and fixed_horizon:
            env_dict['yearly_option_expiry_t'] = yearly_option_expiry_t

        env_dict['yearly_profits'] = yearly_profits
        env_dict['yearly_cumu_profits'] = yearly_cumu_profits
        env_dict['yearly_country_profits'] = yearly_country_profits
        env_dict['yearly_rewards'] = yearly_rewards
        env_dict['yearly_int_exp'] = yearly_int_exp
        env_dict['yearly_local_exp'] = yearly_local_exp
        env_dict['yearly_app_local_exp'] = yearly_app_local_exp
        env_dict['yearly_int_exp'] = yearly_int_exp
        env_dict['yearly_brand_value'] = yearly_brand_value
        env_dict['yearly_action'] = yearly_action
        env_dict['yearly_action_mask'] = yearly_action_mask
        env_dict['yearly_action_mask_budget'] = yearly_action_mask_budget
        env_dict['home_countries'] = home_countries

        env_dict['chosen_partners_integrity'] = chosen_partners_integrity

        env_dict['wealth'] = wealth
        env_dict['wealth_share'] = wealth_share

        # Create folder if not existing
        if not os.path.exists(Path(self.path)):
            os.makedirs(Path(self.path))

        # Dump Env parameters in JSON file
        with open(Path(self.path) / f'{self.id}.dat', 'w') as jf:
            json.dump(env_dict, jf, indent=4)

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def get_data_dict(self):
        # Create data dict for all variables independent of year, country, player parametrization

        data_dict = dict()

        data_dict['granular_comp_loss'] = self.granular_comp_loss
        data_dict['mode_commitments'] = self.entry_mode_comm
        data_dict['min_cap'] = self.base_min_cap
        data_dict['initial_capital'] = self.initial_capital
        data_dict['comp_int'] = self.comp_int
        data_dict['fma'] = self.fma
        data_dict['govern_qual'] = self.govern_qual
        data_dict['LoF_strength'] = self.LoF_strength
        data_dict['LoF_decay'] = self.LoF_decay
        data_dict['alpha'] = self.alpha
        data_dict['countries_size_spread'] = self.countries_size_spread
        data_dict['sigma'] = self.sigma
        data_dict['partner_scaling_factor'] = self.partner_scaling_factor
        data_dict['JV_local_mitigation'] = self.JV_local_mitigation
        data_dict['local_global_exch_fact'] = self.local_global_exch_fact
        data_dict['exp_comp_power'] = self.exp_comp_power
        data_dict['peak_y_in_ib'] = self.peak_y_in_ib
        data_dict['foreign_asset_weight'] = self.foreign_asset_weight
        data_dict['int_uncert_power'] = self.int_uncert_power
        data_dict['loc_partn_int_uncert_power'] = self.loc_partn_int_uncert_power
        data_dict['exp_int_uncert_power'] = self.exp_int_uncert_power
        data_dict['brand_power'] = self.brand_power
        data_dict['brand_degradation'] = self.brand_degradation
        data_dict['saving_rate'] = self.saving_rate
        data_dict['countries_size'] = self.countries_size.tolist()
        data_dict['global_mode_deact'] = self.global_mode_deact
        data_dict['agent_wise_mode_deact'] = self.agent_wise_mode_deact
        data_dict['option_premium_base'] = self.option_premium_base

        if new_version and fixed_horizon:
            data_dict['option_duration'] = self.option_duration

        return data_dict