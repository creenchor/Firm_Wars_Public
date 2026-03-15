import numpy as np
import torch
import sys

import threading

import pandas as pd
import os
import json
from pathlib import Path

from Configs.schemas import BASE_COLS, ROT_COLS

class DualLogger:
    def __init__(self, file_path, timeout:int = 30):
        self.terminal = sys.stdout
        self.log_file = open(file_path, 'w', encoding="utf-8")
        self.buffer_size = 0
        self.timeout = timeout  # Timeout in seconds (default is 120 seconds = 2 minutes)


        self.flush_timer = None  # Timer for managing timeout-based flush
        self.lock = threading.Lock()  # To safely handle writes in multithreaded environments

    def _reset_flush_timer(self):
        """Reset the flush timer whenever a new write happens."""
        if self.flush_timer is not None:
            self.flush_timer.cancel()  # Cancel the previous timer if it's still active
        self.flush_timer = threading.Timer(self.timeout, self.flush)
        self.flush_timer.start()  # Start the new timer

    def write(self, message):
        self._reset_flush_timer()
        self.terminal.write(message)
        self.log_file.write(message)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close_logger(self):
        self.log_file.close()
        if self.flush_timer is not None:
            self.flush_timer.cancel()
        sys.stdout = sys.__stdout__

class FileLogger:
    def __init__(self, file_path):
        self.log_file = open(file_path, 'w')
        self.buffer_size = 0
        self.timeout = 30  # Timeout in seconds (default is 120 seconds = 2 minutes)


        self.flush_timer = None  # Timer for managing timeout-based flush
        self.lock = threading.Lock()  # To safely handle writes in multithreaded environments

    def _reset_flush_timer(self):
        """Reset the flush timer whenever a new write happens."""
        if self.flush_timer is not None:
            self.flush_timer.cancel()  # Cancel the previous timer if it's still active
        self.flush_timer = threading.Timer(self.timeout, self.flush)
        self.flush_timer.start()  # Start the new timer

    def write(self, message):
        self._reset_flush_timer()
        self.log_file.write(message)

    def flush(self):
        self.log_file.flush()

    def close_logger(self):
        self.log_file.close()
        if self.flush_timer is not None:
            self.flush_timer.cancel()
        sys.stdout = sys.__stdout__


def batchify_obs(obs, device, rl_agent=None):
    """Converts PZ style observations to batch of torch arrays."""

    # convert to list of np arrays
    if rl_agent is None:
        observations = np.stack([obs[a]['observation'] for a in obs], axis=0)
        action_mask = np.stack([obs[a]['action_mask'] for a in obs], axis=0)
    else:
        observations = np.stack((obs[rl_agent]['observation'],))
        action_mask = np.stack((obs[rl_agent]['action_mask'],))

    # convert to torch
    observations = torch.tensor(observations).float().to(device)
    action_mask = torch.tensor(action_mask).float().to(device)

    return observations, action_mask

def load_game_files(path: Path, file_list: list):
    all_data = dict()

    for file_name in file_list:
        with open(path/file_name, 'r') as file:
            data = json.load(file)
            key = data['env_id']

            all_data[key] = data

    return all_data

def summarize_performance(game_dicts: dict, benchmark_dicts: dict, additional_dicts: dict = None, benchmark_agent: str = 'firm_0', output_path: Path = None):
    ## Aggregate frequencies of entry mode choices across env parameters
    result_list = []

    if additional_dicts is None:
        additional_dicts = {}

    # Iterate through game files
    for key, game_path in game_dicts.items():
        # Load file from path
        with open(game_path, 'r') as file:
            game = json.load(file)

        benchmark_path = benchmark_dicts[key]
        with open(benchmark_path, 'r') as file:
            benchmark_game = json.load(file)

        for agent in game['possible_agents']:
            if agent == benchmark_agent:
                game_dict = dict()

                game_dict['env_id'] = game['env_id']
                game_dict['world_version'] = game['world_version']
                game_dict['agent_id'] = agent

                # Save main game params
                game_dict['num_countries'] = game['num_countries']
                game_dict['num_years'] = game['num_years']
                game_dict['num_sub_rounds'] = game['num_sub_rounds']
                game_dict['num_firms'] = game['num_firms']

                # Save relevant environment parameters
                game_dict['LoF_strength'] = game['LoF_strength']
                game_dict['LoF_decay'] = game['LoF_decay']
                game_dict['JV_local_mitigation'] = game['JV_local_mitigation']
                game_dict['comp_int'] = game['comp_int']
                game_dict['fma'] = game['fma']
                game_dict['base_min_cap'] = game['base_min_cap']
                game_dict['saving_rate'] = game['saving_rate']
                game_dict['peak_y_in_ib'] = game['peak_y_in_ib']
                game_dict['foreign_asset_weight'] = game['foreign_asset_weight']
                game_dict['local_global_exch_fact'] = game['local_global_exch_fact']
                game_dict['exp_comp_power'] = game['exp_comp_power']
                game_dict['brand_power'] = game['brand_power']
                game_dict['brand_degradation'] = game['brand_degradation']
                game_dict['exp_int_uncert_power'] = game['exp_int_uncert_power']
                game_dict['loc_partn_int_uncert_power'] = game['loc_partn_int_uncert_power']
                game_dict['int_uncert_power'] = game['int_uncert_power']
                game_dict['initial_capital'] = game['initial_capital']
                game_dict['partner_scaling_factor'] = game['partner_scaling_factor']


                if game['world_version'] == 'ROT':
                    game_dict['option_premium_base'] = game['option_premium_base']
                    game_dict['option_duration'] = game['option_duration']

                game_dict['wealth'] = game['wealth'][agent][-1]
                game_dict['benchmark_wealth'] = benchmark_game['wealth'][agent][-1]
                game_dict['performance'] = game_dict['wealth'] / game_dict['benchmark_wealth']

                game_dict['wealth_share'] = game['wealth_share'][agent][-1]
                game_dict['benchmark_wealth_share'] = benchmark_game['wealth_share'][agent][-1]
                game_dict['performance_ws'] = game_dict['wealth_share'] / game_dict['benchmark_wealth_share']

                # Iterate through any additional lists of games and extract wealth and performance metrics
                for comp_name, comp_dict in additional_dicts.items():
                    comp_path = comp_dict[key]
                    with open(comp_path, 'r') as file:
                        comp_game = json.load(file)

                    game_dict[f'{comp_name}_wealth'] = comp_game['wealth'][agent][-1]
                    game_dict[f'{comp_name}_performance'] = game_dict['wealth'] / game_dict[f'{comp_name}_wealth']

                    game_dict[f'{comp_name}_wealth_share'] = comp_game['wealth_share'][agent][-1]
                    game_dict[f'{comp_name}_performance_ws'] = game_dict['wealth_share'] / game_dict[f'{comp_name}_wealth_share']


                result_list.append(game_dict)

    # Convert list of dictionaries to DataFrame
    results = pd.DataFrame(result_list)

    # If path was specified, store DataFrame under that path
    if output_path is not None:
        # Create output path if not existing yet
        if not os.path.exists(output_path.resolve().parent):
            os.makedirs(output_path.resolve().parent)

        results.to_csv(output_path, index=False)

    return results

def summarize_games(game_files: dict, relevant_agents: list = None, output_path: Path = None, batch_size:int=10000):
    ## Aggregate frequencies of entry mode choices across env parameters
    batch = []
    file_initialized = False

    ALL_COLS = BASE_COLS + ROT_COLS
    base_template_TCT = {col: np.nan for col in BASE_COLS}
    base_template_ROT = {col: np.nan for col in ALL_COLS}

    ROT_used = False

    # Iterate through game files
    for key, game_path in game_files.items():
        # Load file from path
        with open(game_path, 'r') as file:
            game = json.load(file)

        mode_lookup_dict = {index: mode for index, mode in enumerate(game['entry_modes'])}
        mode_lookup_dict[len(mode_lookup_dict)] = 'No Action'

        # Iterate through agents
        for agent in game['yearly_action'].keys():
            # Check whether to add agent
            add_agent = False
            if relevant_agents is None:
                # If no agent list was passed, all agents are added
                add_agent = True
            elif agent in relevant_agents:
                # If agent list was passed, agent gets added if included in list
                add_agent = True

            # Check if agent should be included
            if add_agent:
                commitments = np.array(game['p_comm'][agent])
                action_array = np.array(game['yearly_action'][agent])

                profit_array = np.array(game['yearly_country_profits'][agent])

                act_country = action_array % game['num_countries']
                act_mode = action_array // game['num_countries']

                is_nothing = commitments == 0
                is_JV = commitments == 0.5
                is_WOS = commitments == 1

                # Iterate through each decision point (years + subrounds)
                for t in range(1, game['num_years']):
                    for sub_r in range(game['num_sub_rounds']):
                        if game['world_version'] == 'TCT':
                            game_dict = base_template_TCT.copy()
                        else:
                            game_dict = base_template_ROT.copy()
                            ROT_used = True

                        game_dict['env_id'] = game['env_id']
                        game_dict['world_version'] = game['world_version']
                        game_dict['agent_id'] = agent

                        # Save main game params
                        game_dict['num_countries'] = game['num_countries']
                        game_dict['num_years'] = game['num_years']
                        game_dict['num_sub_rounds'] = game['num_sub_rounds']
                        game_dict['num_firms'] = game['num_firms']

                        game_dict['num_modes'] = len(game['entry_modes'])

                        # Save relevant environment parameters
                        game_dict['LoF_strength'] = game['LoF_strength']
                        game_dict['LoF_decay'] = game['LoF_decay']
                        game_dict['JV_local_mitigation'] = game['JV_local_mitigation']
                        game_dict['comp_int'] = game['comp_int']
                        game_dict['fma'] = game['fma']
                        game_dict['base_min_cap'] = game['base_min_cap']
                        game_dict['saving_rate'] = game['saving_rate']
                        game_dict['peak_y_in_ib'] = game['peak_y_in_ib']
                        game_dict['foreign_asset_weight'] = game['foreign_asset_weight']
                        game_dict['local_global_exch_fact'] = game['local_global_exch_fact']
                        game_dict['exp_comp_power'] = game['exp_comp_power']
                        game_dict['brand_power'] = game['brand_power']
                        game_dict['brand_degradation'] = game['brand_degradation']
                        game_dict['exp_int_uncert_power'] = game['exp_int_uncert_power']
                        game_dict['loc_partn_int_uncert_power'] = game['loc_partn_int_uncert_power']
                        game_dict['int_uncert_power'] = game['int_uncert_power']
                        game_dict['initial_capital'] = game['initial_capital']
                        game_dict['partner_scaling_factor'] = game['partner_scaling_factor']

                        if game['world_version'] == 'ROT':
                            game_dict['option_premium_base'] = game['option_premium_base']
                            game_dict['option_duration'] = game['option_duration']

                        # Save game state parameters
                        game_dict['exp_level'] = game['yearly_int_exp'][agent][t - 1]
                        game_dict['brand_value'] = game['yearly_brand_value'][agent][t - 1]
                        game_dict['cumu_profits'] = game['yearly_cumu_profits'][agent][t - 1]
                        game_dict['wealth'] = game['wealth'][agent][t - 1]
                        game_dict['wealth_share'] = game['wealth_share'][agent][t - 1]
                        game_dict['year'] = t
                        game_dict['sub_round'] = sub_r

                        # Calculate entry modes
                        country = act_country[t, sub_r].astype(int)

                        WOS_as_upgrade = is_WOS[country, t] * is_JV[country, t - 1]

                        mode_id = act_mode[t, sub_r]
                        raw_mode = mode_lookup_dict[mode_id]

                        if mode_id == 0 and game['world_version'] == 'ROT':
                            adj_mode = 'Growth' if WOS_as_upgrade else 'WOS'
                        else:
                            adj_mode = raw_mode

                        game_dict['raw_action'] = action_array[t, sub_r]
                        game_dict['mode_id'] = mode_id
                        game_dict['mode'] = adj_mode

                        # If mode was not nothing
                        if raw_mode != 'No Action':
                            game_dict['country'] = country

                            # Save relevant country parameters
                            game_dict['govern_infra'] = game['govern_qual'][game_dict['country']]
                            game_dict['distance'] = 1 - game['correlation'][game['home_countries'][agent]][game_dict['country']]
                            game_dict['market_potential'] = game['Pi'][game_dict['country']][t - 1]

                            if game['world_version'] == 'ROT':
                                game_dict['option_premium'] = game['option_premia'][game_dict['country']]

                            # Get partner integrity in round if mode was JV
                            if adj_mode in ['JV', 'JV_Opt']:
                                if game['world_version'] == 'ROT':
                                    game_dict['chosen_partners_integrity'] = game['chosen_partners_integrity'][agent][t][country]
                                else:
                                    game_dict['chosen_partners_integrity'] = game['chosen_partners_integrity'][agent][country]
                            # Get previous partner integrity if mode was option exercise
                            elif adj_mode in ['Exit', 'Growth']:
                                game_dict['chosen_partners_integrity'] = game['chosen_partners_integrity'][agent][t-1][country]
                            else:
                                game_dict['chosen_partners_integrity'] = None

                            # Check market entry sequence if new FDI
                            if adj_mode in ['JV', 'JV_Opt', 'WOS']:
                                existing_player = False
                                other_entrant = False

                                # Go through other players
                                for competitor in game['p'].keys():
                                    if agent != competitor:
                                        # If they were present in country in previous round, set flag
                                        if game['p'][competitor][country][t-1] == 1:
                                            existing_player = True
                                        # If they entered only in the same round, set flag
                                        elif game['p'][competitor][country][t] == 1:
                                            other_entrant = True

                                # Summarize flags
                                if existing_player == True:
                                    game_dict['comp_mode'] = 'follower'
                                elif other_entrant == True:
                                    game_dict['comp_mode'] = 'sim_entry'
                                else:
                                    game_dict['comp_mode'] = 'first_entrant'
                            else:
                                game_dict['comp_mode'] = None

                            # If option was exercised, calculate time in market
                            if game['world_version'] == 'ROT':
                                if adj_mode in ['Growth', 'Exit']:
                                    time_in_market = np.cumprod(np.flip(np.array(game['p'][agent])[country, :t-1], axis=-1), -1).sum(axis=-1) + 1
                                    game_dict['time_in_market'] = time_in_market

                                    game_dict['market_potential_entry'] = game['Pi'][game_dict['country']][t - time_in_market - 1]

                                    # Use expiry from round before action to understand at which t it would have expired.
                                    yearly_option_expiry = np.array(game['yearly_option_expiry_t'][agent])
                                    game_dict['time_to_expiry'] = yearly_option_expiry[t-1, game_dict['country']] - t + 1

                                    # Go through other players to identify potential
                                    comp_counter = 0
                                    for competitor in game['p'].keys():
                                        if agent != competitor:
                                            comp_counter += game['p'][competitor][country][t-1]

                                    game_dict['comp_presence'] = 1 if comp_counter > 0 else 0
                                else:
                                    game_dict['time_in_market'] = None
                                    game_dict['market_potential_entry'] = None
                                    game_dict['comp_presence'] = None
                                    game_dict['time_to_expiry'] = None

                            if raw_mode != 'Exit':
                                # Calculate and save profitability metrics
                                game_dict['first_profit'] = profit_array[t, country]

                                # WARNING: Profit aggregation assumes no changes in entry mode -> only applicable to TCT worlds
                                game_dict['mean_profits'] = profit_array[t:, country].mean()
                                game_dict['cost'] = game['min_cap'][raw_mode]

                                game_dict['first_profit_ratio'] = game_dict['first_profit'] / game_dict['cost']
                                game_dict['mean_profit_ratio'] = game_dict['mean_profits'] / game_dict['cost']


                                # Calculate profitability metrics over various time horizons
                                horizon_list = [5,10,15]

                                for horizon in horizon_list:
                                    if (t + horizon) < game['num_years']:
                                        game_dict[f'mean_profit_{horizon}y'] = profit_array[t : t + horizon, country].mean()
                                        game_dict[f'mean_profit_{horizon}y_ratio'] = game_dict[f'mean_profit_{horizon}y'] / game_dict['cost']

                                        flag = False
                                        if raw_mode == 'WOS':
                                            flag = True
                                            game_dict[f'blended_investment_{horizon}y'] = game_dict[f'mean_profit_{horizon}y']
                                        elif 'JV' in raw_mode:
                                            flag = True
                                            game_dict[f'blended_investment_{horizon}y'] = game_dict[f'mean_profit_{horizon}y'] + game_dict['cost'] * game_dict['saving_rate']
                                        #else:
                                        #    game_dict[f'blended_investment_{horizon}y'] = None

                                        if flag:
                                            game_dict[f'blended_investment_{horizon}y_ratio'] = game_dict[f'blended_investment_{horizon}y'] / game['min_cap']['WOS']
                                        #else:
                                        #    game_dict[f'blended_investment_{horizon}y_ratio'] = None

                                        # Check for if profits are larger than 0 -> in rare edge cases deductions leads to profits of 0
                                        if profit_array[t, country] > 0:
                                            game_dict[f'learning_improvement_{horizon}y'] = profit_array[t + horizon, country] / profit_array[t, country]
                                        #else:
                                        #    game_dict[f'learning_improvement_{horizon}y'] = None
                                    #else:
                                    #    game_dict[f'mean_profit_{horizon}y'] = None
                                    #    game_dict[f'mean_profit_{horizon}y_ratio'] = None
                                    #    game_dict[f'blended_investment_{horizon}y'] = None
                                    #    game_dict[f'blended_investment_{horizon}y_ratio'] = None
                                    #    game_dict[f'learning_improvement_{horizon}y'] = None

                        batch.append(game_dict)

                        # If batch exceeds batch size
                        if len(batch) >= batch_size:
                            # Convert to df
                            df = pd.DataFrame(batch)

                            # If any ROT game is contained, reindex based on full column set
                            if ROT_used:
                                df = df.reindex(columns=ALL_COLS)
                            else:
                                df = df.reindex(columns=BASE_COLS)

                            # If file was written before in this process, append data without header
                            if file_initialized:
                                df.to_csv(output_path, mode='a', header=False, index=False)
                            else:
                                # Otherwise create folder and write file (overwrite potential existing files)
                                if not os.path.exists(output_path.resolve().parent):
                                    os.makedirs(output_path.resolve().parent)
                                df.to_csv(output_path, index=False)
                                file_initialized = True

                            batch = []


    # Convert list of dictionaries to DataFrame
    if len(batch) > 0:
        # Convert to df
        df = pd.DataFrame(batch)

        # If any ROT game is contained, reindex based on full column set
        if ROT_used:
            df = df.reindex(columns=ALL_COLS)
        else:
            df = df.reindex(columns=BASE_COLS)

        # If file was written before in this process, append data without header
        if file_initialized:
            df.to_csv(output_path, mode='a', header=False, index=False)
        else:
            # Otherwise create folder and write file (overwrite potential existing files)
            if not os.path.exists(output_path.resolve().parent):
                os.makedirs(output_path.resolve().parent)
            df.to_csv(output_path, index=False)

        batch = []

    return None

