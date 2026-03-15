import os, sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.append(str(REPO_ROOT))

import torch
import argparse

import rl_utils.selfplay_utils as selfplay_utils

from rl_utils.ppo_cnn_agent import CNNAgent_Spatial_Strat_CompExp as CNNAgent
from utils.utils import DualLogger
from pathlib import Path

import pandas as pd
import numpy as np
import random

from captum.attr import GradientShap

def main(args):
    # Define output paths
    summary_path = REPO_ROOT / args.file_path
    game_file_path = summary_path / 'game_files'
    output_path = summary_path / 'shap_outputs'
    model_path = REPO_ROOT / args.model_dict_path

    # Create output path if not existing yet
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # Inititate file logger
    sys.stdout = DualLogger(f"{output_path}/log.txt")

    # Log time
    global_start_time = time.time()

    # Print passed parameters
    print('Running with following parameter settings:')
    for key, value in vars(args).items():
        print(f"{key}: {value}")
    print('')

    # Create seed variable
    current_seed = args.start_seed

    # Set device for model
    use_cuda = bool(args.use_cuda)
    device = torch.device("cuda" if torch.cuda.is_available() and use_cuda else "cpu")

    # Get correct classes/functions, depending on FirmWorld version
    firmworld_version = args.firmworld_version

    # Get correct class/ function versions
    #FirmWorldEnv = firm_world.get_simulation_class(firmworld_version)
    #featurizer = selfplay_utils.get_featurizer(firmworld_version)
    #Heuristic_Agent = heuristic_agents.get_heuristic_agent_class(firmworld_version)

    # Create main agent
    base_agent = CNNAgent.from_dict(torch.load(model_path, map_location=torch.device('cpu'))).to(device)
    base_agent.train()

    # Load in game file summaries
    key_cols = ['env_id', 'agent_id', 'year', 'sub_round']
    main_only_cols = ['num_countries','num_years','num_sub_rounds','num_firms','cumu_profits','num_modes', 'base_min_cap']
    value_cols = ['raw_action', 'country', 'mode_id','mode']

    game_file_summary = pd.read_csv(summary_path / 'game_file_summary.csv', usecols=key_cols+main_only_cols+value_cols)
    benchmark_summary = pd.read_csv(summary_path / 'benchmark_summary.csv', usecols=key_cols+value_cols)

    benchmark_summary['env_id'] = benchmark_summary['env_id'].str.removesuffix('_benchmark')

    game_file_summary = game_file_summary.merge(benchmark_summary, on=key_cols, how='left', suffixes=('', '_benchmark'))

    # Clear the benchmark summary as it will not be further needed
    del benchmark_summary

    game_file_summary['time_index'] = game_file_summary['year'] * game_file_summary['num_sub_rounds'] + game_file_summary['sub_round']

    #unique_modes = list(game_file_summary['mode'].unique())
    #manual_modes = ['No Action']

    # Sample random rows for background data
    # Define spaces based on overall game_file
    space_metrics = {}

    featurizer = selfplay_utils.get_featurizer(firmworld_version)

    space_metrics['obs_depth'] = featurizer.obs_feature_size
    space_metrics['comp_obs_depth'] = featurizer.comp_obs_feature_size
    space_metrics['context_depth'] = featurizer.context_size

    space_metrics['num_modes'] = game_file_summary['num_modes'].iloc[0]

    space_metrics['max_num_countries'] = game_file_summary['num_countries'].max()
    space_metrics['max_num_players'] = game_file_summary['num_firms'].max()
    space_metrics['max_game_length'] = (game_file_summary['num_years'] * game_file_summary['num_sub_rounds']).max()
    space_metrics['max_action_spaces'] = (game_file_summary['num_countries'] * space_metrics['num_modes']).max() + 1

    # Free up memory
    del featurizer

    print('Managed to load data')

    # Create fair background data
    fair_background_data = game_file_summary.sample(n=args.background_n, random_state=current_seed)
    current_seed += 1

    fair_background_obs, _ = load_obs_from_df(fair_background_data, game_file_path, space_metrics, firmworld_version=firmworld_version, device=device)
    fair_background_obs = list(fair_background_obs.values())
    _ = fair_background_obs.pop(3)

    print('Managed to load background obs')

    gs = GradientShap(base_agent)

    print('Managed to load GS')

    # Sample random data points to determine overall feature importances
    if args.random_n > 0:
        start_time = time.time()

        # Take random sample from plays
        random_sample = game_file_summary.sample(n=args.random_n, random_state=current_seed, ignore_index=True)
        current_seed += 1

        # Load respective obs files
        sample_obs, _ = load_obs_from_df(random_sample, game_file_path, space_metrics, firmworld_version=firmworld_version, device=device)

        sample_obs = list(sample_obs.values())
        action_mask = sample_obs.pop(3)
        masking_params = sample_obs[3][:, 0:3]

        # Adjust actions to fit sample (based on maximum number of countries in the list -> for batched processing)
        adjustment_factor = random_sample['raw_action'] // random_sample['num_countries']
        action_AI = (random_sample['raw_action']
                         - (adjustment_factor * random_sample['num_countries'])
                         + (adjustment_factor * space_metrics['max_num_countries']))

        targets = list(action_AI.astype(int))

        # Calculate shap values
        shap_values, deltas = attribute_batched(gs, sample_obs, fair_background_obs, targets, action_mask, masking_params)

        # Store output
        results = {'shap_vals': shap_values, 'actions': random_sample['country']}

        torch.save(results, output_path / 'random_shaps.pt')

        del random_sample, sample_obs, shap_values, results

        end_time = time.time()

        print(f'Completed general feature importances. Convergance deltas at {deltas:.2f}. Execution took {end_time - start_time:.2f}(s)')
    else:
        print('Skipped general feature importances.')

    # Release memory from previous background
    del fair_background_obs, fair_background_data

    # Filter for active and inactive game rounds
    active_plays = game_file_summary[game_file_summary['mode_id'] != game_file_summary['num_modes']]
    inactive_plays = game_file_summary[game_file_summary['mode_id'] == game_file_summary['num_modes']]

    # Create stratified background data
    inactive_rows = int(args.background_n * args.no_action_strat)
    strat_background_data = pd.concat([
        active_plays.sample(n=args.background_n - inactive_rows, random_state=current_seed),
        inactive_plays.sample(n=inactive_rows, random_state=current_seed)
    ], axis=0)
    current_seed += 1

    strat_background_obs, _ = load_obs_from_df(strat_background_data, game_file_path, space_metrics, firmworld_version=firmworld_version, device=device)
    strat_background_obs = list(strat_background_obs.values())
    _ = strat_background_obs.pop(3)


    # Sample random data points to determine overall active feature importances
    if args.random_n > 0:
        start_time = time.time()

        # Take random sample from plays
        random_sample = active_plays.sample(n=args.random_n, random_state=current_seed, ignore_index=True)
        current_seed += 1

        # Load respective obs files
        sample_obs, _ = load_obs_from_df(random_sample, game_file_path, space_metrics,
                                         firmworld_version=firmworld_version, device=device)

        sample_obs = list(sample_obs.values())
        action_mask = sample_obs.pop(3)
        masking_params = sample_obs[3][:, 0:3]

        # Adjust actions to fit sample (based on maximum number of countries in the list -> for batched processing)
        adjustment_factor = random_sample['raw_action'] // random_sample['num_countries']
        action_AI = (random_sample['raw_action']
                     - (adjustment_factor * random_sample['num_countries'])
                     + (adjustment_factor * space_metrics['max_num_countries']))

        targets = list(action_AI.astype(int))

        # Calculate shap values
        shap_values, deltas = attribute_batched(gs, sample_obs, strat_background_obs, targets, action_mask, masking_params)


        # Store output
        results = {'shap_vals': shap_values, 'actions': random_sample['country']}


        torch.save(results, output_path / 'random_active_shaps.pt')

        del random_sample, sample_obs, shap_values, results

        end_time = time.time()

        print(f'Completed general feature importances for active actions. Convergance deltas at {deltas:.2f}. Execution took {end_time - start_time:.2f}(s)')
    else:
        print('Skipped general feature importances for active actions.')


    # Calculate mode feature importances compared to alternative modes
    if args.mode_delta_n > 0:
        # Define combinations to test
        if args.firmworld_version == 'TCT':
            reference_dicts = [
                {'name': 'WOS_to_JV', 'mode': 'WOS', 'ref_mode': 'JV', 'ref_mode_id': 1, 'enf_budget_constr': False}, # WOS is compared to JV
                {'name': 'JV_to_WOS', 'mode': 'JV', 'ref_mode': 'WOS', 'ref_mode_id': 0, 'enf_budget_constr': True}, # JV is compared to WOS
            ]
        elif args.firmworld_version == 'ROT':
            reference_dicts = [
                {'name': 'JV_to_JVOpt', 'mode': 'JV', 'ref_mode': 'JV_Opt', 'ref_mode_id': 2, 'enf_budget_constr': True}, # Regular JV is compared to JV with Option
                {'name': 'JVOpt_to_JV', 'mode': 'JV_Opt', 'ref_mode': 'JV', 'ref_mode_id': 1, 'enf_budget_constr': False}, # JV with option is compared to regular JV
                {'name': 'Upgr_to_Nothing', 'mode': 'Growth', 'ref_mode': 'No Action', 'ref_mode_id': -1, 'enf_budget_constr': False}, # Growth Option is compared to doing nothing
                {'name': 'Exit_to_Nothing', 'mode': 'Exit', 'ref_mode': 'No Action', 'ref_mode_id': -1, 'enf_budget_constr': False}, # Exit option is compared to doing nothing
            ]
        else:
            raise ValueError(f'Unknown firmworld version: {args.firmworld_version}')

        for ref_dict in reference_dicts:
            start_time = time.time()
            # Filter for mode
            baseline = game_file_summary[game_file_summary['mode'] == ref_dict['mode']].copy()

            # Filter for budget
            if ref_dict['enf_budget_constr']:
                baseline = baseline[baseline['cumu_profits']>=baseline['base_min_cap']]

            # Calculate alternative action
            if ref_dict['ref_mode_id'] == -1:
                # If do nothing calculate the action value for doing nothing based on number of countries and modes
                baseline['alt_action'] = baseline['num_countries'] * baseline['num_modes']
            else:
                # Otherwise calculate alternative action for same country for the correct mode
                baseline['alt_action'] = baseline['country'] + ref_dict['ref_mode_id'] * baseline['num_countries']

            # Sample from all relevant action points
            baseline_sample = baseline.sample(n=args.mode_delta_n, random_state=current_seed, ignore_index=True)
            current_seed += 1

            # Free up memory
            del baseline

            # Get the respective obs
            sample_obs, _ = load_obs_from_df(baseline_sample, game_file_path, space_metrics, firmworld_version=firmworld_version,
                                             device=device)

            sample_obs = list(sample_obs.values())
            action_mask = sample_obs.pop(3)
            masking_params = sample_obs[3][:, 0:3]

            # Adjust actions to fit sample (based on maximum number of countries in the list -> for batched processing)
            adjustment_factor = baseline_sample['raw_action'] // baseline_sample['num_countries']
            action_AI = (baseline_sample['raw_action']
                         - (adjustment_factor * baseline_sample['num_countries'])
                         + (adjustment_factor * space_metrics['max_num_countries']))

            adjustment_factor = baseline_sample['alt_action'] // baseline_sample['num_countries']
            alt_action = (baseline_sample['alt_action']
                                - (adjustment_factor * baseline_sample['num_countries'])
                                + (adjustment_factor * space_metrics['max_num_countries']))

            # Define targets
            target_list = [list(action_AI.astype(int)), list(alt_action.astype(int))]

            master_list = [[] for i in range(4)]

            delta_list = []

            # Iterate through targets and calculate shap values
            for targets in target_list:
                # Calculate shap values
                shap_values, deltas = attribute_batched(gs, sample_obs, strat_background_obs, targets, action_mask,
                                                        masking_params)

                # Store shap values
                for i, array in enumerate(shap_values):
                    master_list[i].append(array)

                # Record delta
                delta_list.append(deltas)

            # Concatenate all individual shap arrays together
            for i, feature_list in enumerate(master_list):
                master_list[i] = torch.concat(master_list[i], dim=0)

            results = {'shap_vals': master_list,
                       'actions': baseline_sample['country']}

            torch.save(results, output_path / f'{ref_dict['name']}.pt')

            # Free up memory
            del sample_obs, shap_values, master_list, results, masking_params, action_mask

            # Print to log
            end_time = time.time()
            print(f'Completed mode delta analysis for {ref_dict['name']}. Convergance deltas at {np.mean(delta_list):.2f}. Execution took {end_time - start_time:.2f}(s)')
    else:
        print('Skipped mode delta analysis.')


    # Find first deviation points in play behavior
    if args.deviation_n > 0:
        start_time = time.time()

        # Only look at the benchmarked agent
        deviation_games = game_file_summary[game_file_summary['agent_id']=='firm_0'].copy()

        # Find all rows where plays differ and keep only first point for each game
        deviation_games['mismatch'] = deviation_games['raw_action'] != deviation_games['raw_action_benchmark']
        deviation_games = deviation_games.sort_values(by=['env_id', 'agent_id', 'time_index'])
        deviation_games = deviation_games[deviation_games['mismatch']]
        deviation_games = deviation_games.groupby(['env_id', 'agent_id'], as_index=False).first()

        # Sample from all deviation points
        dev_sample = deviation_games.sample(n=args.deviation_n, random_state=current_seed, ignore_index=True)
        current_seed += 1

        # Free up memory
        del deviation_games

        # Load the respective observations
        sample_obs, _ = load_obs_from_df(dev_sample, game_file_path, space_metrics, firmworld_version=firmworld_version, device=device)
        sample_obs = list(sample_obs.values())
        action_mask = sample_obs.pop(3)
        masking_params = sample_obs[3][:, 0:3]

        # Adjust actions to fit sample (based on maximum number of countries in the list -> for batched processing)
        adjustment_factor = dev_sample['raw_action'] // dev_sample['num_countries']
        action_AI = (dev_sample['raw_action']
                         - (adjustment_factor * dev_sample['num_countries'])
                         + (adjustment_factor * space_metrics['max_num_countries']))

        adjustment_factor = dev_sample['raw_action_benchmark'] // dev_sample['num_countries']
        action_Benchmark = (dev_sample['raw_action_benchmark']
                         - (adjustment_factor * dev_sample['num_countries'])
                         + (adjustment_factor * space_metrics['max_num_countries']))

        # Define targets
        target_list = [list(action_AI.astype(int)), list(action_Benchmark.astype(int))]

        master_list = [[] for i in range(4)]

        delta_list = []

        # Iterate through targets and calculate shap values
        for targets in target_list:
            # Calculate shap values
            shap_values, deltas = attribute_batched(gs, sample_obs, strat_background_obs, targets, action_mask,
                                                    masking_params)

            # Store shap values
            for i, array in enumerate(shap_values):
                master_list[i].append(array)

            # Record delta
            delta_list.append(deltas)

        # Concatenate all individual shap arrays together
        for i, feature_list in enumerate(master_list):
            master_list[i] = torch.concat(master_list[i], dim=0)

        results = {'shap_vals': master_list, 'actions': pd.DataFrame({'true_action': dev_sample['country'], 'comp_action': dev_sample['country_benchmark']})}

        torch.save(results, output_path / 'deviation_shaps.pt')

        # Free up memory
        del sample_obs, shap_values, master_list, results, dev_sample, masking_params, action_mask

        end_time = time.time()
        print(f'Completed deviation shap calculation. Convergance deltas at {np.mean(delta_list):.2f}.  Execution took {end_time - start_time:.2f}(s)')
    else:
        print(f'Skipped deviation shap calculation.')


    # Write log
    global_end_time = time.time()
    print(f'\nFinished shap analysis. Total execution took {global_end_time - global_start_time:.2f}(s)')


def load_obs_from_df(sample_df: pd.DataFrame, game_file_path: Path, space_metrics: dict, firmworld_version: str = 'TCT', device:torch.device = 'cpu'):
    num_steps = len(sample_df)

    obs_depth = space_metrics['obs_depth']
    comp_obs_depth = space_metrics['comp_obs_depth']
    max_num_countries = space_metrics['max_num_countries']
    max_num_players = space_metrics['max_num_players']
    max_game_length = space_metrics['max_game_length']
    max_action_spaces = space_metrics['max_action_spaces']
    context_depth = space_metrics['context_depth']

    num_modes = space_metrics['num_modes']


    sample_obs = {'next_obs': torch.zeros((num_steps, obs_depth, max_num_countries)).to(device),
                    'next_competitors': torch.zeros((num_steps, max_num_players - 1, comp_obs_depth, max_num_countries)).to(device),
                    'next_playhist': torch.zeros((num_steps, max_num_players - 1, max_game_length*2, comp_obs_depth)).to(device),
                    'action_mask': torch.zeros((num_steps, max_action_spaces),dtype=torch.int32).to(device),
                    'context': torch.zeros((num_steps, context_depth)).to(device)
                    }

    actions = torch.zeros(num_steps).to(device)

    i = 0
    for row in sample_df.itertuples():
        # Obs start at index 0 for action taken at year 1 -> therefore one offset required
        target_row = (row.year - 1) * row.num_sub_rounds + row.sub_round

        num_steps = row.num_years * row.num_sub_rounds
        num_comps = row.num_firms - 1
        num_countries = row.num_countries

        obs_file = torch.load(game_file_path / f'{row.env_id}_obs.pt')
        rel_obs = obs_file[row.agent_id]

        # Pad action mask
        action_mask_padded = selfplay_utils.apply_padding(rel_obs['action_mask'][target_row, :].unsqueeze(0), max_num_countries,
                                                          num_modes, padding_value=0, extra_action=True)

        # Insert obs into common tensors
        sample_obs['next_obs'][i, :, :num_countries] = rel_obs['next_obs'][target_row, :]
        sample_obs['context'][i] = rel_obs['context'][target_row, :]
        sample_obs['next_competitors'][i, :num_comps, :, :num_countries] = rel_obs['next_competitors'][target_row, :]
        sample_obs['next_playhist'][i, :num_comps, :num_steps * 2, :] = rel_obs['next_playhist'][target_row, :]
        sample_obs['action_mask'][i, :] = action_mask_padded[0]

        adjustment_factor = row.raw_action // num_countries
        action_padded = (row.raw_action
                         - (adjustment_factor * num_countries)
                         + (adjustment_factor * max_num_countries))

        actions[i] = action_padded

        i += 1

    return sample_obs, actions

def attribute_batched(explainer, inputs, baselines, target, action_mask, masking_params):
    # Create dicts for results
    batch_list = [[] for i in range(4)]
    delta_mean = []

    sample_length = len(target)

    # Iterate through batches
    for i in range(0, sample_length, args.batch_size):

        # Create batched subset
        batch_obs = [array[i:i + args.batch_size, :] for array in inputs]
        batch_action_mask = action_mask[i:i + args.batch_size, :]
        batch_masking_params = masking_params[i:i + args.batch_size, :]
        batch_targets = target[i:i + args.batch_size]

        # Define actual size of batch (can be shorter for last elements of sample)
        actual_size = len(batch_targets)

        # Set seeds
        set_seeds()

        # Calculate SHAP values
        shap_values, deltas = explainer.attribute(inputs=tuple(batch_obs),
                                           baselines=tuple(baselines),
                                           n_samples=args.n_samples,
                                           target=batch_targets,
                                           additional_forward_args=(batch_action_mask, batch_masking_params),
                                           return_convergence_delta=True)

        # Store shap values
        for i, array in enumerate(shap_values):
            batch_list[i].append(array.unsqueeze(0))

        # Record delta
        delta_mean.append(torch.nanmean(deltas).item() * actual_size)

    # Concatenate all individual shap arrays together
    for i, feature_list in enumerate(batch_list):
        batch_list[i] = torch.concat(batch_list[i], dim=1)

    # Calculate delta mean
    delta_mean = np.sum(delta_mean, axis=0) / sample_length

    return batch_list, delta_mean

def set_seeds(seed: int = 0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train RL vs. Fixed Policy for FirmWorldEnv')
    parser.add_argument('--firmworld_version', type=str, default='TCT',
                        help='Firmworld Version to use')
    parser.add_argument('--use_cuda', type=int, choices=[0, 1], default=1,
                        help='Use Cuda, if available')
    parser.add_argument('--model_dict_path', type=str, default='Outputs/Models/hyp_s_090625_TCT/TCT-24-0.01/baseline_model_firm_0.pt',
                        help='Path to model file to be used for evaluation')
    parser.add_argument('--file_path', type=str, default='Outputs/TCT_shap_test',
                        help='Path, where game logs are stored')

    parser.add_argument('--background_n', type=int, default=1000,
                        help='Number of samples to be used for shap background data')
    parser.add_argument('--n_samples', type=int, default=100,
                        help='Number of samples to be used during shap calculation')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size to be used for SHAP calculation')
    parser.add_argument('--no_action_strat', type=float, default=0.2,
                        help='Share of no action rows under stratified sampling')


    parser.add_argument('--random_n', type=int, default=500,
                        help='Number of samples to be used for general feature importances')
    parser.add_argument('--mode_n', type=int, default=0,
                        help='Number of samples to be used for mode feature importances')
    parser.add_argument('--mode_delta_n', type=int, default=500,
                        help='Number of samples to be used for mode alternative deltas')
    parser.add_argument('--deviation_n', type=int, default=500,
                        help='Number of samples to be used for deviations from benchmark plays')

    parser.add_argument('--start_seed', type=int, default=0,
                        help='Seed to be used for random state of SHAP experiment. This is independent of the seeds used for FirmWorld initializations')
    args = parser.parse_args()
    main(args)