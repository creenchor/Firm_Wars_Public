import os, sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.append(str(REPO_ROOT))

import argparse

import torch

import firm_world
import strategies.heuristic_agent as heuristic_agents
import rl_utils.selfplay_utils as selfplay_utils


from rl_utils.ppo_cnn_agent import CNNAgent_Spatial_Strat_CompExp as CNNAgent
from utils.utils import DualLogger
from utils.utils import summarize_games, summarize_performance

import time

def main(args):
    output_path = REPO_ROOT / args.output_folder_path
    output_path_files = output_path / 'game_files'
    model_path = REPO_ROOT / args.model_dict_path

    # Create output path if not existing yet
    if not os.path.exists(output_path_files):
        os.makedirs(output_path_files)

    # Inititate file logger
    sys.stdout = DualLogger(f"{output_path_files}/log.txt", timeout=0)

    # Log start time
    start_time = time.time()

    # Print passed parameters
    print('Running with following parameter settings:')
    for key, value in vars(args).items():
        print(f"{key}: {value}")
    print('')

    # Get correct classes/functions, depending on FirmWorld version
    firmworld_version = args.firmworld_version

    # Only run game file production if summarize_only is False
    if bool(args.summarize_only) == False:
        # Set device for model
        use_cuda = bool(args.use_cuda)
        device = torch.device("cuda" if torch.cuda.is_available() and use_cuda else "cpu")

        # Get correct class/ function versions
        FirmWorldEnv = firm_world.get_simulation_class(firmworld_version)
        Heuristic_Agent = heuristic_agents.get_heuristic_agent_class(firmworld_version)

        # Create main agent
        base_agent = CNNAgent.from_dict(torch.load(model_path, map_location=torch.device('cpu'))).to(device)

        # Create dict of agents
        agents = {}
        for i in range(0, max(args.num_agents)):
            agents[f'firm_{i}'] = base_agent

        # Create evaluation batch
        _, world_batch_config = selfplay_utils.create_world_batch(args.num_countries, args.num_years, args.num_agents,
                                                                  num_seeds=args.num_seeds, start_seed=args.start_seed,
                                                                  FirmWorldVersion = firmworld_version,
                                                                  create_objects=False, # Only create configs
                                                                  save_results = True,
                                                                  output_path = output_path_files,
                                                                  use_config_as_id = True
                                                                  )

        # Run evaluation
        main_scores, sub_scores, results_df = selfplay_utils.evaluate_envs(world_batch_config, agents=agents,
                                                                           FirmWorldVersion=firmworld_version,
                                                                           tested_agents=['firm_0'],
                                                                           device = device,
                                                                           store_obs = True,
                                                                           print_details = True,
                                                                           print_sub_scores = True,
                                                                           print_reward_metrics = True,
                                                                           print_profit_metrics = True)

        if firmworld_version == 'ROT':
            # For ROT additionally run scenario with limited option use
            _, world_batch_config_noopt = selfplay_utils.create_world_batch(args.num_countries, args.num_years, args.num_agents,
                                                                      num_seeds=args.num_seeds, start_seed=args.start_seed,
                                                                      FirmWorldVersion = firmworld_version,
                                                                      create_objects=False, # Only create configs
                                                                      save_results = True,
                                                                      output_path = output_path_files,
                                                                      use_config_as_id = True,
                                                                      data_dict = {'agent_wise_mode_deact': {'firm_0': ['JV_Opt']}}
                                                                      )

            # Iterate over configs and play game (no need to benchmark, as the benchmark should have all options and can thus be reused form previous step benchmark)
            for env in world_batch_config_noopt:
                env['id'] = env['id'] + '_noopt'
                no_opt_env = FirmWorldEnv(**env)
                selfplay_utils.play_full_game(no_opt_env, agents, device=device, store_obs=True)

        end_time = time.time()
        print(f'\nEvaluation Completed. Evaluated {len(world_batch_config)} games. Execution took {end_time - start_time:.2f}(s)')
    else:
        print(f'\nGame file execution skipped. ')

    # Identify target files
    target_files = {pos_json.replace(".dat", "").replace("_benchmark", ""):
                    output_path_files/pos_json
                    for pos_json in os.listdir(output_path_files) if
                    pos_json.endswith('.dat') and 'benchmark' not in pos_json and 'noopt' not in pos_json}

    # Extract mode choices and save to path
    _ = summarize_games(target_files, output_path=output_path / 'game_file_summary.csv')

    # Identify benchmark files
    benchmark_files = {pos_json.replace(".dat", "").replace("_benchmark", ""):
                    output_path_files/pos_json
                    for pos_json in os.listdir(output_path_files) if
                    pos_json.endswith('.dat') and 'benchmark' in pos_json}

    # Extract mode choices and save to path
    _ = summarize_games(benchmark_files, output_path=output_path / 'benchmark_summary.csv')

    if firmworld_version == 'ROT':
        # Identify no option game files
        noopt_files = {pos_json.replace(".dat", "").replace("_noopt", ""):
                        output_path_files/pos_json
                        for pos_json in os.listdir(output_path_files) if
                        pos_json.endswith('.dat') and 'noopt' in pos_json}

        additional_dicts = {'no_opt': noopt_files}
    else:
        additional_dicts = {}

    # Create performance overview
    _ = summarize_performance(target_files, benchmark_files, additional_dicts, 'firm_0', output_path / 'performance_overview.csv')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train RL vs. Fixed Policy for FirmWorldEnv')
    parser.add_argument('--firmworld_version', type=str, default='TCT',
                        help='Firmworld Version to use')
    parser.add_argument('--use_cuda', type=int, choices=[0, 1], default=1,
                        help='Use Cuda, if available')

    parser.add_argument('--model_dict_path', type=str, default='Configs/NN_model_config.yaml',
                        help='Path to model file to be used for evaluation')
    parser.add_argument('--output_folder_path', type=str, default='Test/eval_worlds_test/',
                        help='Path, where game logs should be stored')

    # Simulation setups to be used for training
    parser.add_argument('--num_agents', nargs="+", type=int, default=[3],
                        help='Number of agents in the simulation')
    parser.add_argument('--num_years', nargs="+", type=int, default=[30],
                        help='Number of years played in the simulation')
    parser.add_argument('--num_countries', nargs="+", type=int, default=[60],
                        help='Number of countries in the simulation')
    parser.add_argument('--num_seeds', type=int, default=10,
                        help='Number of different world seeds')
    parser.add_argument('--start_seed', type=int, default=100000,
                        help='First seed to be used - set such to avoid overlap with seeds used in other places.')

    parser.add_argument('--summarize_only', type=int, choices=[0, 1], default=0,
                        help='Just summarize existing game files without executing analysis rerun.')
    args = parser.parse_args()
    main(args)