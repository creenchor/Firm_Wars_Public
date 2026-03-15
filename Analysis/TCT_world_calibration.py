import os, sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.append(str(REPO_ROOT))

import argparse

import firm_world

from strategies.calibration_agents import RandomAction_Agent, BrandAware_Agent

import rl_utils.selfplay_utils as selfplay_utils

from utils.utils import DualLogger
from utils.utils import summarize_games

import time

def main(args):

    summary_path = REPO_ROOT / args.output_folder_path
    output_path = summary_path / args.calibration_agent

    # Create output path if not existing yet
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # Initiate file logger
    sys.stdout = DualLogger(f"{output_path}/log.txt", timeout=0)

    # Log start time
    start_time = time.time()

    # Print passed parameters
    print('Running with following parameter settings:')
    for key, value in vars(args).items():
        print(f"{key}: {value}")
    print('')

    # Only run game file production if summarize_only is False
    if bool(args.summarize_only) == False:
        # Get correct classes/functions, depending on FirmWorld version
        firmworld_version = args.firmworld_version

        FirmWorldEnv = firm_world.get_simulation_class(firmworld_version)

        # Create main agent
        if args.calibration_agent == 'random':
            calibration_agent = RandomAction_Agent()
        elif args.calibration_agent == 'brandaware':
            calibration_agent = BrandAware_Agent()
        else:
            raise ValueError(f'Unknown calibration agent: {args.calibration_agent}')

        # Create dict of agents
        agents = {}
        for i in range(0, max(args.num_agents)):
            agents[f'firm_{i}'] = calibration_agent

        # Create evaluation batch
        _, world_batch_config = selfplay_utils.create_world_batch(args.num_countries, args.num_years, args.num_agents,
                                                                  num_seeds=args.num_seeds, start_seed=args.start_seed,
                                                                  FirmWorldVersion = firmworld_version,
                                                                  create_objects=False, # Only create configs
                                                                  save_results = True,
                                                                  output_path = output_path,
                                                                  use_config_as_id = True,
                                                                  data_dict= {'comp_int': 0, 'initial_capital': 500000}
                                                                  )

        # Run evaluation
        for env_config in world_batch_config:
            env = FirmWorldEnv(**env_config)

            _ = selfplay_utils.play_full_game(env, agents, device='cpu')

        end_time = time.time()
        print(f'\nEvaluation Completed. Evaluated {len(world_batch_config)} games. Execution took {end_time - start_time:.2f}(s)')
    else:
        print(f'\nGame file execution skipped. ')

    # Identify target files
    target_files = {pos_json.replace(".dat", "").replace("_benchmark", ""):
                    output_path/pos_json
                    for pos_json in os.listdir(output_path) if
                    pos_json.endswith('.dat') and 'benchmark' not in pos_json}

    # Extract mode choices and save to path
    _ = summarize_games(target_files, output_path=summary_path / f'{args.calibration_agent}_summary.csv')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train RL vs. Fixed Policy for FirmWorldEnv')
    parser.add_argument('--firmworld_version', type=str, default='TCT',
                        help='Firmworld Version to use')
    parser.add_argument('--output_folder_path', type=str, default='Outputs/TCT_calibration',
                        help='Path, where game logs should  be stored')
    parser.add_argument('--calibration_agent', type=str, choices=['random', 'brandaware'], default='random',
                        help='Which calibration agent to use')

    # Simulation setups to be used for training
    parser.add_argument('--num_agents', nargs="+", type=int, default=[3],
                        help='Number of agents in the simulation')
    parser.add_argument('--num_years', nargs="+", type=int, default=[30],
                        help='Number of years played in the simulation')
    parser.add_argument('--num_countries', nargs="+", type=int, default=[60],
                        help='Number of countries in the simulation')
    parser.add_argument('--num_seeds', type=int, default=10,
                        help='Number of different world seeds')
    parser.add_argument('--start_seed', type=int, default=200000,
                        help='First seed to be used - set such to avoid overlap with seeds used in other places.')


    parser.add_argument('--summarize_only', type=int, choices=[0, 1], default=0,
                        help='Just summarize existing game files without executing analysis rerun.')
    args = parser.parse_args()

    main(args)