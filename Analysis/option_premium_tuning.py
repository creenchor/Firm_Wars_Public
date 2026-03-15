import os, sys

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.append(str(REPO_ROOT))


import argparse
import torch
import sys
from utils.utils import DualLogger, FileLogger
import numpy as np
import pandas as pd
import time

import firm_world
import strategies.heuristic_agent as heuristic_agents
import rl_utils.selfplay_utils as selfplay_utils


FirmWorldVersion = 'ROT'

def main(args):
    output_path = REPO_ROOT / args.output_folder_path

    # Create output path if not existing yet
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # Inititate file logger
    sys.stdout = DualLogger(f"{output_path}/log_option_premium_tuning.txt", timeout=0)

    # Log start time
    start_time = time.time()

    # Print passed parameters
    print('Running with following parameter settings:')
    for key, value in vars(args).items():
        print(f"{key}: {value}")
    print('')

    use_cuda = args.use_cuda

    device = torch.device("cuda" if torch.cuda.is_available() and use_cuda else "cpu")

    FirmWorldEnv = firm_world.get_simulation_class(FirmWorldVersion)
    Heuristic_Agent = heuristic_agents.get_heuristic_agent_class(FirmWorldVersion)


    # Define testing agents
    agent_dict = {
        f'Never Option': Heuristic_Agent(decision_rule='no_option_only'),
        f'Always Option': Heuristic_Agent(decision_rule='option_only')
    }

    # Create result list
    results = []

    seeds = range(args.start_seed, args.start_seed + args.num_seeds)

    # Iterate through agents
    for agent_name, agent in agent_dict.items():
        agents = {}
        for i in range(0, max(args.num_agents)):
            agents[f'firm_{i}'] = agent

        # Test option premium
        for option_premium in args.option_premia:
            _, world_batch_config = selfplay_utils.create_world_batch(args.num_countries, args.num_years,
                                                                      args.num_agents,
                                                                      args.num_seeds, start_seed=args.start_seed,
                                                                      FirmWorldVersion=FirmWorldVersion,
                                                                      data_dict = {'option_premium_base': option_premium},
                                                                      create_objects=False)
            for env_config in world_batch_config:
                eval_env = FirmWorldEnv(**env_config)

                average_real_premium = np.mean(eval_env.option_premia)

                country = env_config['num_countries']
                years = env_config['num_years']
                num_firms = env_config['num_firms']
                seed = env_config['seed']

                action_counts = {'WOS': 0, 'JV': 0, 'JV_Opt': 0, 'Exit': 0, 'Nothing': 0}


                result_dict = selfplay_utils.play_full_game(eval_env, agents, device)

                for a, actions in result_dict['active_action_count'].items():
                    for mode, count in actions.items():
                        action_counts[mode] += count

                wealths = np.mean(list(result_dict['final_wealths'].values()))

                base_results = {'Agent': agent_name, 'Option Premium': option_premium, 'Eff. Option Premium': average_real_premium,
                                'num_countries': country, 'num_years': years, 'num_firms': num_firms, 'seed':seed,  'wealths': np.mean(wealths)}
                action_stats = {key: np.mean(value) for key, value in action_counts.items()}

                results.append(base_results | action_stats)

            print(f'Agent {agent_name} with Option Premium {option_premium} completed!')

    # Convert to DataFrame
    df = pd.DataFrame(results)

    # Save dataframe
    df.to_csv(output_path / f'option_premium_tuning.csv', index=False)

    end_time = time.time()
    print(f'\nEvaluation Completed. Execution took {end_time - start_time:.2f}(s)')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train RL vs. Fixed Policy for FirmWorldEnv')
    parser.add_argument('--output_folder_path', type=str, default='test/ROT_calibration',
                        help='Path, where game logs should be stored')
    parser.add_argument('--use_cuda', type=int, choices=[0, 1], default=0,
                        help='Use Cuda, if available')
    parser.add_argument('--num_countries', nargs="+", type=int, default=[40,60,80],
                        help='Number of countries')
    parser.add_argument('--num_years', nargs="+", type=int, default=[30,40,50],
                        help='Number of years')
    parser.add_argument('--num_agents', nargs="+", type=int,
                        default=[2,3,5], help='Number agents/firms')
    parser.add_argument('--num_seeds', type=int, default=100,
                        help='List or range of seeds (default: 0)')
    parser.add_argument('--start_seed', type=int, default=2000,
                        help='First seed to be used - set such to avoid overlap with seeds used in other places.')
    parser.add_argument('--option_premia', nargs="+", type=float, default=np.round(np.arange(0.5, 2.5, 0.1), 6).tolist(),
                        #np.round(np.arange(0.005, 0.0501, 0.0025), 6).tolist()
                        help='List of option premia to test')
    args = parser.parse_args()

    main(args)

