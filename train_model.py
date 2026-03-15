import rl_utils.selfplay_utils as selfplay_utils
from rl_utils.mcts_sl_loop import MCTS_SL_Loop
from rl_utils.ppo_selfplay_rotating import PPOSelfPlayRotating

import yaml
from datetime import datetime
import sys
import os
from utils.utils import DualLogger
import argparse

from rl_utils.ppo_cnn_agent import CNNAgent_Spatial_Strat_CompExp as CNNAgent
import torch


def main(args):
    # Output path
    output_path = args.output_path
    os.makedirs(output_path, exist_ok=True)

    # Define logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sys.stdout = DualLogger(f"{output_path}/log_{timestamp}.txt", 5)

    # Set parametrization
    FirmWorldVersion = args.firmworld_version
    countries = args.num_countries
    num_firms = args.num_agents
    num_years = args.num_years
    num_seeds = args.num_seeds


    # Load model config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model_path.lower().endswith((".yaml", ".yml")):
        model_config = selfplay_utils.load_yaml_config(FirmWorldVersion, args.model_path)

        for param_name, param_val in model_config.items():
            print(f"{param_name}: {param_val}")
    elif args.model_path.lower().endswith(".pt"):
        model_config = CNNAgent.from_dict(torch.load(args.model_path, map_location=torch.device('cpu'))).to(device)
    else:
        raise ValueError(f'Unknown model file type. ')

    if bool(args.MCTS_pretraining):
        # Load MCTS config
        with open(args.MCTS_Config_path, 'r') as stream:
            MCTS_configs = yaml.safe_load(stream)

        # Print all configs for logging
        for topic, params in MCTS_configs.items():
            print(f"\n{topic}:")

            for param_name, param_val in params.items():
                print(f"{param_name}: {param_val}")

        # Create trainer instance for MCTS
        MCTS_trainer = MCTS_SL_Loop(model = model_config,
                                    MCTS_config=MCTS_configs['MCTS_settings'],
                                    FirmWorldVersion=FirmWorldVersion,
                                    use_cuda=True,
                                    model_output_path=output_path,
                                    num_processes = args.MCTS_num_processes,
                                    mp_backend = args.MCTS_mp_backend,
                                    **MCTS_configs['hyperparameters']
        )

        # Train model
        pre_trained_model = MCTS_trainer.train(countries, num_seeds, num_firms, num_years, start_index=0,
                                               **MCTS_configs['training_schedule'])
    else:
        pre_trained_model = model_config


    # Load PPO config
    with open(args.PPO_Config_path, 'r') as stream:
        PPO_config = yaml.safe_load(stream)


    # Print all configs for logging
    for topic, params in PPO_config.items():
        print(f"\n{topic}:")

        for param_name, param_val in params.items():
            print(f"{param_name}: {param_val}")

    # Create PPO Class for self play
    ppo = PPOSelfPlayRotating(model=pre_trained_model,
                              FirmWorldVersion=FirmWorldVersion,
                              use_cuda=True,
                              model_output_path=output_path,
                              print_optim_details = False,
                              print_optim_summary = False,
                              print_gradient_details = False,
                              verbose = True,
                              **PPO_config['hyperparameters'])

    # Train model
    in_sample_perf, agents = ppo.train(countries, num_seeds, num_firms, num_years,
                                       start_seed= args.start_seed,
                                       data_dict=PPO_config['data_dict_config'],
                                       **PPO_config['training_schedule'])


    # Performing final model evaluation
    print('\nFinal model Evaluation:')
    eval_batch, _ = selfplay_utils.create_world_batch(num_countries=countries,num_firms=num_firms,num_years=num_years,
                                                      num_seeds=args.eval_num_seeds,
                                                      FirmWorldVersion = args.firmworld_version,
                                                      start_seed=args.eval_start_seed,
                                                      data_dict=PPO_config['data_dict_config'])

    # Populate list of agents and tested agents
    final_agent = ppo.agents['firm_0']

    agents = {}
    tested_agents = []
    for i in range(0, max(num_firms)):
        agents[f'firm_{i}'] = final_agent
        tested_agents.append(f'firm_{i}')

    results, _, _ = selfplay_utils.evaluate_envs(eval_batch, agents = agents, tested_agents = tested_agents,
                                                 device=device, aggregate_agents=True,
                                                 print_details=True, print_reward_metrics=True, print_profit_metrics=True, print_sub_scores=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train RL vs. Fixed Policy for FirmWorldEnv')

    parser.add_argument('--MCTS_pretraining', type=int, choices=[0, 1], default=0,
                        help='Indicator, whether MCTS rollout collection and pretraining should be conducted')
    parser.add_argument('--MCTS_num_processes', type=int, default=1,
                        help='Number of processes for parallel processing for MCTS')
    parser.add_argument('--MCTS_mp_backend', type=str, default='mp', choices=['mp', 'dask'],
                        help='Backend for parallel processing for MCTS. MP launches multiple processes on same machine. Dask creates new SLURM jobs.')

    parser.add_argument('--output_path', type=str, default='test/train_model_dummy',
                        help='Path for outputs')
    parser.add_argument('--model_path', type=str, default='Configs/NN_model_config.yaml',
                        help='Path to either model config or model snapshot')
    parser.add_argument('--MCTS_Config_path', type=str, default='Configs/MCTS_config.yaml',
                        help='Path to MCTS config yaml')
    parser.add_argument('--PPO_Config_path', type=str, default='Configs/PPO_config.yaml',
                        help='Path to PPO config yaml')

    parser.add_argument('--firmworld_version', type=str, default='ROT',
                        help='Firmworld Version to use')

    # Simulation setups to be used for training
    parser.add_argument('--num_agents', nargs="+", type=int, default=[2,3,5],
                        help='Number of agents in the simulation')
    parser.add_argument('--num_years', nargs="+", type=int, default=[30,40,50],
                        help='Number of years played in the simulation')
    parser.add_argument('--num_countries', nargs="+", type=int, default=[40,60,80],
                        help='Number of countries in the simulation')
    parser.add_argument('--num_seeds', type=int, default=4,
                        help='Number of different world seeds')
    parser.add_argument('--start_seed', type=int, default=0,
                        help='First seed to be used - set such to avoid overlap with seeds used in other places.')

    # Seeds for evaluation
    parser.add_argument('--eval_num_seeds', type=int, default=16,
                        help='Number of seeds to be used for evaluation')
    parser.add_argument('--eval_start_seed', type=int, default=2000,
                        help='First seed to be used for evaluation - set such to avoid overlap with seeds used in other places.')


    args = parser.parse_args()
    main(args)