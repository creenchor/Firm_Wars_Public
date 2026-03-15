import os
import argparse
import sys
import torch
import time

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.append(str(REPO_ROOT))

# Choose desired versions to be used
from utils.utils import DualLogger, FileLogger

import strategies.heuristic_agent as heuristic_agents
import rl_utils.selfplay_utils as selfplay_utils

from rl_utils.ppo_cnn_agent import CNNAgent_Spatial_Strat_CompExp as CNNAgent_CompExp
from strategies.MCTS_agent import MCTS_Agent as MCTS_Agent


def main(args, logger_class = DualLogger):
    start_time = time.time()

    # Specify output path
    full_path = f"{args.path}"

    if not os.path.exists(full_path):
        os.makedirs(full_path)

    # Inititate file logger
    if logger_class is not None:
        sys.stdout = logger_class(f"{full_path}/log.txt")

    print('Training with following parameter settings:')
    for key, value in vars(args).items():
        print(f"{key}: {value}")

    print('')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load correct Heuristic Agent Model class
    Heuristic_Agent = heuristic_agents.get_heuristic_agent_class(args.firmworld_version)

    # Initialize Sim_Agent
    if args.Sim_Agent == 'Heuristic':
        Sim_Agent = Heuristic_Agent()
    elif args.Sim_Agent == 'RL':
        try:
            Sim_Agent = CNNAgent_CompExp.from_dict(
                torch.load(args.Sim_Agent_Path, map_location=device)).to(device)
        except:
            print('Error loading Sim_Agent model')
            Sim_Agent = None
    else:
        Sim_Agent = None

    # Initialize Guidance_Agent
    if args.Guidance_Agent == 'Heuristic':
        Guidance_Agent = Heuristic_Agent()
    elif args.Guidance_Agent == 'RL':
        try:
            Guidance_Agent = CNNAgent_CompExp.from_dict(
                torch.load(args.Guidance_Agent_Path, map_location=device)).to(device)
        except:
            print('Error loading Guidance_Agent model')
            Guidance_Agent = None
    else:
        Guidance_Agent = None


    # Initialize MCTS agent
    MCTS = MCTS_Agent(args.firmworld_version, device,
                      args.iterations, args.c_param, args.alpha,
                      args.c_pw, args.target_c_pw, args.alpha_pw, args.tau, args.beta,
                      bool(args.random_sampling), bool(args.use_PUCT),
                      args.node_eval,
                      Sim_Agent=Sim_Agent,
                      Guidance_Agent=Guidance_Agent)

    agents = {}
    agents['firm_0'] = MCTS

    # Initialize opponent agents
    for i in range (1, max(args.num_agents)):
        agents[f'firm_{i}'] = Heuristic_Agent()

    # Create evaluation batch
    _, world_batch_config = selfplay_utils.create_world_batch(args.num_countries, args.num_years, args.num_agents,
                                                              num_seeds=args.num_seeds, start_seed=args.start_seed,
                                                              FirmWorldVersion=args.firmworld_version,
                                                              )

    # Run evaluation
    main_scores, sub_scores, results_df = selfplay_utils.evaluate_envs(world_batch_config, agents=agents,
                                                                       tested_agents=['firm_0'],
                                                                       device=device,
                                                                       aggregate_agents=True,
                                                                       print_details=True,
                                                                       print_sub_scores=True,
                                                                       print_reward_metrics=True,
                                                                       print_profit_metrics=True)

    end_time = time.time()

    print(f'Play took {end_time - start_time:.2f}(s)')

    if logger_class is not None:
        sys.stdout.close_logger()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train RL vs. Fixed Policy for FirmWorldEnv')

    parser.add_argument('--path', type=str, default='test/MCTS_hyper_search_dummy',
                        help='Path to Save')
    parser.add_argument('--firmworld_version', type=str, default='TCT',
                        help='Firmworld Version to use')

    # Simulation setups to be used for training
    parser.add_argument('--num_agents', nargs="+", type=int, default=[3],
                        help='Number of agents in the simulation')
    parser.add_argument('--num_years', nargs="+", type=int, default=[30],
                        help='Number of years played in the simulation')
    parser.add_argument('--num_countries', nargs="+", type=int, default=[60],
                        help='Number of countries in the simulation')
    parser.add_argument('--num_seeds', type=int, default=10,
                        help='Number of different world seeds')
    parser.add_argument('--start_seed', type=int, default=0,
                        help='First seed to be used - set such to avoid overlap with seeds used in other places.')

    # MCTS Parameters
    parser.add_argument('--iterations', type=int, default=500,
                        help='Number of iterations used by the Monte Carlo Tree Search')
    parser.add_argument('--c_param', type=float, default=0.4,
                        help='Parameter balancing greediness and exploration')
    parser.add_argument('--alpha', type=float, default=0.0,
                        help='Decay parameter of c-param')
    parser.add_argument('--c_pw', type=int, default=5,
                        help='C parameter for progressive widening. Set to 0 to always allow maximum number of children')
    parser.add_argument('--target_c_pw', type=int, default=40,
                        help='Target C parameter for progressive widening. Max number of actions expanded at the root after all iteraitons')
    parser.add_argument('--alpha_pw', type=float, default=0.5,
                        help='Alpha Parameter for progressive widening. Set to 0 to set to static top-k based on c_pw. Set to 1 for linear growth')
    parser.add_argument('--tau', type=float, default=0,
                        help='Temperature scaling for softmax calculation of results. Use tau=0 for raw backpropagation of simulation result')
    parser.add_argument('--beta', type=float, default=0,
                        help='Scaling of exploration by depth. Use 0 to deactivate')
    parser.add_argument('--random_sampling', type=int, choices=[0, 1], default=0,
                        help='Whether new nodes are created in random order or in ranked order of the Guidance Agent')
    parser.add_argument('--use_PUCT', type=int, choices=[0, 1], default=1,
                        help='Whether to use Predict UCT based on Guidance Agents probabilities')
    parser.add_argument('--node_eval', type=str, choices=['simulation', 'RL_Value', 'node_state'], default='simulation',
                        help='How nodes are evaluated. If simulation, Sim_Agent has to be not None. If RL_Value, Guidance_Agent has to provide a value estimate.')
    parser.add_argument('--Sim_Agent', type=str, choices=['Heuristic', 'RL'], default='Heuristic',
                        help='Agent used to simulate game outcomes from a certain node')
    parser.add_argument('--Sim_Agent_Path', type=str, default=None,
                        help='Path to model file if Sim_Agent is RL')
    parser.add_argument('--Guidance_Agent', type=str, choices=['Heuristic', 'RL'], default=None,
                        help='Agent used for providing value estimates, action ranks and action probabilities')
    parser.add_argument('--Guidance_Agent_Path', type=str, default=None,
                        help='Path to model file if Guidance_Agent is RL')


    args = parser.parse_args()
    main(args)