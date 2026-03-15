import os
import argparse
import sys
import copy
import torch

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.append(str(REPO_ROOT))

from rl_utils.ppo_selfplay_rotating import PPOSelfPlayRotating
from utils.utils import DualLogger, FileLogger

from strategies.heuristic_agent import Heuristic_Agent

import rl_utils.selfplay_utils as selfplay_utils

from rl_utils.ppo_cnn_agent import CNNAgent_Spatial_Strat_CompExp as CNNAgent


# Training
UPDATE_EPOCHS = 10           # Number of update epochs for each batch
BATCH_SIZE = 64             # Mini Batch Size

# PPO
PG_COEF = 0.2               # Coefficient of policy loss
VF_COEF = 0.01              # Coefficient of value loss
ENT_COEF = 0#.004#001       # Coefficient of entropy loss

CLIP_COEF = 0.1             # Clip coefficient for policiy updates
CLIP_VLOSS = True           # Activate value loss clipping
CLIP_VLOSS_COEF = 0.8       # Coefficient for value loss cliipping

ENT_DECAY = 1#0.995         # Entropy decay

LR_ALPHA = 1e-07            # Learning Rate
ANNEAL_LR = False           # Activate learning rate annealing
LR_ANNEAL_RATE = 0.99       # Learing rate annealing rate

GAMMA = 0.99                # Discount factor from Belman-equation (time-value of future rewards)
GAE_LAMBDA = 0.99            # Generalized advantage estimate: Balancing immediate and future rewards; 0=Only look at immediate rewards (from t to t+1) , 1=look at all rewards until final step

NORM_ADV = False            # Normalize advantage estimates
NORM_RETURN = False         # Normalize returns

MAX_GRAD_NORM = None        # Clip gradients
TARGET_KL = None            # Smoothes out the KL-Distributions, but really hard to set the value

EPSILON = 0                 # Rate of random actions to increase exploration
EPSILON_ANNEALING_RATE = 1  # Annealing rate for epsilon



def main(args):
    test_hyperparams(args, DualLogger)

def test_hyperparams(args, logger_class = FileLogger):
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

    # Load model if specified, otherwise create model based on arg specifications
    if args.baseline_model_path is not None:
        agent_specs = args.baseline_model_path
    else:
        firmworld_dims = selfplay_utils.get_firmworld_dims(args.firmworld_version)
        agent_specs = CNNAgent(
            num_modes=firmworld_dims['num_modes'], obs_depth=firmworld_dims['obs_depth'], comp_depth=firmworld_dims['comp_depth'], param_depth=firmworld_dims['context_depth'],
            gen_context_depth=firmworld_dims['gen_context_depth']
            , network_type=args.network_type, none_agg_type=args.none_agg_type, dropout=args.dropout, rnn_type=args.rnn_type,
            rnn_layers=args.rnn_layers,
            add_context=args.add_context, comp_agg_type=args.comp_agg_type, num_heads=args.num_heads,
            attention_for_critic=args.attention_for_critic,
            attention_weights_only=bool(args.attention_weights_only), num_critic_tokens=args.num_critic_tokens,
            no_action_tokens=args.no_action_tokens,
            critic_query_context=bool(args.critic_query_context), add_context_comp=bool(args.add_context_comp),
            none_agg_num_heads=args.none_agg_num_heads,
            critic_num_heads=args.critic_num_heads, no_action_query_context=args.no_action_query_context, no_act_calib=args.no_act_calib,
            action_calibration=args.action_calibration
        ).to(device)


    # Initiate ppo Class
    ppo = PPOSelfPlayRotating(
        model = agent_specs,
        FirmWorldVersion=args.firmworld_version,
        UPDATE_EPOCHS=UPDATE_EPOCHS, BATCH_SIZE=args.batch_size,
        PG_COEF=PG_COEF, VF_COEF=VF_COEF, ENT_COEF=args.ent_coef,
        CLIP_COEF=CLIP_COEF, CLIP_VLOSS=CLIP_VLOSS, CLIP_VLOSS_COEF=CLIP_VLOSS_COEF,
        ENT_DECAY=args.ent_decay,
        LR_ALPHA=args.lr_alpha, ANNEAL_LR=ANNEAL_LR, DYN_ANNEAL_LR=False, LR_ANNEAL_RATE=LR_ANNEAL_RATE,
        GAMMA=GAMMA, GAE_LAMBDA=GAE_LAMBDA,
        NORM_ADV=NORM_ADV, NORM_RETURN=NORM_RETURN,
        MAX_GRAD_NORM=MAX_GRAD_NORM, TARGET_KL=TARGET_KL,
        EPSILON=EPSILON, EPISOLON_ANNEALING=EPSILON_ANNEALING_RATE,
        use_cuda=True,
        model_output_path = full_path,
        print_optim_summary=True
    )


    # Run training
    target_rounds_per_update = args.num_episodes


    data_dict = {'int_reward_scale': args.int_reward_scale,
                 'aux_reward_scale': args.aux_reward_scale,
                 'aux_reward_lookback': args.aux_reward_lookback}

    # Perform baseline training if a model path was specified
    if args.baseline_model_path is None:
        print('Starting training for baseline model...\n')

        if bool(args.add_static_agent):
            custom_agent_list = {}

            for i in range(args.num_agents[0]-1):
                custom_agent_list[f'firm_{i}'] = ppo.agent
            custom_agent_list[f'firm_{args.num_agents[0]-1}'] = Heuristic_Agent(device=device)
        else:
            custom_agent_list = None


        smoothed_performance, model_dict = ppo.train(countries=args.num_countries, num_seeds=args.num_seeds, num_firms=args.num_agents, num_years=args.num_years,
                                                     start_seed = args.start_seed,
                                                       train_parallel_world=args.parallel_worlds,
                                                       num_rounds=args.num_rounds, training_period=args.training_period, num_episodes=target_rounds_per_update,
                                                       self_play=True, self_play_all_learning=True,
                                                     agents = custom_agent_list,
                                                     data_dict=data_dict,
                                                     run_name = 'baseline')

        print(f"Smoothed training score: {smoothed_performance['firm_0'] * 100:.2f}%")

        ppo.agent = ppo.agents['firm_0']

    # Perform league training if specified to do so
    if bool(args.perform_league_training):
        # Create league list
        # Create league agent list
        league_agents = {}
        league_agents['benchmark'] = Heuristic_Agent(device=device)
        league_agents['baseline_model'] = copy.deepcopy(ppo.agent)
        league_agents['baseline_model'].state_processor.comp_rnn.flatten_parameters()

        # Reset entropy coefficient
        ppo.ENT_COEF = 0

        # Train exploiter model
        print('Starting training for exploiter model...\n')

        agents = {}
        for i in range(max(args.num_agents)):
            agents[f"firm_{i}"] = copy.deepcopy(ppo.agent)
            agents[f"firm_{i}"].state_processor.comp_rnn.flatten_parameters()

        learning_agents = ['firm_0']

        smoothed_performance, state_dict = ppo.train(countries=[60], num_seeds=range(6, 6+args.num_seeds), num_firms=args.num_agents, num_years=args.num_years,
                                                     start_seed=args.start_seed,
                                                       train_parallel_world=args.parallel_worlds,
                                                       num_rounds=10, training_period=args.training_period, num_episodes=target_rounds_per_update * 3,
                                                       self_play=False, self_play_all_learning=False,
                                                        agents=agents, learning_agents=learning_agents,
                                                     data_dict=data_dict,
                                                     run_name = 'exploiter'
                                                     )

        print(f"Smoothed training score for exploiter model: {smoothed_performance['firm_0'] * 100:.2f}%")

        # Add newly trained exploiter model to league list
        league_agents['exploiter_model'] = copy.deepcopy(ppo.agents['firm_0'])
        league_agents['exploiter_model'].state_processor.comp_rnn.flatten_parameters()


        # Perform league training
        agents = {}
        agents['firm_0'] = copy.deepcopy(league_agents['baseline_model'])
        agents['firm_0'].state_processor.comp_rnn.flatten_parameters()

        learning_agents = ['firm_0']

        smoothed_performance, state_dict = ppo.train(countries=[60], num_seeds=range(6, 6+args.num_seeds), num_firms=args.num_agents, num_years=args.num_years,
                                                     start_seed=args.start_seed,
                                                       train_parallel_world=args.parallel_worlds,
                                                       num_rounds=10, training_period=args.training_period, num_episodes=target_rounds_per_update * 3,
                                                       self_play=False, self_play_all_learning=False,
                                                        agents=agents, learning_agents=learning_agents, league_agents=league_agents,
                                                     data_dict=data_dict, run_name = 'final')

        print(f"Smoothed training score for final model: {smoothed_performance['firm_0'] * 100:.2f}%")

        ppo.agent = ppo.agents['firm_0']


    # Prepare evaluation
    agent_CompExp = ppo.agent


    # Populate list of agents and tested agents
    agents = {}
    tested_agents = []
    for i in range(0, max(args.num_agents)):
        agents[f'firm_{i}'] = agent_CompExp
        tested_agents.append(f'firm_{i}')

    # Create evaluation batch
    _, world_batch_config = selfplay_utils.create_world_batch(args.num_countries, args.num_years, args.num_agents,
                                                              num_seeds=args.eval_num_seeds, start_seed=args.eval_start_seed,
                                                              FirmWorldVersion=args.firmworld_version,
                                                              create_objects=False,  # Only create configs
                                                              )

    # Run evaluation
    main_scores, sub_scores, results_df = selfplay_utils.evaluate_envs(world_batch_config, agents=agents,
                                                                       FirmWorldVersion=args.firmworld_version,
                                                                       tested_agents=tested_agents,
                                                                       device=device,
                                                                       aggregate_agents=True,
                                                                       print_details=True,
                                                                       print_sub_scores=True,
                                                                       print_reward_metrics=True,
                                                                       print_profit_metrics=True)

    if logger_class is not None:
        sys.stdout.close_logger()



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train RL vs. Fixed Policy for FirmWorldEnv')

    # Target path and simulation version to be played
    parser.add_argument('--path', type=str, default='test/hyper_search_dummy',
                        help='Path to Save')
    parser.add_argument('--firmworld_version', type=str, default='TCT',
                        help='Firmworld Version to use')

    # Learning parameters
    parser.add_argument('--lr_alpha', type=float, default=1e-05,
                        help='Learning Rate')
    parser.add_argument('--ent_coef', type=float, default=0.01,
                        help='Entropy Coefficient')
    parser.add_argument('--ent_decay', type=float, default=0.9,
                        help='Entropy Decay')
    parser.add_argument('--int_reward_scale', type=float, default=1,
                        help='Scaling of Intermediate Rewards')
    parser.add_argument('--aux_reward_scale', type=float, default=0,
                        help='Scaling of auxiliary rewards')
    parser.add_argument('--aux_reward_lookback', type=int, default=None,
                        help='Lookback period for auxiliary rewards')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch Size for Updates')

    # Training extent parameters
    parser.add_argument('--num_rounds', type=int, default=40,
                        help='Number of round to do training for')
    parser.add_argument('--training_period', type=int, default=20,
                        help='Number of update iterations before evaluation and entropy coef updates')
    parser.add_argument('--num_episodes', type=int, default=1,
                        help='Number of episodes to collect for each world of batch per update')
    parser.add_argument('--parallel_worlds', type=int, default=10,
                        help='Maximum number of parallel worlds - high values increase generalizability, might limit performance in single worlds')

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

    # Seeds for evaluation
    parser.add_argument('--eval_num_seeds', type=int, default=60,
                        help='Number of seeds to be used for evaluation')
    parser.add_argument('--eval_start_seed', type=int, default=2000,
                        help='First seed to be used for evaluation - set such to avoid overlap with seeds used in other places.')

    # Path to preexisting model and extra training initiatives
    parser.add_argument('--baseline_model_path', type=str, default=None,
                        help='Path to existing baseline model (skips baseline model training if provided)')
    parser.add_argument('--perform_league_training', type=int, choices=[0, 1], default=0,
                        help='Indicator, whether league training should be performed  (1/0)')
    parser.add_argument('--add_static_agent', type=int, choices=[0, 1], default=0,
                        help='Indicator, whether Heuristic Agent should be included in agent pool')

    # Network model id
    parser.add_argument('--network_type', type=int, default=24,
                        help='Network Type')

    # Network parametrizations
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout in network, if applicable')
    parser.add_argument('--rnn_type', type=str, default='LSTM',
                        help='Type of RNN to be used')
    parser.add_argument('--rnn_layers', type=int, default=3,
                        help='Number of RNN layers')

    parser.add_argument('--none_agg_type', type=int, default=2,
                        help='Aggregation type for none actions')
    parser.add_argument('--no_action_tokens', type=int, default=0,
                        help='How many query tokens to use, if none_agg_type = 7')
    parser.add_argument('--none_agg_num_heads', type=int, default=3,
                        help='Number of heads in none cross attention, if any')
    parser.add_argument('--no_action_query_context', type=int, choices=[0, 1], default=0,
                        help='Whether context is to be used as query for no_action cross attention')

    parser.add_argument('--num_heads', type=int, default=3,
                        help='Number of heads in self_attention, if any')
    parser.add_argument('--comp_agg_type', type=int, default=4,
                        help='Number of agents in the simulation')
    parser.add_argument('--attention_weights_only', type=int, choices=[0, 1], default=1,
                        help='Indicator, whether attention output is added (1) or the only output (0)')

    parser.add_argument('--add_context', type=int, default=2,
                        help='Whether attention gets added instead of concatenated')
    parser.add_argument('--add_context_comp', type=int, choices=[0, 1], default=0,
                        help='Indicator, whether context modulates competitor embeddings')

    parser.add_argument('--attention_for_critic', type=int, default=2,
                        help='Which type of attention should be passed to the critic, if any')
    parser.add_argument('--num_critic_tokens', type=int, default=4,
                        help='How many query tokens to use, if att_critic_type = 4')
    parser.add_argument('--critic_query_context', type=int, choices=[0, 1], default=0,
                        help='Indicator, whether context is used as query for critic')
    parser.add_argument('--critic_num_heads', type=int, default=3,
                        help='Number of heads in critic cross attention, if any')

    parser.add_argument('--no_act_calib', type=int, default=3,
                        help='Calibration method of no action logit (0 = None)')
    parser.add_argument('--action_calibration', type=int, default=0,
                        help='Calibration method of action logits (0 = None)')

    args = parser.parse_args()
    main(args)




