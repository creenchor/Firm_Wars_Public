import os
import argparse
import sys

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.append(str(REPO_ROOT))

import torch

import yaml
import time

# Choose desired versions to be used
from utils.utils import DualLogger, FileLogger

import rl_utils.selfplay_utils as selfplay_utils

from rl_utils.ppo_cnn_agent import CNNAgent_Spatial_Strat_CompExp as CNNAgent
from rl_utils.mcts_sl_loop import MCTS_SL_Loop



def main(args):
    test_hyperparams(args, DualLogger)

def test_hyperparams(args, logger_class = FileLogger):
    start_time = time.time()

    # Specify output path
    full_path = f"{args.path}"

    if not os.path.exists(full_path):
        os.makedirs(full_path)

    # Inititate file logger
    if logger_class is not None:
        sys.stdout = logger_class(f"{full_path}/log.txt", timeout=1)

    print('Training with following parameter settings:')
    for key, value in vars(args).items():
        print(f"{key}: {value}")
    print('')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model if specified, otherwise create model based on arg specifications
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
        action_calibration=args.action_calibration,
        embed_dim=args.embed_dim, comp_embed_dim=args.comp_embed_dim, context_processor_layers=args.context_processor_layers,
        country_processor_layers=args.country_processor_layers,
        no_action_actor_layers=args.no_action_actor_layers, actor_layers=args.actor_layers,
        critic_layers=args.critic_layers, pre_comp_layers=args.pre_comp_layers, comp_layers=args.comp_layers,
        comp_num_heads = args.comp_num_heads, num_comp_attn_layers = args.num_comp_attn_layers,
        num_actor_attn_layers = args.num_actor_attn_layers, num_critic_attn_layers = args.num_critic_attn_layers,
        actor_dropout=args.actor_dropout,
        critic_dropout=args.critic_dropout,
        actor_dropout_first_only=bool(args.actor_dropout_first_only),
        critic_dropout_first_only=bool(args.critic_dropout_first_only),
    ).to(device)

    with open('../Configs/MCTS_config.yaml', 'r') as stream:
        MCTS_configs = yaml.safe_load(stream)

    MCTS_configs['hyperparameters']['lr_alpha'] = args.learning_rate
    MCTS_configs['hyperparameters']['iterations']= 5000
    MCTS_configs['hyperparameters']['vf_coef'] = 1

    # Create trainer instance for MCTS
    MCTS_trainer = MCTS_SL_Loop(model=agent_specs,
                                MCTS_config=MCTS_configs['MCTS_settings'],
                                FirmWorldVersion=args.firmworld_version,
                                use_cuda=True,
                                model_output_path=args.path,
                                **MCTS_configs['hyperparameters']
                                )

    # Train model
    rollouts = torch.load(args.trajectory_path, map_location='cpu')
    MCTS_trainer.perform_optim(rollouts, MCTS_trainer.agent)

    # Save model
    #torch.save(MCTS_trainer.agent.to_dict(), f"{full_path}/model.pt")


    end_time = time.time()

    print(f'Play took {end_time - start_time:.2f}(s)')

    if logger_class is not None:
        sys.stdout.close_logger()



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train RL vs. Fixed Policy for FirmWorldEnv')

    # Target path and simulation version to be played
    parser.add_argument('--path', type=str, default='test/hyper_search_dummy',
                        help='Path to Save')
    parser.add_argument('--trajectory_path', type=str, default='test/MCTS_Test_250921/rollouts_0.pt',
                        help='Path to trajectories used in training')
    parser.add_argument('--firmworld_version', type=str, default='TCT',
                        help='Firmworld Version to use')

    parser.add_argument('--learning_rate', type=float, default=0.0001,
                        help='Learning Rate')

    # Network model id
    parser.add_argument('--network_type', type=int, default=28,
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

    parser.add_argument('--num_heads', type=int, default=2,
                        help='Number of heads in self_attention, if any')
    parser.add_argument('--comp_agg_type', type=int, default=4,
                        help='Number of agents in the simulation')
    parser.add_argument('--attention_weights_only', type=int, choices=[0, 1], default=0,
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
    parser.add_argument('--critic_num_heads', type=int, default=4,
                        help='Number of heads in critic cross attention, if any')

    parser.add_argument('--no_act_calib', type=int, default=3,
                        help='Calibration method of no action logit (0 = None)')
    parser.add_argument('--action_calibration', type=int, default=0,
                        help='Calibration method of action logits (0 = None)')

    # Network dimensionality
    parser.add_argument('--embed_dim', type=int, default=512,
                        help='TBD')
    parser.add_argument('--comp_embed_dim', type=int, default=384,
                        help='TBD')
    parser.add_argument('--context_processor_layers', type=int, default=2,
                        help='TBD')
    parser.add_argument('--country_processor_layers', type=int, default=2,
                        help='TBD')
    parser.add_argument('--no_action_actor_layers', type=int, default=4,
                        help='TBD')
    parser.add_argument('--actor_layers', type=int, default=3,
                        help='TBD')
    parser.add_argument('--critic_layers', type=int, default=3,
                        help='TBD')
    parser.add_argument('--pre_comp_layers', type=int, default=1,
                        help='TBD')
    parser.add_argument('--comp_layers', type=int, default=2,
                        help='TBD')
    parser.add_argument('--comp_num_heads', type=int, default=1,
                        help='TBD')
    parser.add_argument('--num_comp_attn_layers', type=int, default=1,
                        help='TBD')
    parser.add_argument('--num_actor_attn_layers', type=int, default=2,
                        help='TBD')
    parser.add_argument('--num_critic_attn_layers', type=int, default=2,
                        help='TBD')
    parser.add_argument('--actor_dropout', type=float, default=0.0,
                        help='TBD')
    parser.add_argument('--critic_dropout', type=float, default=0.0,
                        help='TBD')
    parser.add_argument('--actor_dropout_first_only', type=int, default=1,
                        help='TBD')
    parser.add_argument('--critic_dropout_first_only', type=int, default=1,
                        help='TBD')

    args = parser.parse_args()
    main(args)



