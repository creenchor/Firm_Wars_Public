import argparse
import time
import sys
import os

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.append(str(REPO_ROOT))


from utils.utils import DualLogger, FileLogger
from filelock import FileLock

import firm_world
import strategies.heuristic_agent as heuristic_agents
from strategies.LLM_agent import LLM_agent

import rl_utils.selfplay_utils as selfplay_utils

from datetime import datetime
import pandas as pd
import json

from web_gui.st_config import deep_dive_questions, agreement_mapping, confidence_mapping



def main(args):
    path = args.base_path

    full_path = f"{path}"
    game_results_csv = f'{full_path}/game_results.csv'
    modeliter_results_csv = f'{full_path}/modeliter_results.csv'

    with FileLock(full_path + ".lock"):
        if not os.path.exists(full_path):
            os.makedirs(full_path)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sys.stdout = DualLogger(f"{full_path}/log_{timestamp}_.txt")

    for key, value in vars(args).items():
        print(f"{key}: {value}")
    print('')


    main_agent_id = 'firm_0'
    base_seed = args.base_seed

    models = args.models
    iterations = args.iterations

    games_schedule = [{'version': 'TCT', 'num_countries': 40, 'num_years': 10, 'num_agents': 3,
                       'seed': 1008, 'advisor': None, 'opponent_type': 'RB'
                       },
                      {'version': 'TCT', 'num_countries': 80, 'num_years': 10, 'num_agents': 3,
                       'seed': 1002, 'advisor': None, 'opponent_type': 'RB'
                       },
                      {'version': 'ROT', 'num_countries': 40, 'num_years': 10, 'num_agents': 3,
                       'seed': 1038, 'advisor': None, 'opponent_type': 'RB'
                       },
                      {'version': 'ROT', 'num_countries': 80, 'num_years': 10, 'num_agents': 3,
                       'seed': 1044, 'advisor': None, 'opponent_type': 'RB'
                       }
                      ]

    #games_schedule = [games_schedule[3]]
    #games_schedule = []


    for model in models:
        for iteration in range(args.start_offset, args.start_offset + iterations):
            modeliter_play_time = 0
            modeliter_in_tokens = 0
            modeliter_out_tokens = 0

            seed = base_seed + iteration


            modeliter_path = f'{full_path}/{model}/{seed}'
            safe_modeliter_path = modeliter_path.replace(':', '_')
            os.makedirs(safe_modeliter_path, exist_ok=True)

            main_agent = LLM_agent(model=model,
                                   num_context=25000,
                                   temperature=0.3, seed=seed,
                                   retain_memory=True, verbose=True,
                                   logging_path=safe_modeliter_path)

            # Check if previous memory exists and set for agent if so
            memory_path = f'{safe_modeliter_path}/memory.json'
            if os.path.isfile(memory_path):
                with open(memory_path, "r") as f:
                    memory = json.load(f)
                    main_agent.memory = memory

            # Go through games schedule
            for game in games_schedule:
                # Check if game exists already (e.g., from a previous crash)
                exists = False
                if os.path.isfile(game_results_csv):
                    game_list = pd.read_csv(game_results_csv)
                    game_check = {'model': model, 'model_seed': seed,
                               'version': game['version'], 'num_agents': game['num_agents'], 'num_years': game['num_years'], 'num_countries': game['num_countries'], 'seed': game['seed']}
                    mask = (game_list[list(game_check)] == pd.Series(game_check)).all(axis=1)

                    exists = mask.any()

                    if exists:
                        matched_rows = game_list[mask]
                        modeliter_play_time += matched_rows.iloc[0]['game_time_seconds']
                        modeliter_in_tokens += matched_rows.iloc[0]['total_in_tokens']
                        modeliter_out_tokens += matched_rows.iloc[0]['total_out_tokens']

                if not exists:
                    game_start_time = time.time()

                    game_path = f'{safe_modeliter_path}/{game["version"]}-{game["num_years"]}-{game["num_countries"]}-{game["seed"]}'
                    safe_game_path = game_path.replace(':', '_')
                    os.makedirs(safe_game_path, exist_ok=True)

                    main_agent.logging_path = safe_game_path

                    main_agent.write_text(f'Starting Game...')
                    main_agent.write_text(f'version: {game["version"]}')
                    main_agent.write_text(f'num_years: {game["num_years"]}')
                    main_agent.write_text(f'num_countries: {game["num_countries"]}')
                    main_agent.write_text(f'seed: {game["seed"]}')

                    readable_start_time = datetime.fromtimestamp(game_start_time)
                    main_agent.write_text(f'Start Time: {readable_start_time.strftime("%Y-%m-%d %H:%M:%S")}')

                    # Get correct classes/functions, depending on FirmWorld version
                    version = game['version']

                    # Get correct class/ function versions
                    FirmWorldEnv = firm_world.get_simulation_class(version)
                    Heuristic_Agent = heuristic_agents.get_heuristic_agent_class(version)


                    # Create agent list
                    agents = {}
                    for agent_num in range(game['num_agents']):
                        agent_name = f'firm_{agent_num}'

                        if agent_name == main_agent_id:
                            agents[agent_name] = main_agent
                        else:
                            agents[agent_name] = Heuristic_Agent()

                    # Create Env
                    game_env = FirmWorldEnv(num_countries = game['num_countries'],
                                            num_years = game['num_years'],
                                            num_firms = game['num_agents'],
                                            seed = game['seed'],
                                            path=safe_game_path, save_results=True)


                    results_dict_full = selfplay_utils.evaluate(game_env, agents, main_agent_id, 'cpu')

                    # Calculate game performance
                    performance = results_dict_full['final_wealths'][f"{main_agent_id}-baseline"] / results_dict_full['final_wealths'][f"{main_agent_id}-benchmark"]

                    # Append performance information to agent memory
                    main_agent.memory[game_env.id].append(f'Performance of game: {performance*100:.2f}%')

                    # Calculate count of invalid action for tracking and reset between games
                    invalid_action_share = main_agent.invalid_action_counter / main_agent.action_counter
                    main_agent.reset_action_counters()

                    # Get Token Usage of game
                    total_in_tokens = main_agent.in_token_counter[game_env.id]
                    total_out_tokens = main_agent.out_token_counter[game_env.id]

                    modeliter_in_tokens += total_in_tokens
                    modeliter_out_tokens += total_out_tokens

                    # Store the memory as JSON
                    with open(memory_path, "w") as f:
                        json.dump(main_agent.memory, f)

                    # Print results
                    print(f'Invalid action share: {invalid_action_share*100:.2f}%')
                    print(f'Performance: {performance*100:.2f}%')

                    game_end_time = time.time()
                    play_time = game_end_time - game_start_time
                    modeliter_play_time += play_time

                    print(f'Play took {play_time:.2f}(s)')

                    game_result_dict = {'model': model, 'model_seed': seed,
                                   'version': version, 'num_agents': game['num_agents'], 'num_years': game['num_years'], 'num_countries': game['num_countries'], 'seed': game['seed'],
                                   'game_time_seconds': play_time,
                                   'total_in_tokens': total_in_tokens,
                                   'total_out_tokens': total_out_tokens,
                                   'invalid_action_share': invalid_action_share,
                                   'performance': performance,
                                    'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S")
                                        }

                    result_df = pd.DataFrame([game_result_dict])

                    with FileLock(game_results_csv + ".lock"):
                        if not os.path.isfile(game_results_csv):
                            # File doesn't exist → create it with header
                            result_df.to_csv(game_results_csv, index=False)
                        else:
                            # File exists → append without header
                            result_df.to_csv(game_results_csv, mode="a", header=False, index=False)

            # Check if row exists already (e.g., when rerunning after previous crash)
            exists = False
            if os.path.isfile(modeliter_results_csv):
                # Check if row exists already:
                game_list = pd.read_csv(modeliter_results_csv)
                game_check = {'model': model, 'model_seed': seed}
                mask = (game_list[list(game_check)] == pd.Series(game_check)).all(axis=1)
                exists = mask.any()

            if not exists:
                # Answer control questions
                answers = {}
                for page, question_list in deep_dive_questions.items():
                    for question in question_list:
                        if question['scale'] == 'agreement':
                            scale = agreement_mapping
                        elif question['scale'] == 'confidence':
                            scale = confidence_mapping
                        else:
                            scale = None

                        # Try multiple times in case of parsing issues
                        for attempt in range(3):
                            try:
                                response = main_agent.answer_question(question['q'], scale)
                                value = int(response)
                            except Exception as e:
                                value = None

                        main_agent.write_text(f'{question['q']}: {value}')
                        answers[question['id']] = value

                # Log final results
                modeliter_result_dict = {'model': model, 'model_seed': seed,
                                         'play_time_seconds': modeliter_play_time,
                                         'total_in_tokens': modeliter_in_tokens,
                                         'total_out_tokens': modeliter_out_tokens,
                                         'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S"),
                                         **answers}

                result_df = pd.DataFrame([modeliter_result_dict])

                with FileLock(modeliter_results_csv + ".lock"):
                    if not os.path.isfile(modeliter_results_csv):
                        # File doesn't exist → create it with header
                        result_df.to_csv(modeliter_results_csv, index=False)
                    else:
                        # Append without header
                        result_df.to_csv(modeliter_results_csv, mode="a", header=False, index=False)

        sys.stdout.close_logger()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Experimental Setup for LLM performance in simulation.')
    parser.add_argument('--base_path', type=str, default='test/LLM_Experiment_v8',
                        help='Base Path for Output')
    parser.add_argument('--models', nargs="+", type=str, default=['qwen3-max-2025-09-23'], # 'llama3:8b' , 'qwen3:8b', gemini-2.5-pro, gpt-5, 'deepseek-v3.1:671b-cloud', 'claude-haiku-4-5-20251001'
                        help='List of models to test')
    parser.add_argument('--iterations', type=int, default=2,
                        help='Number of iterations to perform per model')
    parser.add_argument('--start_offset', type=int, default=4,
                        help='Starting offset from base_seed.')
    parser.add_argument('--base_seed', type=int, default=1000000,
                        help='Base seed for model seeding. Iterations count from base seed.')
    args = parser.parse_args()

    main(args)

