import os
import uuid

# Use a non-interactive Matplotlib backend to avoid macOS font scanning on server
os.environ.setdefault('MPLBACKEND', 'Agg')
import firm_world
import torch

import rl_utils.selfplay_utils as selfplay_utils
from rl_utils.selfplay_utils import play_full_game
import strategies.heuristic_agent as heuristic_agents
from rl_utils.ppo_cnn_agent import CNNAgent_Spatial_Strat_CompExp as CNNAgent_CompExp


from web_api.api_config import sub_paths as sub_paths
from web_api.api_config import AI_model_paths as AI_model_paths
from web_api.api_config import default_player as default_player
from pathlib import Path


def _load_ai_or_rb(version: str, rel_model_path: Path):
    """Try to load a pretrained AI model; fall back to rules-based if unavailable."""
    try:
        model_path = os.path.join(Path(__file__).resolve().parent.parent, rel_model_path)
        state = torch.load(model_path, map_location='cpu')
        return CNNAgent_CompExp.from_dict(state)
    except Exception as e:
        print(f"[web_root] AI model load failed for {version} at '{rel_model_path}': {e}. Falling back to Rules-Based agent.")
        return heuristic_agents.get_heuristic_agent_class(version)()

# Set up standard players against which human players can play or that can act as advisors
standard_players = {
    'TCT': {
        'AI': _load_ai_or_rb('TCT', AI_model_paths['TCT']),
        'RB': heuristic_agents.get_heuristic_agent_class('TCT')()
    },
    'ROT': {
        'AI': _load_ai_or_rb('ROT', AI_model_paths['ROT']),
        'RB': heuristic_agents.get_heuristic_agent_class('ROT')()
    }
}

def initialize_world(
                     firmworld_version,
                     num_countries,
                     num_years,
                     num_agent,
                     seed,
                     opponent_type,
                     advisor,
                     data_dict):

    # Get correct class
    FirmWorldEnv = firm_world.get_simulation_class(firmworld_version)

    new_env_id = str(uuid.uuid4())

    # Create env
    new_env = FirmWorldEnv(
        num_countries=num_countries, num_years=num_years,
        seed=seed, reward_type='PROFIT_RATIO_REWARD', num_firms=num_agent,
        id= new_env_id,
        path=str(sub_paths['results']), save_results=True, data_dict= data_dict
    )

    env_w_opps = {
        'world': new_env,
        'opponents': opponent_type,
        'advisor': advisor
    }

    return env_w_opps



# Create easily readable obs for player
def prepare_obs(player_obs, modes, previous_context):

    # Clean up countries by naming variables using lookup
    country_obs = player_obs['observation']

    inv_lookup = {value: key for key, value in country_obs['lookup'].items()}
    countries = {
        country_index: {inv_lookup[row_idx]: country_obs['data'][row_idx, country_index] for row_idx in range(country_obs['data'].shape[0])}
        for country_index in range(country_obs['data'].shape[1])
    }

    # Clean context
    context_clean = {}
    for key, value in player_obs['context'].items():
        context_clean[key] = float(value)

    # Create interpretable action mask
    action_mask = {}
    num_countries = len(countries)

    # For each country check whether the respective entry mode is activated in the action mask
    for country in countries.keys():
        action_mask[country] = {mode: int(player_obs['action_mask'][mode_index * num_countries + country])
                                for mode, mode_index in modes.items()}

    # Prepare playlist
    playhist = prepare_playhist(player_obs, modes)

    clean_player_obs = {
        'countries': countries,
        'action_mask': action_mask,
        'context': context_clean,
        'previous_context': previous_context,
        'playhist': playhist
    }

    return clean_player_obs

def prepare_playhist(player_obs, modes):
    # Clean up countries by naming variables using lookup
    inv_modes = {value: key for key, value in modes.items()}

    play_hist = player_obs['play_hist']
    inv_lookup = {value: key for key, value in play_hist['lookup'].items()}

    comp_actions = {}

    if 'curr_sub_round' in player_obs['context'].keys():
        start_index = 2
        max_index = player_obs['context']['curr_year'] * player_obs['context']['num_sub_rounds'] + (player_obs['context']['curr_sub_round'] - 1) + 1
    else:
        start_index = 1
        max_index = player_obs['context']['curr_year'] + 1

    for competitor in play_hist['data'].keys():
        comp_actions[competitor] = {}
        for index in range(start_index, max_index):
            comp_actions[competitor][index] = {}

            if 'curr_sub_round' in player_obs['context'].keys():
                comp_actions[competitor][index]['year'] = (index) // player_obs['context']['num_sub_rounds']
                comp_actions[competitor][index]['subround'] = (index) % player_obs['context']['num_sub_rounds'] + 1
            else:
                comp_actions[competitor][index]['year'] = index


            if play_hist['data'][competitor]['country_choice'][index] != -10000:
                chosen_country = int(play_hist['data'][competitor]['country_choice'][index])
                chosen_mode = int(play_hist['data'][competitor]['mode_choice'][index])

                comp_actions[competitor][index]['country_id'] = chosen_country
                comp_actions[competitor][index]['mode'] = inv_modes[chosen_mode]

                country_attributes = play_hist['data'][competitor]['observation'][index, :, chosen_country]

                for row_idx in range(country_attributes.shape[0]):
                    comp_actions[competitor][index][inv_lookup[row_idx]] = float(country_attributes[row_idx])
            else:
                comp_actions[competitor][index]['country_id'] = None
                comp_actions[competitor][index]['mode'] = 'No Expansion'

                for country_attribute in play_hist['lookup'].keys():
                    comp_actions[competitor][index][country_attribute] = None

    return comp_actions

# Calculate wealth share
def calculate_wealth_share(wealths):
    global_wealth = 0
    for share in wealths.values():
        global_wealth += share

    player_share = float(wealths[default_player] / global_wealth)

    return player_share

def get_agent_action(obs, agent_type, sim_version):
    agent_model = standard_players[sim_version][agent_type]

    if agent_model.agent_type == 'static':
        sel_obs = obs['player']

        action = int(agent_model.get_action(
            sel_obs['observation'], sel_obs['context'], sel_obs['competitors'],
            sel_obs['play_hist'],
            action_mask=sel_obs['action_mask']))
    elif agent_model.agent_type == 'RL':
        featurizer = selfplay_utils.get_featurizer(sim_version)
        next_obs, next_competitors, next_playhist, action_mask, context = featurizer.batchify_obs(obs, 'cpu')

        action = int(agent_model.get_action(
            next_obs['player'], context['player'], next_competitors['player'], next_playhist['player'],
            action_mask=action_mask['player'], inference=True))
    else:
        action = None

    return action

def convert_action(action, modes, num_countries):
    country = action % num_countries
    mode = action // num_countries
    reversed_modes = {index: mode for mode, index in modes.items()}

    if int(mode) == len(modes):
        country = "N/A"
        mapped_mode = 'No Expansion'
    else:
        country = str(int(country))
        mapped_mode = reversed_modes[int(mode)]

    advisor_rec = {'country': country, 'mode': mapped_mode}

    return advisor_rec

def get_advisor_action(full_env, obs):
    # Extract the firms obs for efficiency - keep dict structure for potential usage of featurizer
    sel_obs = {'player': obs[default_player]}

    advisor_action = get_agent_action(sel_obs, full_env['advisor'], full_env['world'].version)

    advisor_rec = convert_action(advisor_action, full_env['world'].entry_mode_index, full_env['world'].countries)

    return advisor_rec

def prepare_game_state(obs, truncations, info, previous_context, full_env):
    clean_player_obs = prepare_obs(obs[default_player], full_env['world'].entry_mode_index, previous_context)

    wealth_share = calculate_wealth_share(info)

    player_performance_benchmark = None
    player_performance_advisor = None
    advisor_rec = None

    # Check if game over
    game_over = False
    # If truncations exist (not starting round)
    if truncations:
        # If truncations are set to true
        if truncations[default_player]:
            game_over = True

    # If game is over evaluate performance
    if game_over:
        agents = {}
        agents[default_player] = standard_players[full_env['world'].version]['RB']
        for agent in full_env['world'].agents:
            if agent != default_player:
                agents[agent] = standard_players[full_env['world'].version][full_env['opponents']]

        cumu_profits, cumu_rewards, _ = play_full_game(full_env['world'], agents, device='cpu')

        player_performance_benchmark = float(info[default_player] / cumu_profits[default_player])

        if full_env['advisor'] == 'RB':
            player_performance_advisor = player_performance_benchmark

        # If Advisor is set to AI, additionally calculate performance compared to AI
        elif full_env['advisor'] == 'AI':
            agents[default_player] = standard_players[full_env['world'].version]['AI']
            cumu_profits, cumu_rewards, _ = play_full_game(full_env['world'], agents, device='cpu')

            player_performance_advisor = float(info[default_player] / cumu_profits[default_player])
    else:
        # If game is not over get advisor action if needed
        if full_env['advisor'] is not None:
            advisor_rec = get_advisor_action(full_env, obs)

    content = {'id': full_env['world'].id,
              'obs': clean_player_obs,
              'advisor': full_env['advisor'],
              'advisor_action': advisor_rec,
              'game_over': game_over,
              'wealth': float(info[default_player]),
              'wealth_share': wealth_share,
              'performance': player_performance_benchmark,
              'advisor_performance': player_performance_advisor
                                                          }

    return content
