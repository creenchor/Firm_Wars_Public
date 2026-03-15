"""
Game-related endpoints for the Flask API
Handles game creation, actions, retrieval, and deletion
"""

import json
from flask import request, jsonify, g

from web_api.auth import require_auth
from web_api.api_config import base_params, default_player
import web_api.api_utils as api_utils


def create_game_endpoints(app, db, env_registry, sub_paths):
    """Create game-related endpoints for the Flask app"""

    @app.route('/games', methods=['POST'])
    @require_auth
    def start_game():
        # Load provided JSON
        custom_params = request.get_json()

        warnings = []

        # Use parameters provided by API request when provided - otherwise default
        used_params = {}
        for key, value in base_params.items():
            if custom_params.get(key) is not None:
                used_params[key] = custom_params.get(key)
            else:
                used_params[key] = base_params.get(key)

        # Check if unkown parameters were provided
        for key in custom_params.keys():
            if key not in base_params.keys():
                warnings.append(f"Unknown parameter '{key}' was not used")

        # Initialize world
        full_env = api_utils.initialize_world(
                                 num_countries= used_params['num_countries'],
                                 num_years = used_params['num_years'],
                                 num_agent = used_params['num_agent'],
                                 seed = used_params['seed'],
                                 firmworld_version = used_params['version'],
                                 opponent_type = used_params['opponent_type'],
                                 advisor=used_params['advisor'],
                                 data_dict= used_params['data_dict'])

        # Register env in memory and insert game row
        if env_registry is not None:
            env_registry[full_env['world'].id] = full_env
        
        # Get user_id from authenticated user
        user_id = g.current_user['user_id']
        
        db.db_insert_game(full_env, user_id)

        obs, info = full_env['world'].reset()

        content = api_utils.prepare_game_state(obs, None, info, None, full_env)

        # Persist the initial state
        db.db_insert_state(
            full_env['world'].id,
            full_env['world'].t,
            full_env['world'].sub_round,
            content,
            rewards=None,
            terminations=None,
            truncations=None,
            info={default_player: float(info[default_player])},
            actions=None,
        )

        # Condense warnings and response
        response_package = {'warnings': warnings, 'content': content}

        return jsonify(response_package), 200

    @app.route('/games/<game_id>/action', methods=['POST'])
    @require_auth
    def run_round(game_id):
        input = request.get_json()
        warnings = []

        # Read game id and submitted action
        try:
            country = input['country']
            mode = input['mode']
        except Exception:
            return f"Unknown input data received", 423

        # Check if requesting user owns the game
        game_user_id = db.db_get_game_user_id(game_id)
        if game_user_id != g.current_user['user_id']:
            return jsonify({'error': 'Game does not belong to user'}), 403

        # Check if game is still open
        game_status, successful = db.db_get_game_status(game_id)
        if successful == False:
            return f"Error while resolving game status", 424

        if game_status == 1:
            return f"Error: Game is already over. Use GET to get last game state and results", 425

        # Check if env_registry is specified
        if env_registry is not None:
            full_env = env_registry.get(game_id)
        else:
            full_env = None

        if full_env is None:
            # Attempt reconstruction from DB
            full_env = db.reconstruct_env(game_id)
            if full_env is not None:
                if env_registry is not None:
                    env_registry[game_id] = full_env
            else:
                return f"Unknown or expired game with id {game_id}", 420


        # Process input action
        modes = full_env['world'].entry_mode_index
        if country is not None and mode is not None:
            human_action = modes[mode] * full_env['world'].countries + country
        else:
            # Do nothing action
            human_action = len(modes) * full_env['world'].countries

        # Collect all actions
        actions = {}
        actions[default_player] = human_action

        # Get action for remaining players
        for agent in full_env['world'].agents:
            if agent != default_player:
                # Extract the firms obs for efficiency - keep dict structure for potential usage of featurizer
                sel_obs = {'player': full_env['world'].observations[agent]}

                # Get action
                actions[agent] = api_utils.get_agent_action(sel_obs, full_env['opponents'], full_env['world'].version)

        # Perform step in simulaton
        obs, rewards, terminations, truncations, info = full_env['world'].step(actions)

        # Load previous content for context
        latest = db.db_get_latest_state(game_id)
        if latest is None:
            return f"Cannot find game with id {game_id}", 420

        previous_context = json.loads(latest['state_obs_json'])['obs']['context']

        # Generate new content
        content = api_utils.prepare_game_state(obs, truncations, info, previous_context, full_env)

        db.db_insert_state(
            full_env['world'].id,
            full_env['world'].t,
            full_env['world'].sub_round,
            content,
            rewards=rewards,
            terminations=terminations,
            truncations=truncations,
            info={a: float(v) for a, v in info.items()},
            actions=actions,
        )

        # Condense warnings and response
        response_package = {'warnings': warnings, 'content': content}

        return jsonify(response_package), 200

    @app.route('/games/<game_id>', methods=['GET'])
    @require_auth
    def load_round_response(game_id):
        warnings = []

        # Check if requesting user owns the game
        game_user_id = db.db_get_game_user_id(game_id)
        if game_user_id != g.current_user['user_id']:
            return jsonify({'error': 'Game does not belong to user'}), 403

        latest = db.db_get_latest_state(game_id)
        if latest is None:
            return f"Cannot find game with id {game_id}", 420

        content = json.loads(latest['state_obs_json'])

        # Condense warnings and response
        response_package = {'warnings': warnings, 'content': content}

        return response_package, 200

    @app.route('/games/<game_id>', methods=['DELETE'])
    @require_auth
    def delete_world(game_id):
        # Check if requesting user owns the game
        game_user_id = db.db_get_game_user_id(game_id)
        if game_user_id != g.current_user['user_id']:
            return jsonify({'error': 'Game does not belong to user'}), 403

        # Remove from memory and DB, clean any result artifacts
        try:
            if env_registry is not None:
                env_registry.pop(game_id, None)
            db.db_delete_game(game_id)
            # Optional: remove saved results file
            try:
                saved = sub_paths['results'] / f"{game_id}.dat"
                if saved.exists():
                    saved.unlink()
            except Exception:
                pass
        except Exception:
            return f'Unknown game with id {game_id}', 420

        return f'Game with ID {game_id} successfully deleted', 200

    @app.route('/games', methods=['GET'])
    @require_auth
    def get_worlds():
        # Only return games owned by the current user
        user_id = g.current_user['user_id']
        games = db.db_list_games()
        
        # Filter games by user_id
        user_games = [game for game in games if game.get('user_id') == user_id]
        
        worlds = {}
        for game in user_games:
            worlds[game['id']] = {
                'num_years': game['num_years'],
                'num_countries': game['num_countries'],
                'num_agents': game['num_agents'],
                'agents': [f"firm_{i}" for i in range(game['num_agents'])],
                'current_year': game['current_year'],
                'seed': game['seed'],
                'version': game['version'],
                'advisor': game['advisor'],
                'opponent_type': game['opponent_type'],
                'game_over': bool(game['game_over']),
            }

        return worlds, 200
