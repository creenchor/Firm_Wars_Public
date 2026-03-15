import json
from flask import request, jsonify, g

from web_api.auth import require_auth, require_role

def create_admin_endpoints(app, db):

    @app.route('/admin/experiments/<experiment_id>/tokens', methods=['POST'])
    @require_role('admin')
    def create_guest_tokens(experiment_id):
        """Change user password"""
        data = request.get_json()

        if not data:
            return jsonify({'error': 'No data provided'}), 400

        num_tokens = data.get('num_tokens')
        valid_days = data.get('valid_days', 30)

        if not num_tokens or not experiment_id:
            return jsonify({'error': 'Number of tokens and experiment id are required'}), 400

        new_tokens = db.create_guest_tokens(num_tokens, experiment_id, valid_days)

        if len(new_tokens) == 0:
            return jsonify({'error': 'Failed creating guest tokens'}), 401

        return jsonify({
            'message': 'Guest tokens created successfully',
            'new_tokens': new_tokens,
        }), 200


    # Get all tokens for an experiment ID
    @app.route('/admin/experiments/<experiment_id>/tokens', methods=['GET'])
    @require_role('admin')
    def get_experiment_tokens(experiment_id):
        all_exp_tokens = db.get_guest_tokens(experiment_id)
        if all_exp_tokens is False:
            return f"Cannot find any users for experiment with id {experiment_id}", 420

        return jsonify({'tokens': all_exp_tokens}), 200

    # Get experiments
    @app.route('/admin/experiments', methods=['GET'])
    @require_role('admin')
    def get_experiments():
        all_exp = db.get_experiments()
        if all_exp is False:
            return f"Cannot find any users for experiment with id {all_exp}", 420

        return jsonify({'experiments': all_exp}), 200

    @app.route('/admin/experiments/<experiment_id>/users', methods=['GET'])
    @require_role('admin')
    def get_experiment_users(experiment_id):
        all_exp_users = db.get_experiment_users(experiment_id)
        if all_exp_users is False:
            return f"Cannot find any users for experiment with id {experiment_id}", 420

        return jsonify({'users':all_exp_users}), 200

    @app.route('/admin/experiments/<experiment_id>/games', methods=['GET'])
    @require_role('admin')
    def get_experiment_games(experiment_id):
        all_exp_games = db.get_experiment_games(experiment_id)
        if all_exp_games is False:
            return f"Cannot find any games for experiment with id {experiment_id}", 420

        return jsonify({'games':all_exp_games}), 200