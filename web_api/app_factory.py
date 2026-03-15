"""
Flask application initialization utilities
"""

import os
import torch
from flask import Flask
from flask_cors import CORS

from web_api.api_db_tools import db_tools
from web_api.api_config import sub_paths, default_player
from web_api.auth import create_auth_endpoints
from web_api.admin import create_admin_endpoints
from web_api.game_endpoints import create_game_endpoints


def setup_environment():
    """Setup environment variables and torch settings"""
    # Use a non-interactive Matplotlib backend to avoid macOS font scanning on server
    os.environ.setdefault('MPLBACKEND', 'Agg')
    
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"


def create_directories():
    """Create necessary directories if they don't exist"""
    os.makedirs(sub_paths['world'], exist_ok=True)
    os.makedirs(sub_paths['obs'], exist_ok=True)
    os.makedirs(sub_paths['results'], exist_ok=True)


def initialize_app():
    """Initialize Flask app with all endpoints and dependencies"""
    # Setup environment
    setup_environment()
    
    # Create directories
    create_directories()
    
    # Simple in-memory registry to hold live envs between requests
    #env_registry = {}
    env_registry = None # Do not use on Pythonanywhere due to asynch issue with multiple workers

    # Create db access class
    db = db_tools(sub_paths['db'], default_player)
    
    # Create Flask app
    app = Flask(__name__)
    
    # Enable CORS
    CORS(app)
    
    # Create authentication endpoints
    create_auth_endpoints(app, db)

    # Create admin endpoints
    create_admin_endpoints(app, db)
    
    # Create game endpoints
    create_game_endpoints(app, db, env_registry, sub_paths)
    
    # Add connection test endpoint
    @app.route('/connection_test', methods=['GET'])
    def connection_test():
        return 'Connection Successful', 200
    
    return app
