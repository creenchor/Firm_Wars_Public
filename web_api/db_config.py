"""
Database Configuration Helper

This module provides utilities for configuring database connections
for both SQLite (development) and PostgreSQL (production).
"""

import os
from web_api.api_db_tools import db_tools

def create_db_tools(default_player="player_0"):
    """
    Create a db_tools instance configured for the current environment.
    
    Environment variables:
    - DB_TYPE: 'sqlite' or 'postgresql' (default: 'sqlite')
    - DB_PATH: Path to SQLite database file (for SQLite)
    - DB_HOST: PostgreSQL host (for PostgreSQL)
    - DB_PORT: PostgreSQL port (for PostgreSQL) 
    - DB_NAME: PostgreSQL database name (for PostgreSQL)
    - DB_USER: PostgreSQL username (for PostgreSQL)
    - DB_PASSWORD: PostgreSQL password (for PostgreSQL)
    
    Args:
        default_player: Default player identifier
        
    Returns:
        db_tools: Configured database tools instance
    """
    db_type = os.environ.get('DB_TYPE', 'sqlite').lower()
    
    if db_type == 'sqlite':
        # Use SQLite for development
        db_path = os.environ.get('DB_PATH', 'game_database.db')
        return db_tools(db_path=db_path, default_player=default_player, db_type='sqlite')
    
    elif db_type == 'postgresql':
        # Use PostgreSQL for production
        db_config = {
            'host': os.environ.get('DB_HOST', 'localhost'),
            'port': int(os.environ.get('DB_PORT', 5432)),
            'database': os.environ.get('DB_NAME', 'firm_wars'),
            'user': os.environ.get('DB_USER', 'postgres'),
            'password': os.environ.get('DB_PASSWORD', ''),
        }
        
        # Alternative: use DATABASE_URL if provided
        database_url = os.environ.get('DATABASE_URL')
        if database_url:
            # Parse DATABASE_URL format: postgresql://user:password@host:port/database
            import urllib.parse
            parsed = urllib.parse.urlparse(database_url)
            db_config = {
                'host': parsed.hostname,
                'port': parsed.port or 5432,
                'database': parsed.path[1:],  # Remove leading slash
                'user': parsed.username,
                'password': parsed.password,
            }
        
        return db_tools(db_path=None, default_player=default_player, 
                       db_type='postgresql', db_config=db_config)
    
    else:
        raise ValueError(f"Unsupported database type: {db_type}")

def get_connection_info():
    """
    Get current database connection information for debugging.
    
    Returns:
        dict: Connection information (without sensitive data)
    """
    db_type = os.environ.get('DB_TYPE', 'sqlite').lower()
    
    if db_type == 'sqlite':
        return {
            'type': 'sqlite',
            'path': os.environ.get('DB_PATH', 'game_database.db')
        }
    elif db_type == 'postgresql':
        return {
            'type': 'postgresql',
            'host': os.environ.get('DB_HOST', 'localhost'),
            'port': os.environ.get('DB_PORT', '5432'),
            'database': os.environ.get('DB_NAME', 'firm_wars'),
            'user': os.environ.get('DB_USER', 'postgres'),
            # Never return password in info
        }
    else:
        return {'type': 'unknown'}