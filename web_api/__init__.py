"""
Web API package for the Firm Wars Flask application.

This package contains modular components for the Flask web API:
- auth: Authentication and authorization utilities
- api_config: Configuration settings and constants
- api_db_tools: Database access and management
- api_utils: General API utility functions
- app_factory: Flask application initialization
- game_endpoints: Game-related API endpoints
- session_endpoints: Session management endpoints
"""

from .app_factory import initialize_app

__version__ = '1.0.0'
__all__ = ['initialize_app']
