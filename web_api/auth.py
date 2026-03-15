"""
Authentication module for the Flask API
Handles JWT token generation, validation, and authentication decorators
"""

import os
import functools
from datetime import datetime, timedelta

import jwt
from flask import request, jsonify, g
import re


# JWT Configuration
JWT_SECRET = os.getenv('JWT_SECRET', 'change-this-secret-key-in-production')
JWT_ALGORITHM = 'HS256'
JWT_EXPIRATION_HOURS = 168  # 7 days for long sessions


def generate_token(user_id, email, role):
    """Generate JWT token for authenticated user"""
    payload = {
        'user_id': user_id,
        'email': email,
        'role': role,
        'exp': datetime.utcnow() + timedelta(hours=JWT_EXPIRATION_HOURS),
        'iat': datetime.utcnow()
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def verify_token(token):
    """Verify JWT token and return payload"""
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None


def require_auth(f):
    """Decorator to require valid JWT token"""
    @functools.wraps(f)
    def decorated_function(*args, **kwargs):
        token = None
        
        # Check for token in Authorization header
        auth_header = request.headers.get('Authorization')
        if auth_header:
            try:
                token = auth_header.split(' ')[1]  # Bearer <token>
            except IndexError:
                return jsonify({'error': 'Invalid authorization header format'}), 401
        
        if not token:
            return jsonify({'error': 'Missing authentication token'}), 401
        
        payload = verify_token(token)
        if not payload:
            return jsonify({'error': 'Invalid or expired token'}), 401
        
        g.current_user = payload
        return f(*args, **kwargs)
    
    return decorated_function


def require_role(role):
    """Decorator to require specific role"""
    def decorator(f):
        @functools.wraps(f)
        @require_auth
        def decorated_function(*args, **kwargs):
            user_role = g.current_user.get('role', 'player')
            
            if role == 'admin' and user_role != 'admin':
                return jsonify({'error': 'Admin access required'}), 403
            
            return f(*args, **kwargs)
        return decorated_function
    return decorator


def create_auth_endpoints(app, db):
    """Create authentication endpoints for the Flask app"""
    
    # Allowed email domains
    ALLOWED_DOMAINS = ['wu.ac.at']

    @app.route('/auth/register', methods=['POST'])
    def register():
        """Register a new user"""
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        email = data.get('email')
        password = data.get('password')
        role = 'player'  # Default to player role
        
        if not email or not password:
            return jsonify({'error': 'Email and password are required'}), 400

        # Validate email format
        email_format_regex = r'^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$'
        if not re.match(email_format_regex, email):
            return jsonify({'error': 'Invalid email format.'}), 400

        # Validate email domain
        domain = email.split('@')[-1]
        if domain not in ALLOWED_DOMAINS:
            return jsonify({'error': f'Invalid email domain. Allowed domains: {", ".join(ALLOWED_DOMAINS)}'}), 400
        
        # Validate role
        if role not in ['player', 'admin']:
            return jsonify({'error': 'Invalid role. Must be "player" or "admin"'}), 400
        
        # Create user
        user_id = db.create_user(email, password, role)
        
        if not user_id:
            return jsonify({'error': 'Email already exists'}), 409
        
        # Generate token
        token = generate_token(user_id, email, role)
        
        return jsonify({
            'message': 'User registered successfully',
            'token': token,
            'user': {
                'id': user_id,
                'email': email,
                'role': role
            }
        }), 201

    @app.route('/auth/login', methods=['POST'])
    def login():
        """Login user and return JWT token"""
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        email = data.get('email')
        password = data.get('password')
        
        if not email or not password:
            return jsonify({'error': 'Email and password are required'}), 400
        
        # Authenticate user
        user = db.authenticate_user(email, password)
        
        if not user:
            return jsonify({'error': 'Invalid email or password'}), 401
        
        # Generate token
        token = generate_token(user['id'], user['email'], user['role'])
        
        return jsonify({
            'message': 'Login successful',
            'token': token,
            'user': {
                'id': user['id'],
                'email': user['email'],
                'role': user['role']
            }
        }), 200

    @app.route('/auth/guest', methods=['POST'])
    def guest_login():
        """Login user and return JWT token"""
        data = request.get_json()

        if not data:
            return jsonify({'error': 'No data provided'}), 400

        guest_token = data.get('guest_token')
        if not guest_token:
            return jsonify({'error': 'No token provided'}), 401

        user_id = db.authenticate_guest_token(guest_token)
        if not user_id:
            return jsonify({'error': 'Invalid token'}), 401

        # Authenticate user
        user = db.authenticate_guest_user(user_id)

        if not user:
            return jsonify({'error': 'Invalid user id'}), 401

        # Generate token
        token = generate_token(user['id'], user['email'], user['role'])

        return jsonify({
            'message': 'Login successful',
            'token': token,
            'user': {
                'id': user['id'],
                'email': user['email'],
                'role': user['role']
            }
        }), 200

    @app.route('/auth/me', methods=['GET'])
    @require_auth
    def get_current_user():
        """Get current user info"""
        user = db.get_user_by_id(g.current_user['user_id'])
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        return jsonify({
            'user': {
                'id': user['id'],
                'email': user['email'],
                'role': user['role'],
                'created_at': user['created_at']
            }
        }), 200

    @app.route('/auth/change-password', methods=['POST'])
    @require_auth
    def change_password():
        """Change user password"""
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        current_password = data.get('current_password')
        new_password = data.get('new_password')
        
        if not current_password or not new_password:
            return jsonify({'error': 'Current password and new password are required'}), 400
        
        # Verify current password
        user = db.authenticate_user(g.current_user['email'], current_password)
        if not user:
            return jsonify({'error': 'Current password is incorrect'}), 401
        
        # Update password
        success = db.update_user_password(g.current_user['user_id'], new_password)
        
        if success:
            return jsonify({'message': 'Password updated successfully'}), 200
        else:
            return jsonify({'error': 'Failed to update password'}), 500

    @app.route('/auth/update_info', methods=['POST'])
    @require_auth
    def update_info():
        """Update user information"""
        data = request.get_json()

        if not data:
            return jsonify({'error': 'No data provided'}), 400

        user_info = data.get('user_info')
        user_id = g.current_user['user_id']

        if not user_info:
            return jsonify({'error': 'No user info provided'}), 400

        # Update password
        success = db.update_user_info(user_id, user_info)

        if success:
            return jsonify({'message': 'User info stored successfully'}), 200
        else:
            return jsonify({'error': 'Failed to store user info'}), 500

    @app.route('/auth/update_email', methods=['POST'])
    @require_auth
    def update_email():
        """Change user password"""
        data = request.get_json()

        if not data:
            return jsonify({'error': 'No data provided'}), 400

        new_email = data.get('email')
        user_id = g.current_user['user_id']

        if not new_email:
            return jsonify({'error': 'No email provided'}), 400

        # Update password
        success = db.update_user_email(user_id, new_email)

        if success:
            return jsonify({'message': 'Updated email successfully'}), 200
        else:
            return jsonify({'error': 'Failed to update email'}), 500


    @app.route('/auth/update_consent', methods=['POST'])
    @require_auth
    def update_consent():
        """Change user password"""
        data = request.get_json()

        if not data:
            return jsonify({'error': 'No data provided'}), 400

        consent_v = data.get('consent_version')
        user_id = g.current_user['user_id']

        if not consent_v:
            return jsonify({'error': 'No consent version provided'}), 400

        # Update password
        success = db.update_GDPR_consent(user_id, consent_v)

        if success:
            return jsonify({'message': 'GDPR consent updated successfully'}), 200
        else:
            return jsonify({'error': 'Failed to update GDPR consent'}), 500

    @app.route('/session', methods=['POST'])
    @require_auth
    def log_session():
        """Change user password"""
        data = request.get_json()

        if not data:
            return jsonify({'error': 'No data provided'}), 400

        session_state = data.get('session_state')

        user_id = g.current_user['user_id']

        if not session_state:
            return jsonify({'error': 'No session state provided'}), 400

        # Update session state
        success = db.store_state(user_id, session_state)

        if success:
            return jsonify({'message': 'Session state logged successfully'}), 200
        else:
            return jsonify({'error': 'Failed to log session state'}), 500

    @app.route('/session', methods=['GET'])
    @require_auth
    def retrieve_session_state():
        # Check if requesting user owns the game
        user_id = g.current_user['user_id']

        latest = db.get_last_session_state(user_id)
        if latest is False:
            return f"No previous session state", 420

        return latest, 200

    @app.route('/auth/guest/invalidate', methods=['POST'])
    @require_auth
    def invalidate_token():
        """Update user information"""
        data = request.get_json()

        if not data:
            return jsonify({'error': 'No data provided'}), 400

        token = data.get('token')
        user_id = g.current_user['user_id']

        if not token:
            return jsonify({'error': 'No token provided'}), 400

        # Check token ownership
        token_owner = db.authenticate_guest_token(token)

        if token_owner is None:
            return jsonify({'error': 'Token owner could not be validated'}), 400

        if token_owner != user_id:
            return jsonify({'error': 'Token does not belong to user'}), 400

        success = db.invalidate_guest_token(token)

        if success:
            return jsonify({'message': 'Token deactivated successfully'}), 200
        else:
            return jsonify({'error': 'Failed to deactivate token'}), 500