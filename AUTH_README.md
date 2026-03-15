# Authentication System Documentation

## Overview

This Flask API now includes a JWT-based authentication system with the following features:

- User registration with email and password
- Role-based access control (player/admin)
- JWT tokens for stateless authentication
- Long-running sessions (7 days by default)
- Password management
- Game ownership and access control

## Default User

A default admin user is automatically created when the database is initialized:

- **Email**: `admin`
- **Password**: `admin`
- **Role**: `admin`

You can use these credentials to login immediately after setting up the system.

## User Model

Users have the following properties:
- `id`: Unique UUID identifier
- `email`: Email address (unique)
- `password_hash`: Bcrypt-hashed password
- `role`: Either "player" or "admin"
- `created_at`: Account creation timestamp
- `updated_at`: Last modification timestamp

## Authentication Endpoints

### Register a New User
```http
POST /auth/register
Content-Type: application/json

{
    "email": "user@example.com",
    "password": "securepassword123",
    "role": "player"  // optional, defaults to "player"
}
```

**Response (201 Created):**
```json
{
    "message": "User registered successfully",
    "token": "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9...",
    "user": {
        "id": "550e8400-e29b-41d4-a716-446655440000",
        "email": "user@example.com",
        "role": "player"
    }
}
```

### Login
```http
POST /auth/login
Content-Type: application/json

{
    "email": "user@example.com",
    "password": "securepassword123"
}
```

**Response (200 OK):**
```json
{
    "message": "Login successful",
    "token": "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9...",
    "user": {
        "id": "550e8400-e29b-41d4-a716-446655440000",
        "email": "user@example.com",
        "role": "player"
    }
}
```

### Get Current User Info
```http
GET /auth/me
Authorization: Bearer eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9...
```

**Response (200 OK):**
```json
{
    "user": {
        "id": "550e8400-e29b-41d4-a716-446655440000",
        "email": "user@example.com",
        "role": "player",
        "created_at": "2025-08-19T10:30:00.000"
    }
}
```

### Change Password
```http
POST /auth/change-password
Authorization: Bearer eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9...
Content-Type: application/json

{
    "current_password": "oldpassword",
    "new_password": "newpassword123"
}
```

## Protected Endpoints

All game-related endpoints now require authentication:

- `POST /games` - Create a new game
- `GET /games` - List user's games
- `GET /games/{game_id}` - Get game state
- `POST /games/{game_id}/action` - Submit game action
- `DELETE /games/{game_id}` - Delete game

### Using Protected Endpoints

Include the JWT token in the Authorization header:

```http
Authorization: Bearer eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9...
```

### Game Ownership

- Users can only access games they created
- Attempts to access other users' games return 403 Forbidden
- Admin users (future enhancement) could access all games

## Configuration

### Environment Variables

- `JWT_SECRET`: Secret key for signing JWT tokens (default: 'change-this-secret-key-in-production')
- `JWT_EXPIRATION_HOURS`: Token expiration time in hours (default: 168 = 7 days)

### Security Considerations

1. **Change the JWT secret** in production by setting the `JWT_SECRET` environment variable
2. **Use HTTPS** in production to protect tokens in transit
3. **Token storage**: Clients should store tokens securely (e.g., httpOnly cookies for web apps)
4. **Password requirements**: Consider implementing password strength requirements
5. **Rate limiting**: Consider adding rate limiting for authentication endpoints

## Error Responses

### Authentication Errors

**401 Unauthorized:**
```json
{
    "error": "Missing authentication token"
}
```

**401 Unauthorized:**
```json
{
    "error": "Invalid or expired token"
}
```

**403 Forbidden:**
```json
{
    "error": "Game does not belong to user"
}
```

### Registration Errors

**400 Bad Request:**
```json
{
    "error": "Email and password are required"
}
```

**409 Conflict:**
```json
{
    "error": "Email already exists"
}
```

## Client Integration Example

### JavaScript/Node.js
```javascript
const API_BASE = 'http://localhost:5055';

class GameClient {
    constructor() {
        this.token = localStorage.getItem('auth_token');
    }

    async login(email, password) {
        const response = await fetch(`${API_BASE}/auth/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email, password })
        });
        
        if (response.ok) {
            const data = await response.json();
            this.token = data.token;
            localStorage.setItem('auth_token', this.token);
            return data.user;
        }
        throw new Error('Login failed');
    }

    async getGames() {
        const response = await fetch(`${API_BASE}/games`, {
            headers: { 'Authorization': `Bearer ${this.token}` }
        });
        
        if (response.ok) {
            return await response.json();
        }
        throw new Error('Failed to fetch games');
    }

    async createGame(gameParams) {
        const response = await fetch(`${API_BASE}/games`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${this.token}`
            },
            body: JSON.stringify(gameParams)
        });
        
        if (response.ok) {
            return await response.json();
        }
        throw new Error('Failed to create game');
    }
}
```

### Python Requests
```python
import requests

class GameClient:
    def __init__(self, base_url='http://localhost:5055'):
        self.base_url = base_url
        self.token = None

    def login(self, email, password):
        response = requests.post(f'{self.base_url}/auth/login', json={
            'email': email,
            'password': password
        })
        
        if response.status_code == 200:
            data = response.json()
            self.token = data['token']
            return data['user']
        else:
            raise Exception(f'Login failed: {response.text}')

    def get_games(self):
        headers = {'Authorization': f'Bearer {self.token}'}
        response = requests.get(f'{self.base_url}/games', headers=headers)
        
        if response.status_code == 200:
            return response.json()
        else:
            raise Exception(f'Failed to get games: {response.text}')

    def create_game(self, game_params):
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.token}'
        }
        response = requests.post(f'{self.base_url}/games', 
                               json=game_params, headers=headers)
        
        if response.status_code == 200:
            return response.json()
        else:
            raise Exception(f'Failed to create game: {response.text}')
```

## Migration Notes

### Full Migration Complete

The system has fully migrated from the legacy Streamlit session system to JWT-based authentication:
- Legacy Streamlit endpoints (`/st_sessions/*`) have been removed
- The `st_sessions` table has been dropped from the database
- Game creation now only uses `user_id` from JWT tokens
- All authentication is now handled through JWT tokens

### Database Migration

The authentication system automatically creates the necessary database tables and columns:
- `users` table for user accounts
- `user_id` column added to `games` table
- Existing games are not affected

## Testing

Use the provided `test_auth.py` script to test the authentication system:

```bash
# Start the Flask server
python web_root.py

# In another terminal, run the test
python test_auth.py
```
