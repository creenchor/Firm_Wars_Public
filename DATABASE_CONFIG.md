# Database Configuration Guide

This project supports both SQLite3 (for development) and PostgreSQL (for production). The database type is automatically detected based on environment variables.

## Quick Start

### Development (SQLite)
No configuration needed - SQLite is the default:

```bash
# Will use SQLite automatically
python your_application.py
```

### Production (PostgreSQL)
Set environment variables:

```bash
export DB_TYPE=postgresql
export DB_HOST=localhost
export DB_NAME=firm_wars
export DB_USER=postgres
export DB_PASSWORD=your_password
python your_application.py
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DB_TYPE` | `sqlite` | Database type: `sqlite` or `postgresql` |
| `DB_PATH` | `game_database.db` | SQLite database file path |
| `DB_HOST` | `localhost` | PostgreSQL host |
| `DB_PORT` | `5432` | PostgreSQL port |
| `DB_NAME` | `firm_wars` | PostgreSQL database name |
| `DB_USER` | `postgres` | PostgreSQL username |
| `DB_PASSWORD` | | PostgreSQL password |
| `DATABASE_URL` | | Full PostgreSQL URL (alternative to individual vars) |

## Setup Instructions

### SQLite Setup (Development)
```bash
# Copy example environment file
cp .env.example .env

# Edit .env to set DB_TYPE=sqlite (or leave default)
# Run your application - database will be created automatically
python your_application.py
```

### PostgreSQL Setup (Production)

#### 1. Install PostgreSQL
```bash
# Ubuntu/Debian
sudo apt-get install postgresql postgresql-contrib

# macOS
brew install postgresql

# Or use Docker
docker run --name firm-wars-postgres -e POSTGRES_PASSWORD=your_password -d postgres
```

#### 2. Create Database
```bash
sudo -u postgres createdb firm_wars
```

#### 3. Configure Environment
```bash
# Copy and edit environment file
cp .env.example .env

# Edit .env:
DB_TYPE=postgresql
DB_HOST=localhost
DB_PORT=5432
DB_NAME=firm_wars
DB_USER=postgres
DB_PASSWORD=your_password
```

#### 4. Install Python Dependencies
```bash
pip install psycopg2-binary
```

#### 5. Run Database Setup
```bash
python migrate_db.py setup
```

## Migration

### Migrating from SQLite to PostgreSQL

Use the migration script to transfer data:

```bash
python migrate_db.py migrate \
  --sqlite-path ./game_database.db \
  --pg-config '{"host":"localhost","port":5432,"database":"firm_wars","user":"postgres","password":"your_password"}'
```

## Docker Deployment

### Using Docker Compose
Create `docker-compose.yml`:

```yaml
version: '3.8'
services:
  app:
    build: .
    environment:
      - DB_TYPE=postgresql
      - DB_HOST=db
      - DB_NAME=firm_wars
      - DB_USER=postgres
      - DB_PASSWORD=secure_password
    depends_on:
      - db
    
  db:
    image: postgres:13
    environment:
      - POSTGRES_DB=firm_wars
      - POSTGRES_USER=postgres
      - POSTGRES_PASSWORD=secure_password
    volumes:
      - postgres_data:/var/lib/postgresql/data

volumes:
  postgres_data:
```

## Production Deployment

### Heroku
```bash
# Add PostgreSQL addon
heroku addons:create heroku-postgresql:hobby-dev

# Set environment variable
heroku config:set DB_TYPE=postgresql

# Heroku automatically provides DATABASE_URL
```

### AWS RDS
```bash
# Set environment variables
export DB_TYPE=postgresql
export DB_HOST=your-rds-endpoint.amazonaws.com
export DB_NAME=firm_wars
export DB_USER=postgres
export DB_PASSWORD=your_secure_password
```

## Code Usage

### Basic Usage
```python
from web_api.db_config import create_db_tools

# Create database tools (automatically configured from environment)
db = create_db_tools()

# Use database methods
games = db.db_list_games()
```

### Advanced Usage
```python
from web_api.api_db_tools import db_tools

# Manual configuration
db = db_tools(
    db_path="custom.db",  # For SQLite
    default_player="player_0",
    db_type="postgresql",
    db_config={
        "host": "localhost",
        "port": 5432,
        "database": "firm_wars",
        "user": "postgres",
        "password": "password"
    }
)
```

## Troubleshooting

### Common Issues

1. **`ImportError: No module named 'psycopg2'`**
   ```bash
   pip install psycopg2-binary
   ```

2. **PostgreSQL connection refused**
   - Check if PostgreSQL is running: `sudo systemctl status postgresql`
   - Verify connection parameters in environment variables

3. **Permission denied for database**
   - Ensure the user has proper permissions:
     ```sql
     GRANT ALL PRIVILEGES ON DATABASE firm_wars TO postgres;
     ```

4. **SQLite database locked**
   - Check for long-running transactions
   - Ensure proper connection closing in application code

### Performance Considerations

- **SQLite**: Good for development, testing, and small deployments
- **PostgreSQL**: Better for production with multiple concurrent users
- Use connection pooling for high-traffic applications
- Consider read replicas for read-heavy workloads

## Security

### PostgreSQL Security
- Use strong passwords
- Limit network access with `pg_hba.conf`
- Use SSL connections in production:
  ```python
  db_config = {
      "sslmode": "require",
      # ... other config
  }
  ```

### Environment Variables
- Never commit `.env` files with real credentials
- Use secrets management in production (AWS Secrets Manager, etc.)
- Rotate database passwords regularly