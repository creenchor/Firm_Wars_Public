import os, shutil
import sqlite3
import json
import numpy as np
import bcrypt
import uuid
import secrets
from contextlib import contextmanager

# PostgreSQL support (optional)
try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
    POSTGRES_AVAILABLE = True
except ImportError:
    POSTGRES_AVAILABLE = False

# Use a non-interactive Matplotlib backend to avoid macOS font scanning on server
os.environ.setdefault('MPLBACKEND', 'Agg')
import firm_world
from web_api.api_config import sub_paths as sub_paths

class db_tools():
    def __init__(self, db_path, default_player, db_type=None, db_config=None):
        self.db_path = db_path
        self.default_player = default_player

        # Auto-detect database type if not specified
        if db_type is None:
            db_type = os.environ.get('DB_TYPE', 'sqlite')

        self.db_type = db_type.lower()
        self.db_config = db_config or {}

        # Load PostgreSQL config from environment if not provided
        if self.db_type == 'postgresql' and not self.db_config:
            self.db_config = {
                'host': os.environ.get('DB_HOST', 'localhost'),
                'port': os.environ.get('DB_PORT', '5432'),
                'database': os.environ.get('DB_NAME', 'firm_wars'),
                'user': os.environ.get('DB_USER', 'postgres'),
                'password': os.environ.get('DB_PASSWORD', ''),
            }

        # Validate database type and availability
        if self.db_type == 'postgresql' and not POSTGRES_AVAILABLE:
            raise ImportError("PostgreSQL support requires psycopg2. Install with: pip install psycopg2-binary")

        if self.db_type not in ['sqlite', 'postgresql']:
            raise ValueError(f"Unsupported database type: {self.db_type}")

        self.init_db()

    def _get_placeholder(self):
        """Return the appropriate parameter placeholder for the database type"""
        return '?' if self.db_type == 'sqlite' else '%s'

    def _adapt_sql(self, sql_template, params=None):
        """Adapt SQL for the specific database type"""
        if self.db_type == 'postgresql':
            # Replace SQLite placeholders with PostgreSQL ones
            adapted_sql = sql_template.replace('?', '%s')

            # Handle INSERT OR REPLACE -> INSERT ... ON CONFLICT
            if 'INSERT OR REPLACE' in adapted_sql:
                # This is a simplified conversion - you may need to customize per query
                adapted_sql = adapted_sql.replace('INSERT OR REPLACE', 'INSERT')
                # Note: Full UPSERT logic would need to be handled per-query

            return adapted_sql
        return sql_template

    def _has_column(self, conn, table, column):
        """Check if a table has a specific column (database agnostic)"""
        if self.db_type == 'sqlite':
            cols = conn.execute(f"PRAGMA table_info({table})").fetchall()
            return any(c[1] == column for c in cols)
        else:  # postgresql
            cursor = conn.cursor()
            cursor.execute("""
                SELECT column_name FROM information_schema.columns 
                WHERE table_name = %s AND column_name = %s
            """, (table, column))
            return cursor.fetchone() is not None

    @contextmanager
    def get_db_conn(self):
        """Get database connection with proper configuration for the database type"""
        if self.db_type == 'sqlite':
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            # Enforce foreign keys
            conn.execute('PRAGMA foreign_keys = ON;')
            # Improve durability and concurrency
            try:
                conn.execute('PRAGMA journal_mode = WAL;')
            except Exception:
                pass
            conn.execute('PRAGMA synchronous = NORMAL;')
            conn.execute('PRAGMA busy_timeout = 3000;')
        else:  # postgresql
            conn = psycopg2.connect(**self.db_config)
            conn.cursor_factory = RealDictCursor
            # Set autocommit to False for transaction control
            conn.autocommit = False

        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self):
        with self.get_db_conn() as conn:
            # Define table creation SQL (database agnostic)
            tables_sql = [
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT UNIQUE,
                    password_hash TEXT,
                    role TEXT NOT NULL DEFAULT 'player',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    experiment_info TEXT,
                    GDPR_consent_date TEXT,
                    GDPR_consent_version TEXT                 
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS guests (
                    token_id TEXT PRIMARY KEY,
                    experiment_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expiry_date TEXT NOT NULL,
                    deactivated_at TEXT,
                    active BOOLEAN DEFAULT TRUE,
                    user_id TEXT,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS session_states (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL, 
                    session_state TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS games (
                    id TEXT PRIMARY KEY,
                    version TEXT NOT NULL,
                    num_countries INTEGER NOT NULL,
                    num_years INTEGER NOT NULL,
                    num_agents INTEGER NOT NULL,
                    seed INTEGER NOT NULL,
                    opponent_type TEXT NOT NULL,
                    advisor TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    current_year INTEGER NOT NULL DEFAULT 0,
                    current_sub_round INTEGER NOT NULL DEFAULT 1,
                    game_over INTEGER NOT NULL DEFAULT 0,
                    default_player TEXT NOT NULL,
                    user_id TEXT,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS states (
                    game_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    sub_step INTEGER NOT NULL,
                    state_obs_json TEXT NOT NULL,
                    rewards_json TEXT,
                    terminations_json TEXT,
                    truncations_json TEXT,
                    info_json TEXT,
                    actions_json TEXT, 
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (game_id, step, sub_step),
                    FOREIGN KEY (game_id) REFERENCES games(id) ON DELETE CASCADE
                )
                """
            ]

            # Execute table creation
            if self.db_type == 'sqlite':
                # SQLite can execute all at once
                conn.executescript(';'.join(tables_sql))
            else:
                # PostgreSQL - execute one by one
                cursor = conn.cursor()
                for sql in tables_sql:
                    cursor.execute(sql)

            # Lightweight migrations: add columns if missing
            cursor = conn.cursor() if self.db_type == 'postgresql' else conn

            if not self._has_column(conn, 'games', 'data_dict_json'):
                cursor.execute("ALTER TABLE games ADD COLUMN data_dict_json TEXT")
            if not self._has_column(conn, 'states', 'actions_json'):
                cursor.execute("ALTER TABLE states ADD COLUMN actions_json TEXT")
            if not self._has_column(conn, 'games', 'user_id'):
                cursor.execute("ALTER TABLE games ADD COLUMN user_id TEXT")

            if not self._has_column(conn, 'session_states', 'id'):
                print('Migrated session states table')
                self.migrate_session_states_table(conn)

            # Create default user if it doesn't exist
            try:
                select_sql = self._adapt_sql("SELECT id FROM users WHERE email = ?")
                params = ("admin",)

                if self.db_type == 'sqlite':
                    existing_user = conn.execute(select_sql, params).fetchone()
                else:
                    cursor.execute(select_sql, params)
                    existing_user = cursor.fetchone()
                
                if not existing_user:
                    # Create default user with admin role
                    default_user_id = str(uuid.uuid4())
                    password_hash = bcrypt.hashpw("admin".encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
                    
                    insert_sql = self._adapt_sql("""
                        INSERT INTO users (id, email, password_hash, role, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """)
                    insert_params = (default_user_id, "admin", password_hash, "admin", self._now_iso(), self._now_iso())

                    if self.db_type == 'sqlite':
                        conn.execute(insert_sql, insert_params)
                    else:
                        cursor.execute(insert_sql, insert_params)

                    print("Created default user: admin (admin)")
            except Exception as e:
                print(f"Warning: Could not create default user: {e}")



    def migrate_session_states_table(self, conn):
        """
        Migrates session_states:
          - (user_id, created_at) PK  ->  id INTEGER PRIMARY KEY AUTOINCREMENT
          - adds CHECK(json_valid(...)), created_at_unix (generated), UNIQUE(user_id, created_at)
          - recreates helpful indexes
        """
        sql_create_new = """
        CREATE TABLE session_states (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          user_id TEXT NOT NULL,
          created_at TEXT NOT NULL,
          session_state TEXT NOT NULL,
          FOREIGN KEY (user_id) REFERENCES users(id)
        );
        """

        sql_copy = """
        INSERT INTO session_states (user_id, created_at, session_state)
        SELECT user_id, created_at, session_state
        FROM session_states_old;
        """

        cur = conn.cursor()
        # Temporarily disable FK checks while we reshape the table.
        cur.execute("PRAGMA foreign_keys=OFF;")
        try:
            cur.execute("BEGIN;")
            # 1) Rename old table
            cur.execute("ALTER TABLE session_states RENAME TO session_states_old;")
            # 2) Recreate with new schema
            cur.execute(sql_create_new)
            # 3) Copy data (id auto-generates; created_at_unix is computed)
            cur.execute(sql_copy)
            # 5) Drop old table
            cur.execute("DROP TABLE session_states_old;")
            cur.execute("COMMIT;")
        except Exception as e:
            cur.execute("ROLLBACK;")
            print(e)
            raise
        finally:
            cur.execute("PRAGMA foreign_keys=ON;")

    def _now_iso(self, add_days = 0):
        # Use numpy for consistent ISO-8601 without timezone
        timestamp = np.datetime64('now')

        if add_days > 0:
            timestamp += np.timedelta64(add_days, 'D')

        return timestamp.astype('datetime64[ms]').astype(str)

    def _is_before_expiry(self, stored_str: str):
        """Return True if the current time is before the given timestamp string."""
        now = np.datetime64('now', 'ms')
        stored_ts = np.datetime64(stored_str, 'ms')
        return now < stored_ts

    def db_insert_game(self, env_w_opps, user_id=None):
        env = env_w_opps['world']
        with self.get_db_conn() as conn:
            sql = self._adapt_sql("""
                INSERT INTO games (id, version, num_countries, num_years, num_agents, seed, opponent_type, advisor, created_at, updated_at, current_year, current_sub_round, game_over, default_player, data_dict_json, user_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """)
            params = (
                env.id, env.version, env.countries, env.years, env.num_firms, env.seed,
                env_w_opps['opponents'], env_w_opps['advisor'], self._now_iso(), self._now_iso(), env.t, env.sub_round, 0, self.default_player,
                json.dumps(env.data_dict or {}),
                user_id
            )

            if self.db_type == 'sqlite':
                conn.execute(sql, params)
            else:
                cursor = conn.cursor()
                cursor.execute(sql, params)

    def db_insert_state(self, game_id, step, sub_step, state_obs, rewards, terminations, truncations, info, actions=None):
        with self.get_db_conn() as conn:
            params = (
                game_id,
                int(step),
                int(sub_step),
                json.dumps(state_obs),
                json.dumps(rewards) if rewards is not None else None,
                json.dumps(terminations) if terminations is not None else None,
                json.dumps(truncations) if truncations is not None else None,
                json.dumps(info) if info is not None else None,
                json.dumps(actions) if actions is not None else None,
                self._now_iso(),
            )

            if self.db_type == 'sqlite':
                conn.execute("""
                    INSERT INTO states (game_id, step, sub_step, state_obs_json, rewards_json, terminations_json, truncations_json, info_json, actions_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, params)
            else:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO states (game_id, step, sub_step, state_obs_json, rewards_json, terminations_json, truncations_json, info_json, actions_json, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (game_id, step, sub_step) 
                    DO UPDATE SET 
                        state_obs_json = EXCLUDED.state_obs_json,
                        rewards_json = EXCLUDED.rewards_json,
                        terminations_json = EXCLUDED.terminations_json,
                        truncations_json = EXCLUDED.truncations_json,
                        info_json = EXCLUDED.info_json,
                        actions_json = EXCLUDED.actions_json,
                        created_at = EXCLUDED.created_at
                """, params)

            # Update game status
            update_sql = self._adapt_sql("UPDATE games SET current_year = ?, current_sub_round=?, updated_at = ?, game_over = ? WHERE id = ?")
            update_params = (int(step), int(sub_step), self._now_iso(), 1 if (isinstance(truncations, dict) and truncations.get(self.default_player)) else 0, game_id)

            if self.db_type == 'sqlite':
                conn.execute(update_sql, update_params)
            else:
                cursor.execute(update_sql, update_params)

    def db_get_game(self, game_id):
        with self.get_db_conn() as conn:
            sql = self._adapt_sql("SELECT * FROM games WHERE id = ?")
            params = (game_id,)

            if self.db_type == 'sqlite':
                row = conn.execute(sql, params).fetchone()
            else:
                cursor = conn.cursor()
                cursor.execute(sql, params)
                row = cursor.fetchone()

            return dict(row) if row else None

    def db_get_states_for_game(self, game_id):
        with self.get_db_conn() as conn:
            sql = self._adapt_sql("SELECT * FROM states WHERE game_id = ? ORDER BY step ASC, sub_step ASC")
            params = (game_id,)

            if self.db_type == 'sqlite':
                rows = conn.execute(sql, params).fetchall()
            else:
                cursor = conn.cursor()
                cursor.execute(sql, params)
                rows = cursor.fetchall()

            return [dict(r) for r in rows]

    def reconstruct_env(self, game_id):
        """Rebuild an environment by replaying stored actions from DB."""
        g = self.db_get_game(game_id)
        if not g:
            return None
        version = g['version']
        FirmWorldEnv = firm_world.get_simulation_class(version)
        data_dict = json.loads(g.get('data_dict_json') or '{}')
        env = FirmWorldEnv(
            num_countries=g['num_countries'], num_years=g['num_years'],
            seed=g['seed'], reward_type='PROFIT_RATIO_REWARD', num_firms=g['num_agents'],
            id=game_id, path=str(sub_paths['results']), save_results=True, data_dict=data_dict
        )

        env.reset()
        steps = self.db_get_states_for_game(game_id)
        # Replay all steps with actions
        for st in steps:
            acts_json = st.get('actions_json')
            if acts_json:
                actions = json.loads(acts_json)
                # Step the env forward
                env.step(actions)
        env_w_opps = {
            'world': env,
            'opponents': g['opponent_type'],
            'advisor': g['advisor']
        }
        #
        return env_w_opps

    def db_get_latest_state(self, game_id):
        with self.get_db_conn() as conn:
            sql = self._adapt_sql("SELECT * FROM states WHERE game_id = ? ORDER BY step DESC, sub_step DESC LIMIT 1")
            params = (game_id,)

            if self.db_type == 'sqlite':
                row = conn.execute(sql, params).fetchone()
            else:
                cursor = conn.cursor()
                cursor.execute(sql, params)
                row = cursor.fetchone()

            return dict(row) if row else None

    def db_list_games(self):
        with self.get_db_conn() as conn:
            sql = "SELECT * FROM games ORDER BY updated_at DESC"

            if self.db_type == 'sqlite':
                rows = conn.execute(sql).fetchall()
            else:
                cursor = conn.cursor()
                cursor.execute(sql)
                rows = cursor.fetchall()

            return [dict(r) for r in rows]

    def db_delete_game(self, game_id):
        with self.get_db_conn() as conn:
            sql = self._adapt_sql("DELETE FROM games WHERE id = ?")
            params = (game_id,)

            if self.db_type == 'sqlite':
                conn.execute(sql, params)
            else:
                cursor = conn.cursor()
                cursor.execute(sql, params)

    def db_get_game_status(self, game_id):
        succcessful = False

        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()

                cursor.execute('''
                    SELECT game_over from games WHERE id = ? ORDER BY created_at DESC
                ''', (game_id,))

                result = cursor.fetchone()
                if result is None:
                    game_over = None
                else:
                    game_over = result[0]

                succcessful = True

        except Exception as e:
            print(f"Unexpected error: {e}")
            game_over = None

        return game_over, succcessful

    def db_get_game_user_id(self, game_id):
        """Get the user_id that owns a game"""
        try:
            with self.get_db_conn() as conn:
                sql = self._adapt_sql("SELECT user_id FROM games WHERE id = ?")
                params = (game_id,)

                if self.db_type == 'sqlite':
                    row = conn.execute(sql, params).fetchone()
                else:
                    cursor = conn.cursor()
                    cursor.execute(sql, params)
                    row = cursor.fetchone()

                return row['user_id'] if row else None
        except Exception as e:
            print(f"Error getting game user: {e}")
            return None

    # User management methods
    def create_user(self, email=None, password=None, role='player'):
        """Create a new user with hashed password"""
        if role != 'guest' and (email is None or password is None):
            print(f'E-Mail and Password must be set for non-guest users.')
            return None

        try:
            user_id = str(uuid.uuid4())

            with self.get_db_conn() as conn:
                cursor = conn.cursor() if self.db_type == 'postgresql' else conn

                if password is not None:
                    password_hash = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
                    sql = self._adapt_sql("""
                        INSERT INTO users (id, email, password_hash, role, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """)
                    params = (user_id, email, password_hash, role, self._now_iso(), self._now_iso())
                else:
                    sql = self._adapt_sql("""
                        INSERT INTO users (id, role, created_at, updated_at)
                        VALUES (?, ?, ?, ?)
                    """)
                    params = (user_id, role, self._now_iso(), self._now_iso())

                if self.db_type == 'sqlite':
                    conn.execute(sql, params)
                else:
                    cursor.execute(sql, params)

            return user_id
        except Exception as e:
            # Handle integrity constraint violations (email already exists)
            if self.db_type == 'sqlite' and isinstance(e, sqlite3.IntegrityError):
                return None
            elif self.db_type == 'postgresql' and POSTGRES_AVAILABLE and 'psycopg2' in str(type(e)):
                return None
            else:
                print(f"Error creating user: {e}")
                return None

    def authenticate_user(self, email, password):
        """Authenticate user and return user info if valid"""
        try:
            with self.get_db_conn() as conn:
                sql = self._adapt_sql("SELECT id, email, password_hash, role FROM users WHERE email = ?")
                params = (email,)

                if self.db_type == 'sqlite':
                    row = conn.execute(sql, params).fetchone()
                else:
                    cursor = conn.cursor()
                    cursor.execute(sql, params)
                    row = cursor.fetchone()
                
                if row and bcrypt.checkpw(password.encode('utf-8'), row['password_hash'].encode('utf-8')):
                    return {
                        'id': row['id'],
                        'email': row['email'],
                        'role': row['role']
                    }
                return None
        except Exception as e:
            print(f"Error authenticating user: {e}")
            return None

    def authenticate_guest_user(self, user_id):
        """Authenticate user and return user info if valid"""
        try:
            with self.get_db_conn() as conn:
                sql = self._adapt_sql("SELECT id, role FROM users WHERE id = ?")
                params = (user_id,)

                if self.db_type == 'sqlite':
                    row = conn.execute(sql, params).fetchone()
                else:
                    cursor = conn.cursor()
                    cursor.execute(sql, params)
                    row = cursor.fetchone()

                if row and row['role'] == 'guest':
                    return {
                        'id': row['id'],
                        'email': None,
                        'role': row['role']
                    }
                return None
        except Exception as e:
            print(f"Error authenticating guest user: {e}")
            return None

    def get_user_by_id(self, user_id):
        """Get user by ID"""
        try:
            with self.get_db_conn() as conn:
                sql = self._adapt_sql("SELECT id, email, role, created_at FROM users WHERE id = ?")
                params = (user_id,)

                if self.db_type == 'sqlite':
                    row = conn.execute(sql, params).fetchone()
                else:
                    cursor = conn.cursor()
                    cursor.execute(sql, params)
                    row = cursor.fetchone()

                return dict(row) if row else None
        except Exception as e:
            print(f"Error getting user: {e}")
            return None

    def get_user_by_email(self, email):
        """Get user by email"""
        try:
            with self.get_db_conn() as conn:
                sql = self._adapt_sql("SELECT id, email, role, created_at FROM users WHERE email = ?")
                params = (email,)

                if self.db_type == 'sqlite':
                    row = conn.execute(sql, params).fetchone()
                else:
                    cursor = conn.cursor()
                    cursor.execute(sql, params)
                    row = cursor.fetchone()

                return dict(row) if row else None
        except Exception as e:
            print(f"Error getting user by email: {e}")
            return None

    def update_user_password(self, user_id, new_password):
        """Update user password"""
        try:
            password_hash = bcrypt.hashpw(new_password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
            
            with self.get_db_conn() as conn:
                sql = self._adapt_sql("UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?")
                params = (password_hash, self._now_iso(), user_id)

                if self.db_type == 'sqlite':
                    conn.execute(sql, params)
                else:
                    cursor = conn.cursor()
                    cursor.execute(sql, params)

                return True
        except Exception as e:
            print(f"Error updating password: {e}")
            return False

    def update_user_info(self, user_id, info, replace=False):
        """Update user info"""
        try:
            with self.get_db_conn() as conn:
                target_info = {}
                # If replace is set to False
                if replace == False:

                    # Get current information of user
                    row = conn.execute(
                        "SELECT experiment_info FROM users WHERE id = ?",
                        (user_id,)
                    ).fetchone()

                    # If info exists, combine existing and new info
                    if row is not None:
                        if row[0] is not None:
                            target_info = json.loads(row[0])

                target_info.update(info)

                # Add full new info to table
                conn.execute(
                    "UPDATE users SET experiment_info = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(target_info), self._now_iso(), user_id)
                )
                return True
        except Exception as e:
            print(f"Error updating user info: {e}")
            return False

    def update_GDPR_consent(self, user_id, GDPR_version):
        """Update user GDPR consent"""
        try:
            with self.get_db_conn() as conn:
                conn.execute(
                    "UPDATE users SET GDPR_consent_date = ?, GDPR_consent_version = ?, updated_at = ? WHERE id = ?",
                    (self._now_iso(), GDPR_version, self._now_iso(), user_id)
                )
                return True
        except Exception as e:
            print(f"Error updating user info: {e}")
            return False

    def update_user_email(self, user_id, new_email):
        """Update user GDPR consent"""
        try:
            with self.get_db_conn() as conn:
                conn.execute(
                    "UPDATE users SET email = ?, updated_at = ? WHERE id = ?",
                    (new_email, self._now_iso(), user_id)
                )
                return True
        except Exception as e:
            print(f"Error updating user info: {e}")
            return False


    def create_guest_tokens(self, num_tokens, experiment_id, valid_days=60):
        """Create new guest tokens"""
        token_list = []
        with self.get_db_conn() as conn:
            cursor = conn.cursor() if self.db_type == 'postgresql' else conn

            for i in range(num_tokens):
                try:
                    token_id = str(secrets.token_urlsafe(16))
                    sql = self._adapt_sql("""
                        INSERT INTO guests (token_id, experiment_id, created_at, updated_at, expiry_date, active)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """)
                    params = (token_id, experiment_id, self._now_iso(), self._now_iso(), self._now_iso(valid_days), True)

                    if self.db_type == 'sqlite':
                        conn.execute(sql, params)
                    else:
                        cursor.execute(sql, params)

                    token_list.append(token_id)
                except Exception as e:
                    print(f"Error creating token: {e}")
        return token_list


    def authenticate_guest_token(self, token):
        with self.get_db_conn() as conn:
            # Get token info
            select_sql = self._adapt_sql("SELECT user_id, expiry_date, active FROM guests WHERE token_id = ?")
            select_params = (token,)

            if self.db_type == 'sqlite':
                row = conn.execute(select_sql, select_params).fetchone()
            else:
                cursor = conn.cursor()
                cursor.execute(select_sql, select_params)
                row = cursor.fetchone()

            # Check if token exists and is valid
            valid_token = False
            if row:
                if row['active'] and self._is_before_expiry(stored_str=row['expiry_date']):
                    valid_token = True

            if valid_token:
                if row['user_id'] is None:
                    # If token has no user yet, create new one
                    user_id = self.create_user(role='guest')

                    # Update token entry to reference user_id
                    update_sql = self._adapt_sql("UPDATE guests SET user_id = ?, updated_at=? WHERE token_id = ?")
                    update_params = (user_id, self._now_iso(), token)

                    if self.db_type == 'sqlite':
                        conn.execute(update_sql, update_params)
                    else:
                        cursor.execute(update_sql, update_params)

                else:
                    user_id = row['user_id']
                return user_id
            else:
                return None

    def invalidate_guest_token(self, token):
        """Invalidate guest token"""
        try:
            with self.get_db_conn() as conn:
                conn.execute(
                    "UPDATE guests SET updated_at = ?, deactivated_at = ?, active = False WHERE token_id = ?",
                    (self._now_iso(), self._now_iso(), token)
                )
                return True
        except Exception as e:
            print(f"Error updating password: {e}")
            return False

    def store_state(self, user_id, state):
        try:
            with self.get_db_conn() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO session_states (user_id, created_at, session_state)
                    VALUES (?, ?, ?)
                    """,
                    (
                        user_id,
                        self._now_iso(),
                        json.dumps(state)
                    )
                )
                return True
        except Exception as e:
            print(f"Error storing state: {e}")
            return False

    def get_last_session_state(self, user_id):
        try:
            with self.get_db_conn() as conn:
                row = conn.execute(
                    "SELECT session_state FROM session_states WHERE user_id = ? ORDER BY created_at DESC LIMIT 1",
                    (user_id,)
                ).fetchone()

                if row is None:
                    print(f'No user session found.')
                    return False
                else:
                    parsed_vals = json.loads(row[0])
                    return dict(parsed_vals)
        except Exception as e:
            print(f"Error loading previous session: {e}")
            return False

    def get_experiment_users(self, experiment_id):
        sql = """
            WITH target_users AS (
                SELECT g.user_id, g.token_id, g.active AS token_active
                FROM guests g
                WHERE g.experiment_id = ?
            ),
            session_deltas AS (
                SELECT 
                    ss.user_id,
                    (julianday(MAX(ss.created_at)) - julianday(MIN(ss.created_at))) * 86400 AS experiment_time_seconds,
                    MIN(ss.created_at) AS first_session,
                    MAX(ss.created_at) AS last_session
                FROM session_states ss
                JOIN target_users tu ON tu.user_id = ss.user_id
                GROUP BY ss.user_id
            ),
            play_times AS (
                SELECT
                    ss.user_id,
                    MIN(CASE WHEN json_extract(ss.session_state, '$.page') = 'start_timer'
                             THEN strftime('%s', ss.created_at) END) AS start_ts,
                    MIN(CASE WHEN json_extract(ss.session_state, '$.page') = 'end_timer_run'
                             THEN strftime('%s', ss.created_at) END) AS end_ts
                FROM session_states ss
                JOIN target_users tu ON tu.user_id = ss.user_id
                GROUP BY ss.user_id
            ),
            play_deltas AS (
                SELECT
                    user_id,
                    CASE
                        WHEN start_ts IS NOT NULL AND end_ts IS NOT NULL
                        THEN (end_ts - start_ts)
                        ELSE NULL
                    END AS play_time_seconds
                FROM play_times
            )
            SELECT 
                u.id AS user_id,
                tu.token_id,
                u.email,
                u.experiment_info,
                u.GDPR_consent_date,
                u.GDPR_consent_version,
                tu.token_active,
                sd.experiment_time_seconds,
                pd.play_time_seconds,
                sd.first_session,
                sd.last_session
            FROM users AS u
            JOIN target_users tu
                ON tu.user_id = u.id
            LEFT JOIN session_deltas AS sd
                ON sd.user_id = u.id
            LEFT JOIN play_deltas AS pd
                ON pd.user_id = u.id
        """

        try:
            with self.get_db_conn() as conn:
                rows = conn.execute(
                    sql,
                    (experiment_id,)
                ).fetchall()

                if rows is None:
                    return False
                else:
                    return [dict(r) for r in rows]
        except Exception as e:
            print(f"Error loading games: {e}")
            return False

    def get_experiment_games(self, experiment_id):
        sql = """
                WITH target_games AS (
                    SELECT
                    g.id AS game_id,
                    g.version, g.num_countries, g.num_years, g.num_agents, g.seed,
                    g.opponent_type, g.advisor, g.game_over, g.user_id,
                    gt.active AS token_active
                    FROM games g
                    INNER JOIN users u  ON u.id = g.user_id
                    INNER JOIN guests gt ON gt.user_id = u.id
                    WHERE gt.experiment_id = :experiment_id
                ),
                
                ranked_states AS (
                  SELECT
                    s.*,
                    ROW_NUMBER() OVER (
                      PARTITION BY s.game_id
                      ORDER BY s.step DESC, s.sub_step DESC, s.created_at DESC
                    ) AS rn
                  FROM states AS s
                  INNER JOIN target_games tg ON tg.game_id = s.game_id
                ),
                last_states AS (
                  SELECT *
                  FROM ranked_states
                  WHERE rn = 1
                ),
                per_game_times AS (
                SELECT
                    ss.user_id,
                    json_extract(ss.session_state, '$.game_id') AS game_id,
                    MIN(CASE WHEN json_extract(ss.session_state,'$.page')='main'
                             THEN strftime('%s', ss.created_at) END) AS start_ts,
                    MIN(CASE WHEN json_extract(ss.session_state,'$.page')='results'
                             THEN strftime('%s', ss.created_at) END) AS end_ts
                FROM session_states ss
                JOIN target_games tg
                ON tg.user_id = ss.user_id
                AND json_extract(ss.session_state,'$.game_id') = tg.game_id
                GROUP BY ss.user_id, game_id
                )
                
                SELECT
                  ls.game_id,
                  ls.step,
                  ls.sub_step,
                  ls.state_obs_json,
                  tg.version,
                  tg.num_countries,
                  tg.num_years,
                  tg.num_agents,
                  tg.seed,
                  tg.opponent_type,
                  tg.advisor,
                  tg.game_over,
                  tg.user_id,
                  tg.token_active,
                  CASE
                    WHEN pgt.start_ts IS NOT NULL AND pgt.end_ts IS NOT NULL
                    THEN (pgt.end_ts - pgt.start_ts)
                    ELSE NULL
                  END AS game_time_seconds
                FROM target_games tg
                INNER JOIN last_states ls ON tg.game_id = ls.game_id
                LEFT JOIN per_game_times pgt
                  ON pgt.game_id = ls.game_id AND pgt.user_id = tg.user_id
        """

        try:
            with self.get_db_conn() as conn:
                rows = conn.execute(
                    sql,
                    (experiment_id,)
                ).fetchall()

                if rows is None:
                    return False
                else:
                    result_dict = [dict(r) for r in rows]
                    for r in result_dict:
                        state_obs = json.loads(r['state_obs_json'])

                        r['wealth'] = state_obs['wealth']
                        r['wealth_share'] = state_obs['wealth_share']
                        r['performance'] = state_obs['performance']
                        r['advisor_performance'] = state_obs['advisor_performance']

                        r.pop('state_obs_json')

                    return result_dict
        except Exception as e:
            print(f"Error loading games: {e}")
            return False

    def get_experiments(self):
        sql = """
            SELECT
            experiment_id,
            COUNT(*) AS num_tokens,
            SUM(CASE WHEN active = 1 THEN 1 ELSE 0 END) AS num_active_tokens,
            SUM(CASE WHEN active = 0 THEN 1 ELSE 0 END) AS num_inactive_tokens,
            SUM(CASE WHEN user_id IS NOT NULL THEN 1 ELSE 0 END) AS num_tokens_with_user,
            SUM(CASE WHEN user_id IS NULL THEN 1 ELSE 0 END) AS num_tokens_without_user,
            MIN(expiry_date) AS min_expiry_date,
            MAX(expiry_date) AS max_expiry_date
            FROM guests
            GROUP BY experiment_id
        """

        try:
            with self.get_db_conn() as conn:
                rows = conn.execute(
                    sql
                ).fetchall()

                if rows is None:
                    return False
                else:
                    result_dict = [dict(r) for r in rows]

                    return result_dict
        except Exception as e:
            print(f"Error loading games: {e}")
            return False

    def get_guest_tokens(self, experiment_id):
        sql = """
            SELECT
                token_id,
                created_at AS created_date,
                expiry_date,
                deactivated_at AS deactivate_date,
                active,
                CASE 
                    WHEN user_id IS NOT NULL THEN 1 
                    ELSE 0 
                END AS has_user
            FROM guests
            WHERE experiment_id = ?
        """

        try:
            with self.get_db_conn() as conn:
                rows = conn.execute(
                    sql,
                    (experiment_id,)
                ).fetchall()

                if rows is None:
                    return False
                else:
                    result_dict = [dict(r) for r in rows]

                    return result_dict
        except Exception as e:
            print(f"Error loading games: {e}")
            return False