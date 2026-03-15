import streamlit as st
from streamlit.components.v1 import html

import pandas as pd

import json
import requests
import re
from pathlib import Path
import web_gui.st_config as web_gui_config

# --- Authentication Functions ---
def login_user(email, password):
    """Login user with email and password, store JWT token"""
    request_data = {'email': email, 'password': password}
    headers = {'Content-Type': 'application/json'}
    
    response = requests.post(
        web_gui_config.url + 'auth/login', 
        data=json.dumps(request_data), 
        headers=headers,
        verify=web_gui_config.activate_ssl
    )
    
    if response.ok:
        result = response.json()
        # Store the JWT token and user info in session state
        st.session_state.jwt_token = result['token']
        st.session_state.user_info = result['user']
        st.session_state.authenticated = True
        return True, None
    else:
        if response.status_code == 401:
            return False, "Invalid email or password"
        else:
            return False, f"Login failed: {response.text}"

def login_guest(token):
    """Login user with guest token, store JWT token"""
    request_data = {'guest_token': token}
    headers = {'Content-Type': 'application/json'}

    response = requests.post(
        web_gui_config.url + 'auth/guest',
        data=json.dumps(request_data),
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        result = response.json()
        # Store the JWT token and user info in session state
        st.session_state.jwt_token = result['token']
        st.session_state.user_info = result['user']
        st.session_state.authenticated = True
        st.session_state.guest_token = token
        return True, None
    else:
        if response.status_code == 401:
            return False, "Invalid token"
        else:
            return False, f"Login failed: {response.text}"

def register_user(email, password, role='player'):
    """Register new user"""
    request_data = {'email': email, 'password': password, 'role': role}
    headers = {'Content-Type': 'application/json'}
    
    response = requests.post(
        web_gui_config.url + 'auth/register', 
        data=json.dumps(request_data), 
        headers=headers,
        verify=web_gui_config.activate_ssl
    )
    
    if response.ok:
        result = response.json()
        # Store the JWT token and user info in session state
        st.session_state.jwt_token = result['token']
        st.session_state.user_info = result['user']
        st.session_state.authenticated = True
        return True, None
    else:
        if response.status_code == 409:
            return False, "Email already exists"
        else:
            return False, f"Registration failed: {response.text}"

def logout_user():
    """Clear authentication state"""
    if 'jwt_token' in st.session_state:
        del st.session_state.jwt_token
    if 'user_info' in st.session_state:
        del st.session_state.user_info
    if 'authenticated' in st.session_state:
        del st.session_state.authenticated

def get_auth_headers():
    """Get headers with JWT token for authenticated requests"""
    headers = {'Content-Type': 'application/json'}
    if 'jwt_token' in st.session_state:
        headers['Authorization'] = f'Bearer {st.session_state.jwt_token}'
    return headers

def is_authenticated():
    """Check if user is authenticated"""
    return st.session_state.get('authenticated', False) and 'jwt_token' in st.session_state

def log_state():
    """Store current session state for logging and later return"""

    if not is_authenticated():
        st.error("Please login first")
        return 401

    # Store page from session state
    session_state_logging = {
        'page': st.session_state.page
    }

    if 'start_time' in st.session_state:
        session_state_logging['start_time'] = st.session_state.start_time

    if 'game_id' in st.session_state:
        session_state_logging['game_id'] = st.session_state.game_id

    request = json.dumps({'session_state': session_state_logging})
    headers = get_auth_headers()

    response = requests.post(
        web_gui_config.url + 'session',
        data=request,
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        return True, None
    else:
        return False, f"Error pushing session state: {response.text}"

def get_session_state():
    """Get latest session state if available"""

    if not is_authenticated():
        st.error("Please login first")
        return 401

    headers = get_auth_headers()

    response = requests.get(
        web_gui_config.url + 'session',
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        result = response.json()

        # If user left off in game, reroute to game overview: Replace game pages with game overview and remove game_id if present
        result['page'] = result['page'] if result['page'] not in ['main', 'results'] else 'user_games'
        result.pop('game_id', None)

        for key, value in result.items():
            st.session_state[key] = value

        return True, None
    else:
        return False, f"Error getting session state: {response.text}"

def store_user_info(user_info):
    """Store current session state for logging and later return"""

    if not is_authenticated():
        st.error("Please login first")
        return 401

    request = json.dumps({'user_info': user_info})
    headers = get_auth_headers()

    response = requests.post(
        web_gui_config.url + 'auth/update_info',
        data=request,
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        return True, None
    else:
        return False, f"Error storing user info: {response.text}"

def store_user_consent(consent_version):
    """Store current session state for logging and later return"""

    if not is_authenticated():
        st.error("Please login first")
        return 401

    request = json.dumps({'consent_version': consent_version})
    headers = get_auth_headers()

    response = requests.post(
        web_gui_config.url + 'auth/update_consent',
        data=request,
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        return True, None
    else:
        return False, f"Error storing user info: {response.text}"

def update_user_email(email):
    """Store current session state for logging and later return"""

    if not is_authenticated():
        st.error("Please login first")
        return 401

    request = json.dumps({'email': email})
    headers = get_auth_headers()

    response = requests.post(
        web_gui_config.url + 'auth/update_email',
        data=request,
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        return True, None
    else:
        return False, f"Error storing user info: {response.text}"

def invalidate_guest_token(token):
    """Invalidate guest token"""

    if not is_authenticated():
        st.error("Please login first")
        return 401

    request = json.dumps({'token': token})
    headers = get_auth_headers()

    response = requests.post(
        web_gui_config.url + '/auth/guest/invalidate',
        data=request,
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        return True, None
    else:
        return False, f"Error invalidating guest token: {response.text}"



# --- Admin Functions ---
def create_guest_tokens(num_tokens, experiment_id, valid_days=30):
    """Login user with guest token, store JWT token"""
    request = {'num_tokens': num_tokens, 'valid_days': valid_days}

    request_json = json.dumps(request)
    headers = get_auth_headers()

    response = requests.post(
        web_gui_config.url + f'/admin/experiments/{experiment_id}/tokens',
        data=request_json,
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        result = response.json()

        new_tokens = result['new_tokens']

        return True, new_tokens
    else:
        return False, f"Login failed: {response.text}"

def get_all_experiments():
    """Get all users for an experiment id"""
    headers = get_auth_headers()

    response = requests.get(
        web_gui_config.url + f'admin/experiments',
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        result = response.json()

        experiments = result['experiments']

        return True, experiments
    else:
        return False, f"Fetching experiments failed: {response.text}"

def get_experiment_tokens(experiment_id):
    """Get all users for an experiment id"""
    headers = get_auth_headers()

    response = requests.get(
        web_gui_config.url + f'admin/experiments/{experiment_id}/tokens',
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        result = response.json()

        tokens = result['tokens']

        return True, tokens
    else:
        return False, f"Fetching tokens failed: {response.text}"

def get_experiment_users(experiment_id):
    """Get all users for an experiment id"""
    headers = get_auth_headers()

    response = requests.get(
        web_gui_config.url + f'admin/experiments/{experiment_id}/users',
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        result = response.json()

        users = result['users']

        return True, users
    else:
        return False, f"Fetching users failed: {response.text}"

def get_experiment_games(experiment_id):
    """Get all users for an experiment id"""
    headers = get_auth_headers()

    response = requests.get(
        web_gui_config.url + f'admin/experiments/{experiment_id}/games',
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        result = response.json()

        games = result['games']

        return True, games
    else:
        return False, f"Fetching games failed: {response.text}"


# --- Content Functions ---
def clean_countries_gen(country_data):
    result_data = country_data.copy()

    for row_id in country_data.keys():
        # Replace commitment values with implied mode
        if 'commitment' in country_data[row_id].keys() and country_data[row_id]['commitment'] is not None:
            if country_data[row_id]['commitment'] == 1:
                presence_mode = 'WOS'
            elif country_data[row_id]['commitment'] == 0.5:
                presence_mode = 'JV'
            else:
                presence_mode = None

            country_data[row_id]['presence_mode'] = presence_mode
            del country_data[row_id]['commitment']

        # Scale percentage values by 100
        for column in web_gui_config.percent_columns:
            if column in country_data[row_id].keys() and country_data[row_id][column] is not None:
                country_data[row_id][column] *= 100

        # Replace competitor presence info
        if 'competitor_presence' in country_data[row_id].keys() and country_data[row_id]['competitor_presence'] is not None:
            country_data[row_id]['competitor_presence'] = 'Yes' if country_data[row_id]['competitor_presence'] > 0 else 'No'

        # Show available local partners as percentage
        if 'curr_avail_partn_count' in country_data[row_id].keys() and country_data[row_id]['curr_avail_partn_count'] is not None:
            country_data[row_id]['curr_avail_partn_count'] = country_data[row_id]['curr_avail_partn_count'] / country_data[row_id]['ori_avail_partn_count']  * 100

    return result_data

def prepare_country_data(country_data, action_mask):
    for country_id in country_data.keys():
        # Replace binary flags with icons
        for mode, flag in action_mask[country_id].items():
            country_data[country_id][f'{mode}_allowed'] = "✅" if flag == 1 else "❌"

    data_clean = pd.DataFrame(country_data).transpose().reset_index().rename(columns={'index': 'country_id'})

    # Sort values by id
    data_clean['id_numeric'] = data_clean['country_id'].astype(int)
    data_clean.sort_values(by=['id_numeric'], inplace=True)
    data_clean.drop(columns=['id_numeric'], inplace=True)

    return data_clean

def prepare_playhist_data(country_data):

    data_clean = pd.DataFrame(country_data).transpose().reset_index(drop=True)

    return data_clean

def process_game_state(game_state):
    obs = game_state['content']['obs']

    st.session_state.df = prepare_country_data(clean_countries_gen(obs['countries']), obs['action_mask'])
    st.session_state.action_mask = obs['action_mask']

    # Track changes of variables
    if obs['previous_context'] is None:
        st.session_state.delta = {key: 0 for key in obs['context'].keys()}
    else:
        st.session_state.delta = {key: obs['context'][key] - obs['previous_context'][key]  for key in
                                  obs['context'].keys()}

    st.session_state.context = obs['context']

    st.session_state.playhist = {player: prepare_playhist_data(clean_countries_gen(obs['playhist'][player])) for player
                                 in obs['playhist'].keys()}
    st.session_state.comp_mapping = {f'Competitor {int(key[5])}': key for key in obs['playhist'].keys()}

    st.session_state.game_over = game_state['content']['game_over']

    st.session_state.advisor = game_state['content']['advisor']
    st.session_state.advisor_action = game_state['content']['advisor_action']

    # Store performance metrics
    st.session_state.wealth = game_state['content']['wealth']
    st.session_state.wealth_share = game_state['content']['wealth_share']
    st.session_state.performance = game_state['content']['performance']


def start_game(parameters=None):
    if not is_authenticated():
        st.error("Please login first")
        return 401
        
    if parameters is None:
        input_dict = {}
    else:
        input_dict = parameters

    # Remove session_id logic since we're using JWT now
    # The user_id will be automatically extracted from the JWT token on the server

    ### Create request
    request = json.dumps(input_dict)
    headers = get_auth_headers()
    
    response = requests.post(
        web_gui_config.url + 'games', 
        data=request, 
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        results = (response.json())

        game_id = results['content']['id']
        st.session_state.game_id = game_id
        st.session_state.modes = list(results['content']['obs']['action_mask']['0'].keys())
        st.session_state.modes.append('No Expansion')

        process_game_state(results)

        warnings = results['warnings']
    else:
        print(response.status_code)
        print(response.text)

    return response.status_code

def submit_action(country_choice, mode_choice):
    if not is_authenticated():
        st.error("Please login first")
        return 401
        
    # Submit action to API
    request = {'country': country_choice, 'mode': mode_choice}

    # Remove session_id logic since we're using JWT now
    request_json = json.dumps(request)
    headers = get_auth_headers()
    
    response = requests.post(
        web_gui_config.url + f'games/{st.session_state.game_id}/action', 
        data=request_json, 
        headers=headers,
        verify=web_gui_config.activate_ssl
    )
    
    if response.ok:
        results = (response.json())

        process_game_state(results)

        warnings = results['warnings']
        #print(warnings)
    else:
        pass
        #print(response.status_code)
        #print(response.text)

    return response.status_code

def get_game_state(game_id):
    if not is_authenticated():
        st.error("Please login first")
        return 401
        
    headers = get_auth_headers()
    response = requests.get(
        web_gui_config.url + f'games/{game_id}', 
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        results = (response.json())

        game_id = results['content']['id']
        st.session_state.game_id = game_id
        st.session_state.modes = list(results['content']['obs']['action_mask']['0'].keys())
        st.session_state.modes.append('No Expansion')

        process_game_state(results)
    else:
        print(response.status_code)
        print(response.text)

    return response.status_code

def get_user_games():
    """Get games for the authenticated user"""
    if not is_authenticated():
        st.error("Please login first")
        return []
        
    headers = get_auth_headers()
    response = requests.get(
        web_gui_config.url + 'games', 
        headers=headers,
        verify=web_gui_config.activate_ssl
    )

    if response.ok:
        results = response.json()
        # Convert the games dict to a list format expected by the UI
        games_list = []
        for game_id, game_data in results.items():
            game_data['id'] = game_id
            games_list.append(game_data)

        # Fetch updated user games and sort according to game schedule
        order_map = {make_key(d): i for i, d in enumerate(web_gui_config.games_schedule)}
        specials = {make_key(d): {'message': d.get('message', None),
                                  'alt_target': d.get('alt_target', None),
                                  'msg_first_only': d.get('msg_first_only', False)}
                         for d in web_gui_config.games_schedule}

        my_games_sorted = sorted(games_list, key=lambda d: order_map.get(make_key(d), float("inf")))


        game_specials = {}
        for game in my_games_sorted:
            support_key = make_key(game)

            if support_key in specials:
                vals = specials[support_key]
                game_specials[game['id']] = vals


        st.session_state.my_games = my_games_sorted
        st.session_state.game_specials = game_specials

        return True
    else:
        print(response.status_code)
        print(response.text)
        return []

def validate_submission():
    selection_valid = False
    country_choice = None
    mode_choice = None

    if st.session_state.dropdown_choice is None:
        st.warning("Please select an action before submitting.")
    elif st.session_state.dropdown_choice == 'No Expansion':
        # No Action is always valid
        selection_valid = True
    elif not st.session_state.sel_country:
        # If mode is not No Action but no country is chosen
        st.warning("Please select a country before submitting.")
    else:
        # If Country and Mode are chosen, check if allowed
        index_choice = st.session_state.sel_country[0]

        country_choice = int(st.session_state.df.iloc[index_choice]['country_id'])
        mode_choice = web_gui_config.mode_mapping[st.session_state.dropdown_choice]

        # Check if action is allowed
        if st.session_state.action_mask[str(country_choice)][mode_choice] == 1:
            selection_valid = True
        else:
            st.warning("This action is currently not allowed for this country")

    return selection_valid, country_choice, mode_choice

def create_schedule():
    games_schedule = web_gui_config.games_schedule

    # Check if games already exist
    if 'my_games' not in st.session_state:
        _ = get_user_games()

    # Create games from game schedule if not found in user games
    for game in games_schedule:
        exists = False
        for existing_game in st.session_state.my_games:
            if make_key(existing_game) == make_key(game):
                exists = True
        if not exists:
            status_code = start_game(select_keys(game))

    # Remove game-specific variables from session state again
    st.session_state.pop('game_id', None)
    st.session_state.pop('modes', None)
    st.session_state.pop('my_games', None)


def load_md_file(path):

    # --- Load and parametrize the Markdown ---
    try:
        text = Path(path).read_text(encoding="utf-8")

        # Extract a version tag from the first HTML comment, e.g. <!-- version: 1.0.0 -->
        m = re.search(r"<!--\s*version:\s*([^\s]+)\s*-->", text)
        version = m.group(1) if m else "unversioned"

        text_wo_tag = re.sub(r"(?ms)^\s*<!--\s*version:\s*[^\s>]+\s*-->\s*\n?", "", text, count=1)
    except Exception as e:
        print(f'Error loading file: {e}')
        text_wo_tag = "N/A"
        version = "N/A"

    return text_wo_tag, version



# Schedule helpers
def make_key(d):
    return (d["version"],
            d["num_countries"],
            d["num_years"],
            d["num_agents"],
            d["seed"],
            d["advisor"],
            d["opponent_type"])

def select_keys(d):
    return {'version': d["version"],
            'num_countries': d["num_countries"],
            'num_years': d["num_years"],
            'num_agents': d["num_agents"],
            'seed': d["seed"],
            'advisor': d["advisor"],
            'opponent_type': d["opponent_type"]
            }




# --- UI Functions ---
def go_to(page):
    st.session_state.page = page
    log_state()
    focus_top_anchor()
    st.rerun()


def create_top_anchor():
    anchor = st.markdown(
        """
        <div id="top-anchor"
             tabindex="-1"
             style="position: relative; width: 0; height: 0; overflow: hidden; outline: none;"></div>
        """,
        unsafe_allow_html=True,
    )
    return anchor


def focus_top_anchor(smooth=False, tries=1, interval_ms=50):
    behavior = "smooth" if smooth else "auto"
    with st.empty(): #width=1, height=1
        html(
            f"""
            <div id="top-anchor-script-wrapper"
                 tabindex="-1"
                 style="position: relative; width: 0; height: 0; overflow: hidden; outline: none;">
            <script>
            (function() {{
              function go() {{
                const el = parent.document.getElementById('top-anchor');
                if (!el) return false;
                try {{
                  // Focusing a programmatically focusable element will also scroll it into view
                  el.focus({{ preventScroll: true }});
                  el.scrollIntoView({{ behavior: '{behavior}', block: 'start' }});
                  return true;
                }} catch (e) {{
                  try {{ el.scrollIntoView(true); return true; }} catch(_) {{}}
                }}
                return false;
              }}
              // Retry a few times to beat late layout changes
              let n = 0;
              const id = setInterval(() => {{
                if (go() || ++n >= {tries}) clearInterval(id);
              }}, {interval_ms});
              requestAnimationFrame(go);
            }})();
            </script></div>
            """,
            height=0,   # invisible
        )
        #st.markdown("")


def create_countdown(end_time):
    markup = f"""
<div id="timer" style="font-size:1.5em;font-weight:bold;margin-top:0.5em;">
  ⏱️ calculating...
</div>
<script>
(function() {{
  const endTime = {int(end_time * 1000)};
  const el = document.getElementById("timer");

  function update() {{
    const now = Date.now();
    let remaining = Math.floor((endTime - now) / 1000);
    if (remaining < 0) remaining = 0;
    const m = Math.floor(remaining / 60);
    const s = remaining % 60;
    el.textContent = "⏱️ " + String(m).padStart(2,"0") + ":" + String(s).padStart(2,"0");
    if (remaining <= 0) {{
      el.style.color = "red";
      el.textContent = "⏰ Time is up!";
      clearInterval(t);
      // Tell Streamlit to rerun:
      if (window.parent.Streamlit && window.parent.Streamlit.setComponentValue) {{
        window.parent.Streamlit.setComponentValue("time_up");
      }}
    }}
  }}

  update();
  const t = setInterval(update, 1000);
}})();
</script>
"""
    return html(markup, height=40)


def create_timer(start_time):
    markup = f"""
    <div id="timer" style="font-size:1.5em;font-weight:bold;margin-top:0.5em;">
      ⏱️ 00:00
    </div>
    <script>
    (function() {{
      const startTime = {int(start_time * 1000)};
      const el = document.getElementById("timer");

      function pad(n) {{ return String(n).padStart(2, "0"); }}

      function update() {{
        const now = Date.now();
        let elapsed = Math.floor((now - startTime) / 1000);
        if (elapsed < 0) elapsed = 0;

        const h = Math.floor(elapsed / 3600);
        const m = Math.floor((elapsed % 3600) / 60);
        const s = elapsed % 60;

        el.textContent = h > 0
          ? "Elapsed: " + pad(h) + ":" + pad(m) + ":" + pad(s)
          : "Elapsed: " + pad(m) + ":" + pad(s);

        // Optionally notify Streamlit each tick with elapsed seconds:
        if (window.parent.Streamlit && window.parent.Streamlit.setComponentValue) {{
          window.parent.Streamlit.setComponentValue(elapsed);
        }}
      }}

      update();
      const t = setInterval(update, 1000);
    }})();
    </script>
    """
    return html(markup, height=40)

def interactive_df(target_data, allow_select=False):

    column_config_used = {key: value for key, value in web_gui_config.column_config.items() if key in target_data.columns}

    column_order = [key for key in column_config_used.keys()]

    df_visual = st.dataframe(target_data,
                               selection_mode="single-row" if allow_select else None,
                               use_container_width=True,
                               on_select="rerun" if allow_select else "ignore",
                               hide_index=True,
                               column_order=column_order,
                               column_config=column_config_used
                               )

    return df_visual

# --- Reset elements after submission ---
def reset_page():
    st.session_state.dropdown_choice = None
    st.session_state.comp_choice = None
    st.session_state.sel_country = None
    #st.session_state.reset = False
    #st.rerun()
