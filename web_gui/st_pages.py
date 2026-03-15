import streamlit as st

import web_gui.st_utils as web_gui_utils
import web_gui.st_config as web_gui_config
import random
import pycountry
import time


PAGE_REGISTRY = {}
PAGE_NAMINGS = {}

def register_page(page_id, page_name):
    def decorator(cls):
        PAGE_REGISTRY[page_id] = cls  # store class, not instance
        PAGE_NAMINGS[page_id] = page_name
        return cls
    return decorator

def get_page(page_id):
    if page_id not in PAGE_REGISTRY:
        raise ValueError(f"Unknown page id: {page_id}")
    return PAGE_REGISTRY[page_id]

@register_page('login', 'Login')
def login_page():
    """Login page for JWT authentication"""
    login_container = st.container()

    with login_container:
        st.set_page_config(layout="centered")
        
        # Check if user is already authenticated and redirect
        if web_gui_utils.is_authenticated():
            web_gui_utils.go_to("landing")
            return login_container
            
        st.title("🔐 Login to Firm-Wars")

        # Create tabs for login and register
        login_tab, register_tab = st.tabs(["Login", "Register"])
        
        with login_tab:
            with st.form("login_form"):
                email = st.text_input("Email")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Login")

            if submitted:
                if email and password:
                    success, error_message = web_gui_utils.login_user(email, password)
                    if success:
                        st.success("Login successful! Redirecting...")
                        web_gui_utils.go_to("landing")
                    else:
                        st.error(error_message)
                else:
                    st.error("Please enter both email and password")
        
        with register_tab:
            with st.form("register_form"):
                reg_email = st.text_input("Email", key="reg_email")
                reg_password = st.text_input("Password", type="password", key="reg_password")
                reg_password_confirm = st.text_input("Confirm Password", type="password", key="reg_password_confirm")
                role = st.selectbox("Role", ["player", "admin"], key="reg_role")
                reg_submitted = st.form_submit_button("Register")

            if reg_submitted:
                if reg_email and reg_password and reg_password_confirm:
                    if reg_password != reg_password_confirm:
                        st.error("Passwords do not match")
                    else:
                        success, error_message = web_gui_utils.register_user(reg_email, reg_password, role)
                        if success:
                            st.success("Registration successful! Redirecting...")
                            web_gui_utils.go_to("landing")
                        else:
                            st.error(error_message)
                else:
                    st.error("Please fill in all fields")

    return login_container

@register_page('guest_login', 'Guest Login')
def guest_login_page(target_destination: str = 'landing'):
    """Login page for JWT authentication"""
    guest_login_container = st.container()

    with guest_login_container:
        st.set_page_config(layout="centered")

        login_completed = False

        # Check if user is already authenticated and redirect
        if web_gui_utils.is_authenticated():
            login_completed = True

        st.title("🔐 Login to Firm-Wars")

        with st.form("guest_login_form"):
            guest_token = st.text_input("Token")
            submitted = st.form_submit_button("Login")

        if submitted:
            if guest_token:
                success, error_message = web_gui_utils.login_guest(guest_token)
                if success:
                    st.success("Login successful! Redirecting...")
                    login_completed = True
                else:
                    st.error(error_message)
            else:
                st.error("Please enter your token")

        if 'guest_token' in st.query_params:
            guest_token_param = st.query_params['guest_token']
            success, error_message = web_gui_utils.login_guest(guest_token_param)
            if success:
                st.success("Login successful! Redirecting...")
                login_completed = True
                st.query_params.clear()
            else:
                st.error(error_message)

        if login_completed:
            load_state, _ = web_gui_utils.get_session_state()

            if load_state:
                web_gui_utils.go_to(st.session_state.page)
            else:
                web_gui_utils.go_to(target_destination)


    return guest_login_container



@register_page('admin', 'Admin')
def admin_page():
    admin_actions = st.container()

    with admin_actions:

        st.set_page_config(layout="wide")
        st.title("Admin Settings")

        # Check authentication
        if not web_gui_utils.is_authenticated():
            st.warning("Please login first!")
            if st.button("Go to Login"):
                web_gui_utils.go_to("login")
            return admin_actions

        # Check authentication
        if not st.session_state.user_info['role'] == 'admin':
            st.warning("Please login as admin!")
            if st.button("Return to Landing"):
                web_gui_utils.go_to("landing")
            return admin_actions

        # Use a form to group widgets and control submission
        create_tokens, get_experiments, get_tokens, get_exp_users, get_exp_games = st.tabs(['Create Tokens',
                                                                                            'Get Experiments',
                                                                                            'Get All Experiment Tokens',
                                                                                            'Get Experiment Users',
                                                                                            'Get Experiment Games'])

        with create_tokens:
            with st.form("create_guest_tokens"):
                num_tokens = st.number_input("Number of Tokens", min_value=1, step=1)
                valid_days = st.number_input("Number of days until expiry", min_value=1, step=1)
                experiment_id = st.text_input("Experiment ID")
                create_tokens_submit = st.form_submit_button("Create tokens")

            if create_tokens_submit:
                if num_tokens and experiment_id:
                    success, content = web_gui_utils.create_guest_tokens(num_tokens, experiment_id, valid_days)
                    if success:
                        import pandas as pd
                        st.session_state.new_tokens_df = pd.DataFrame(content, columns=["Tokens"])
                    else:
                        st.write(f"Error: {content}")
                else:
                    st.write(f"Please select Number of Tokens and set an Experiment ID")

            if "new_tokens_df" in st.session_state:
                st.dataframe(st.session_state.new_tokens_df, use_container_width=True)

        with get_experiments:
            with st.form("get_experiments"):
                get_experiments_submit = st.form_submit_button("Get all experiments")

            if get_experiments_submit:
                success, content = web_gui_utils.get_all_experiments()
                if success:
                    import pandas as pd
                    columns_order = ["experiment_id", "num_tokens", "num_active_tokens", "num_inactive_tokens",
                                             "num_tokens_with_user", "num_tokens_without_user", "min_expiry_date",
                                             "max_expiry_date"]

                    st.session_state.all_experiments_df = pd.DataFrame(content, columns = columns_order)
                else:
                    st.write(f"Error: {content}")

            if "all_experiments_df" in st.session_state:
                st.dataframe(st.session_state.all_experiments_df, use_container_width=True)

        with get_tokens:
            with st.form("get_tokens"):
                experiment_id = st.text_input("Experiment ID")
                get_tokens_submit = st.form_submit_button("Get experiment tokens")

            if get_tokens_submit:
                if experiment_id:
                    success, content = web_gui_utils.get_experiment_tokens(experiment_id)
                    if success:
                        import pandas as pd
                        columns_order = ["token_id", "created_date", "expiry_date", "deactivate_date", "active",
                                                "has_user"]

                        st.session_state.all_exp_tokens_df = pd.DataFrame(content, columns = columns_order)
                    else:
                        st.write(f"Error: {content}")
                else:
                    st.write(f"Please enter an Experiment ID")

            if "all_exp_tokens_df" in st.session_state:
                st.dataframe(st.session_state.all_exp_tokens_df, use_container_width=True)

        with get_exp_users:
            with st.form("get_exp_users"):
                experiment_id = st.text_input("Experiment ID")
                get_exp_users_submit = st.form_submit_button("Get experiment users")

            if get_exp_users_submit:
                if experiment_id:
                    success, content = web_gui_utils.get_experiment_users(experiment_id)
                    if success:
                        import pandas as pd
                        columns_order = ["user_id", "token_id", "email", "experiment_info", "GDPR_consent_date",
                                         "GDPR_consent_version", "token_active", "first_session", "last_session",
                                         "experiment_time_seconds", "play_time_seconds"]
                        st.session_state.exp_users_df = pd.DataFrame(content, columns=columns_order)
                    else:
                        st.write(f"Error: {content}")
                else:
                    st.write(f"Please select Number of Tokens and set an Experiment ID")

            if "exp_users_df" in st.session_state:
                st.dataframe(st.session_state.exp_users_df, use_container_width=True)

        with get_exp_games:
            with st.form("get_exp_games"):
                experiment_id = st.text_input("Experiment ID")
                get_exp_games_submit = st.form_submit_button("Get experiment games")

            if get_exp_games_submit:
                if experiment_id:
                    success, content = web_gui_utils.get_experiment_games(experiment_id)
                    if success:
                        import pandas as pd
                        st.session_state.exp_games_df = pd.DataFrame(content,
                                          columns= ["user_id", "game_id",
                                                    "version", "num_countries", "num_years", "num_agents", "seed",
                                                    "opponent_type", "advisor",
                                                    "step", "sub_step", "wealth", 'wealth_share', 'performance', 'advisor_performance',
                                                    "game_over", "game_time_seconds", "token_active"]
                                          )
                    else:
                        st.write(f"Error: {content}")
                else:
                    st.write(f"Please select Number of Tokens and set an Experiment ID")

            if "exp_games_df" in st.session_state:
                st.dataframe(st.session_state.exp_games_df, use_container_width=True)

        st.markdown("---")
        if st.button("Return to landing"):
            st.session_state.pop("new_tokens_df", None)
            st.session_state.pop("all_experiments_df", None)
            st.session_state.pop("all_exp_tokens_df", None)
            st.session_state.pop("exp_users_df", None)
            st.session_state.pop("exp_games_df", None)

            web_gui_utils.go_to("landing")

    return custom_game

@register_page('landing', 'Landing')
def landing_page(pages: list = None):
    if pages is None:
        pages = ['custom_game', 'user_games', 'admin']

    landing_page = st.container()

    with landing_page:
        st.session_state.submitted = False
        st.set_page_config(layout="centered")
        st.title("📊 Firm-Wars 1.0")

        # Check if user is authenticated
        if not web_gui_utils.is_authenticated():
            st.warning("Please login to access the game")
            if st.button("Go to Login"):
                web_gui_utils.go_to("login")
            return landing_page

        # Show user info and logout option
        col1, col2 = st.columns([3, 1])
        with col1:
            if 'user_info' in st.session_state:
                st.write(f"Welcome, {st.session_state.user_info['email']} ({st.session_state.user_info['role']})")
        with col2:
            if st.button("Logout"):
                web_gui_utils.logout_user()
                web_gui_utils.go_to("login")

        st.markdown("---")

        for page in pages:
            if st.button(PAGE_NAMINGS[page]):
                web_gui_utils.go_to(page)

    return landing_page

@register_page('custom_game', 'Custom Game')
def custom_game(allow_return: bool = True, return_destination: str = 'landing'):
    custom_game = st.container()

    with custom_game:

        st.set_page_config(layout="centered")
        st.title("Custom Game")

        # Check authentication
        if not web_gui_utils.is_authenticated():
            st.warning("Please login first!")
            if st.button("Go to Login"):
                web_gui_utils.go_to("login")
            return custom_game

        # Use a form to group widgets and control submission
        with st.form("game_form"):
            num_countries = st.number_input("Number of Countries", min_value=1, step=1, value=60)
            num_years = st.number_input("Number of Years", min_value=2, step=1, value=2)
            num_agents = st.number_input("Number of Players", min_value=2, step=1, value=3)
            seed = st.number_input("Seed", min_value=1, step=1, value=1050)

            opponent_type = st.selectbox("Opponent Type", ['Rules-Based', 'AI'])
            advisor = st.selectbox("Advisor", ['None', 'Rules-Based', 'AI'])

            firmworld_version = st.selectbox("Simulation Version", ['TCT', 'ROT'], index = 0)

            submitted = st.form_submit_button("Start game")

        if submitted:
            parameters = {'version': firmworld_version,
                          'num_countries': num_countries,
                          'num_years': num_years,
                          'num_agent': num_agents,
                          'seed': seed,
                          'advisor': web_gui_config.player_type_mapping['advisor'][advisor],
                          'opponent_type': web_gui_config.player_type_mapping['opponent_type'][opponent_type]
                              }

            status_code = web_gui_utils.start_game(parameters)
            if status_code == 200:
                web_gui_utils.go_to("main")
            else:
                st.write(f"Error {status_code} - Game could not be started")

        if allow_return:
            st.markdown("---")
            if st.button(f"Return to {PAGE_NAMINGS[return_destination]}"):
                web_gui_utils.go_to(return_destination)

    return custom_game

@register_page('results', 'Results')
def results(allow_return: bool = True, return_destination: str = 'landing'):
    results = st.container()
    st.set_page_config(layout="centered")
    with results:
        # Check authentication
        if not web_gui_utils.is_authenticated():
            st.warning("Please login first!")
            if st.button("Go to Login"):
                web_gui_utils.go_to("login")
            return results

        st.title("Results")

        game_data = web_gui_utils.get_game_state(st.session_state.game_id)
        if game_data != 200:
            st.error("No game information found")
            if st.button("Return to landing"):
                web_gui_utils.go_to("landing")
            return results

        st.success("Game Completed!")
        performance = st.session_state.performance
        st.write(f"Your Performance is: {performance*100:.2f}%")

        if allow_return:
            st.markdown("---")
            if st.button(f"Return to {PAGE_NAMINGS[return_destination]}"):
                web_gui_utils.go_to(return_destination)

    return results

@register_page('user_games', 'User Games')
def user_games(allow_return: bool = True, return_destination: str = 'landing', target_destination: str = 'landing', force_order: bool = False, enumerate_only: bool = False):
    user_games = st.container()
    st.set_page_config(layout="centered")
    with user_games:
        if not web_gui_utils.is_authenticated():
            st.warning("Please login first!")
            if st.button("Go to Login"):
                web_gui_utils.go_to("login")
        else:
            if 'my_games' not in st.session_state:
                _ = web_gui_utils.get_user_games()

            if not st.session_state.my_games:
                st.warning("You do not have any games yet. Come back later.")
                all_done = False
            else:
                all_done = True

                for row, game in enumerate(st.session_state.my_games):
                    game_id = game['id']
                    status = 'Completed' if game['game_over']==1 else 'Ongoing'

                    if status == 'Ongoing':
                        all_done = False

                    with st.container():
                        st.divider()

                        if enumerate_only:
                            cols = st.columns([8, 4])
                            with cols[0]:
                                st.subheader(f'Game {row+1}')
                        else:
                            cols = st.columns([4, 4, 4, 4, 4])
                            with cols[0]:
                                st.metric('Game ID', game['seed'])
                            with cols[1]:
                                st.metric('Simulation Version', game['version'])
                            with cols[2]:
                                st.metric('Number of years', game['num_years'])
                            with cols[3]:
                                st.metric('Number of countries', game['num_countries'])


                        with cols[-1]:
                            if status == 'Completed':
                                disabled = False

                                # Disable button for attention test games
                                if 'game_specials' in st.session_state:
                                    if game_id in st.session_state.game_specials:
                                        alt_target = st.session_state.game_specials[game_id]['alt_target']
                                        if alt_target is not None:
                                            disabled = True

                                result_button = st.button('Show Results', key=game_id, icon=':material/bar_chart:', type="tertiary", disabled=disabled)
                                if result_button:
                                    del st.session_state.my_games
                                    status_code = web_gui_utils.get_game_state(game_id)
                                    if status_code == 200:
                                        web_gui_utils.go_to("results")
                                    else:
                                        st.write(f"Error {status_code} - Results could not be loaded")

                            else:
                                # Enforce subsequent playthrough of simulation worlds
                                disabled = False
                                if force_order:
                                    if row > 0:
                                        disabled = not bool(st.session_state.my_games[row-1]['game_over'])


                                if game['current_year'] > 0:
                                    play_button = st.button('Resume Game', key=game_id, icon=':material/play_pause:', type="primary", disabled=disabled)
                                else:
                                    play_button = st.button('Start Game', key=game_id, icon=':material/play_arrow:', type="secondary", disabled=disabled)

                                if play_button:
                                    del st.session_state.my_games
                                    status_code = web_gui_utils.get_game_state(game_id)
                                    if status_code == 200:
                                        web_gui_utils.go_to("main")
                                    else:
                                        st.write(f"Error {status_code} - Game could not be loaded")

        if allow_return:
            st.divider()
            if st.button(f"Return to {PAGE_NAMINGS[return_destination]}"):
                del st.session_state.my_games
                web_gui_utils.go_to(return_destination)

        if all_done:
            st.divider()
            if st.button(f"Go to {PAGE_NAMINGS[target_destination]}", type="primary"):
                del st.session_state.my_games
                web_gui_utils.go_to(target_destination)

    return user_games

# Experiment flow pages
@register_page('user_info', 'Personal Details')
def user_info(allow_return: bool = True, return_destination: str = 'landing', target_destination: str = 'landing'):
    form_page = st.container()

    with form_page:
        st.set_page_config(layout="centered")
        st.title("Please enter your details")

        # Check authentication
        if not web_gui_utils.is_authenticated():
            st.warning("Please login first!")
            if st.button("Go to Login"):
                web_gui_utils.go_to("login")
            return custom_game

        # Use a form to group widgets and control submission
        with st.form("user_form"):
            user_data = {}

            all_countries = sorted([country.name for country in pycountry.countries])

            user_data['nationality'] = st.selectbox("What is your nationality?", all_countries, index=None)
            user_data['residence'] = st.selectbox("What is current country of residence?", all_countries, index=None)

            user_data['age'] = st.number_input("How old are you in years", min_value=18, step=1)

            user_data['gender'] = st.selectbox("What is your gender?", ['Female', 'Male', 'Other', 'Prefer not to declare'], index=None)

            user_data['highest_ed'] = st.selectbox("What is your highest completed education?",
                                      ['Middle/ High-School', 'Bachelor', 'Master', 'PhD or higher', 'Other', 'Prefer not to declare'], index=None)

            user_data['background'] = st.multiselect('What is your professional background? (Multiple selections possible)',
                                                     ['(Ex) Strategy Consultant', 'International Business Scholar', 'Student'])

            st.markdown("---")
            full_consent = st.expander("Data privacy information")
            with full_consent:
                text, version = web_gui_utils.load_md_file('web_gui/text_inputs/gdpr_consent.md')

                st.markdown(text)

            consent = st.checkbox('I have read and understood the information above and consent to participate in this study and to the processing of my personal data for that purpose.', value=False)

            st.markdown("---")

            submitted = st.form_submit_button("Submit")

        if submitted:

            all_set = True
            for key, item in user_data.items():
                if item is None:
                    all_set = False

            if not all_set:
                st.error(f"Please fill out all items")

            if not consent:
                st.error(f"Consent to processing your data is required to proceed with the experiment.")

            if all_set and consent:
                success, message = web_gui_utils.store_user_info(user_data)
                consent_succ, consent_msg = web_gui_utils.store_user_consent(version)

                if success and consent_succ:
                    web_gui_utils.go_to(target_destination)
                else:
                    st.write(f"Error {message} - Data was not stored")

        if allow_return:
            st.markdown("---")
            if st.button(f"Return to {PAGE_NAMINGS[return_destination]}"):
                web_gui_utils.go_to(return_destination)
    return form_page

@register_page('final_confirmation', 'Final Confirmation')
def final_confirmation(allow_return: bool = True, return_destination: str = 'landing', target_destination: str = 'goodbye'):
    conf_page = st.container()

    with conf_page:
        st.set_page_config(layout="centered")
        st.title("Done")

        # Check authentication
        if not web_gui_utils.is_authenticated():
            st.warning("Please login first!")
            if st.button("Go to Login"):
                web_gui_utils.go_to("login")
            return custom_game

        # Use a form to group widgets and control submission
        with st.form("user_form"):
            st.write('Thanks for participating in the experiment. If you want, you can enter your e-mail address below for the chance to win a prize. ')

            email = st.text_input("Email")

            submitted = st.form_submit_button("Submit")


        if submitted:
            success = False
            if email != "":
                success, message = web_gui_utils.update_user_email(email)

            if (email != "" and success) or (email is None):
                success_inv, message = web_gui_utils.invalidate_guest_token(st.session_state.guest_token)
                if success_inv:
                    web_gui_utils.go_to(target_destination)
                else:
                    st.error(f"Error {message} - Token not invalidated")
            else:
                st.error(f"Error {message} - Data was not stored")

        if allow_return:
            st.markdown("---")
            if st.button(f"Return to {PAGE_NAMINGS[return_destination]}"):
                web_gui_utils.go_to(return_destination)

@register_page('goodbye', 'Finish')
def goodbye():
    goodbye = st.container()

    with goodbye:
        st.set_page_config(layout="centered")
        st.success('Thank you for participating in the experiment. '
                   'Your data has been stored. You can close this page now.')


# Dummy pages, which call a function and root somewhere else
@register_page('schedule', 'Create Schedule')
def set_up_schedule(target_destination: str = 'user_games'):
    web_gui_utils.create_schedule()
    web_gui_utils.go_to(target_destination)

@register_page('start_timer', 'Start Timer')
def start_time_page(target_destination: str = 'user_games'):
    if "start_time" not in st.session_state:
        st.session_state.start_time = time.time()

    web_gui_utils.go_to(target_destination)

@register_page('end_timer', 'End Timer')
def end_time_page(target_destination: str = 'user_games'):
    if "start_time" in st.session_state:
        del st.session_state.start_time

    web_gui_utils.go_to(target_destination)

@register_page('game_attention', 'Game Attention')
def register_game_attention(target_destination: str = 'user_games', attention_id: str = None, correct_country: int = None, correct_mode: str = None):
    if st.session_state.special_game_handle['country'] == correct_country and st.session_state.special_game_handle['mode'] == correct_mode:
        attention = True
    else:
        attention = False

    result = {attention_id: {'attention': attention}}

    success, message = web_gui_utils.store_user_info(result)

    if success:
        web_gui_utils.go_to(target_destination)

@register_page('quick_game', 'Quick Game')
def quick_game():
    status_code = web_gui_utils.start_game()
    if status_code == 200:
        web_gui_utils.go_to("main")
    else:
        st.write(f"Error {status_code} - Game could not be started")




# Reuseable pages
@register_page('text_info_base', 'text_info_base')
def text_info_base(target_destination: str = 'landing', content_path=None):
    intro = st.container()
    st.set_page_config(layout="centered")
    with intro:

        if not web_gui_utils.is_authenticated():
            st.warning("Please login first!")
            if st.button("Go to Login"):
                web_gui_utils.go_to("login")
        else:
            if content_path is not None:
                text, version = web_gui_utils.load_md_file(content_path)
                st.markdown(text)
            else:
                st.markdown("N/A")

            st.divider()

            if st.button(f"Continue..."):
                web_gui_utils.go_to(target_destination)

@register_page('attention_check_base', 'Attention Check')
def attention_check(allow_return: bool = True, return_destination: str = 'landing', target_destination: str = 'landing', check_id: str = None, check_ups: list = None):
    form_page = st.container()

    if "form_options" not in st.session_state:
        st.session_state.form_options = []
        for i, q in enumerate(check_ups):
            st.session_state.form_options.append(q['alternatives'] + [q['correct']])
            random.shuffle(st.session_state.form_options[i])

    with form_page:
        st.set_page_config(layout="centered")
        st.title("Please answer a few questions")

        # Check authentication
        if not web_gui_utils.is_authenticated():
            st.warning("Please login first!")
            if st.button("Go to Login"):
                web_gui_utils.go_to("login")
            return custom_game

        # Use a form to group widgets and control submission
        with st.form("user_form"):
            answers = []
            for i, q in enumerate(check_ups):
                answers.append(st.selectbox(q['question'], st.session_state.form_options[i], index=None))

            submitted = st.form_submit_button("Submit")

        if submitted:
            result_list = []
            all_set = True

            for i in range(len(check_ups)):
                if answers[i] is None:
                    all_set = False

                result_list.append({
                    'id': i,
                    'type': check_ups[i]['type'],
                    'passed': answers[i] == check_ups[i]['correct']
                })

            if all_set:
                result = {check_id: result_list}

                success, message = web_gui_utils.store_user_info(result)

                if success:
                    st.session_state.pop('form_options', None)
                    web_gui_utils.go_to(target_destination)
                else:
                    st.write(f"Error {message} - Data was not stored")
            else:
                st.error(f"Please fill out all items")


        if allow_return:
            st.markdown("---")
            if st.button(f"Return to {PAGE_NAMINGS[return_destination]}"):
                st.session_state.pop('shuffle', None)
                web_gui_utils.go_to(return_destination)
    return form_page

@register_page('deep_dive_base', 'Further questions')
def deep_dive_base(allow_return: bool = True, return_destination: str = 'landing', target_destination: str = 'landing', headline: str = None, questions: list = None):
    form_page = st.container()

    with form_page:
        st.set_page_config(layout="centered")
        if headline is not None:
            st.title(headline)

        # Check authentication
        if not web_gui_utils.is_authenticated():
            st.warning("Please login first!")
            if st.button("Go to Login"):
                web_gui_utils.go_to("login")
            return custom_game

        # Use a form to group widgets and control submission
        with st.form("user_form"):
            user_data = {}

            # Load standard scales from config
            agreement_mapping =  web_gui_config.agreement_mapping
            confidence_mapping = web_gui_config.confidence_mapping

            # Create option sets
            scale_options = {}
            scale_options['agreement'] = [" "] + [str(key) for key in agreement_mapping.keys()]
            scale_options['confidence'] = [" "] + [str(key) for key in confidence_mapping.keys()]
            scale_options['rating'] = [" "] + [str(i) for i in range(1, 11)]

            # Generate questions based on the sliders
            if questions is not None:
                for question in questions:
                    user_data[question['id']] = st.select_slider(
                        question['q'],
                        options=scale_options[question['scale']], value=" "
                    )

                    st.divider()

            submitted = st.form_submit_button("Submit")

        if submitted:
            all_set = True
            for key, item in user_data.items():
                if item is None or item == ' ':
                    all_set = False

            if not all_set:
                st.error(f"Please fill out all items")

            if all_set:
                results = {}

                for key, item in user_data.items():
                    if item in agreement_mapping.keys():
                        results[key] = agreement_mapping[item]
                    elif item in confidence_mapping.keys():
                        results[key] = confidence_mapping[item]
                    else:
                        results[key] = int(item)

                success, message = web_gui_utils.store_user_info(results)

                if success:
                    web_gui_utils.go_to(target_destination)
                else:
                    st.write(f"Error {message} - Data was not stored")

        if allow_return:
            st.markdown("---")
            if st.button(f"Return to {PAGE_NAMINGS[return_destination]}"):
                web_gui_utils.go_to(return_destination)
    return form_page

