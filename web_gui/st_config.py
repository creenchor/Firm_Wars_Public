import streamlit as st
import os


# --- API access configuration ---
local_web_host = True

if local_web_host:
    ### Backend API base URL
    # Priority: Streamlit secrets -> environment variable API_URL -> default localhost:5000
    try:
        url = st.secrets.get('api_url')  # type: ignore[attr-defined]

    except Exception:
        url = None

    if not url:
        url = os.getenv('API_URL', 'http://127.0.0.1:5055/')

    authorization = ()
else:
    ### Online webhost
    url= 'https://firmwars.eu.pythonanywhere.com/'
    authorization = (st.secrets["api_user"], st.secrets["api_key"])

activate_ssl = True

# --- Data Formatting and mapping ---
column_config = {'year': st.column_config.NumberColumn("Year", format="%0.0f", help="Year of Action"),
                 'subround': st.column_config.NumberColumn("Subround", format="%0.0f", help="Year of Action"),
                 'country_id': st.column_config.NumberColumn("Country ID", format="%0.0f", help="ID of the Country"),
                 'mode': st.column_config.TextColumn("Mode", help="Entry Mode"),
                 'WOS_allowed': st.column_config.TextColumn("WOS Available?", help="Whether you can currently expand using a WOS. This might be restricted due to insufficient funds or if you are already present. "),
                 'JV_allowed': st.column_config.TextColumn("JV Available?", help="Whether you can currently expand using a JV. This might be restricted due to insufficient funds or if you are already present. "),
                 'JV_Opt_allowed': st.column_config.TextColumn("JV with Option Available?", help="Whether you can currently expand using a JV with growth and exit option. This might be restricted due to insufficient funds or if you are already present. "),
                 'Exit_allowed': st.column_config.TextColumn("Exit Available?", help="Whether you can currently exit this country. This might be restricted if you are currently not present in this country, or if you did not buy a JV with Option when entering. "),
                 'previous_profit': st.column_config.NumberColumn("Previous Profits", format="%.2f",
                                                                      help="Profits earned in the country in the last year."),

                 'current_market_size': st.column_config.NumberColumn("Annual Market Potential", format="%.2f", help="Current annual market potential of the country. This is the baseline achievable profit for a WOS (before deductions)"),
                 'distance': st.column_config.NumberColumn("Distance", format="%.2f%%", help="Distance of the country. This represents both geographical as well as cultural components. High distance generally leads to more deductions."),
                 'govern_qual': st.column_config.NumberColumn("Governance Quality", format="%.2f%%", help="Governance Infrastructure Quality. Indicator of economic and political stability. Higher values represent more stable countries."),
                 'option_premium': st.column_config.NumberColumn("Option Premium", format="%.2f%%", help="Option Premium demanded by a potential local partner on top of the baseline JV cost."),
                 'presence_mode': st.column_config.TextColumn("Presence Mode", help='Your current mode of presence in this country'),
                 'presence_duration': st.column_config.NumberColumn("Years present", format="%.0f",help="Years present in this country"),
                 'app_local_experience': st.column_config.NumberColumn("Locally applicable experience", format="%.2f%%", help="Your experience that is applicable in this country. This is a combination of your general experience and your time in this country."),
                 'competitor_presence': st.column_config.TextColumn("Competitors Present", help="Whether competing players are present in this market."),
                 'ori_avail_partn_count': st.column_config.NumberColumn("Total Local Partners", format="%.0f", help="Amount of local partners available in this country."),
                 'curr_avail_partn_count': st.column_config.NumberColumn("Remaining Local Partners", format="%.0f%%", help="Remaining available partners. Partners become unavailable if another players already partnered with them."),
                 'option_expiry_t': st.column_config.NumberColumn("Remaining Option Years", format="%.0f", help="Remaining Years to exercise your option."),
                 }


percent_columns = ['distance', 'govern_qual', 'app_local_experience', 'option_premium']

mode_mapping = {'WOS': 'WOS',
                'JV': 'JV',
                'JV with Option': 'JV_Opt',
                'Exit': 'Exit',
                'No Expansion': 'No Expansion'}

player_type_mapping = {
    'opponent_type': {'Rules-Based': 'RB', 'AI': 'AI'},
    'advisor': {'None': None, 'Rules-Based': 'RB', 'AI': 'AI'}
}

agreement_mapping = {
    "Strongly disagree": 1,
    "Disagree": 2,
    "Slightly disagree": 3,
    "Neutral": 4,
    "Slightly agree": 5,
    "Agree": 6,
    "Strongly agree": 7,
}

confidence_mapping = {
    "Not confident at all": 1,
    "Slightly confident": 2,
    "Somewhat confident": 3,
    "Moderately confident": 4,
    "Fairly confident": 5,
    "Confident": 6,
    "Very confident": 7,
}

deep_dive_questions = {
    'page_1': [
        {'id': 'fam_international', 'q': "On a scale of 1-10, how familiar are you with firms' internationalization process?", 'scale': 'rating'},
        {'id': 'fam_strategy', 'q': "On a scale of 1-10, how familiar are you with strategic decision making?", 'scale': 'rating'},
        {'id': 'rat_difficulty', 'q': "On a scale of 1-10, how difficult did you find playing the game?", 'scale': 'rating'},
        {'id': 'rat_effort', 'q': "On a scale of 1-10, how much effort did you put into making good decisions?", 'scale': 'rating'},
        {'id': 'agr_videogames', 'q': "How much do you agree with this statement: 'I frequently play video games'?", 'scale': 'agreement'},
        {'id': 'conf_score', 'q': "How confident are you that you achieved an overall good score?", 'scale': 'confidence'},
        {'id': 'conf_perf', 'q': "How confident are you that you could have achieved higher scores if you tried harder?",'scale': 'confidence'},
        {'id': 'conf_gptpotential', 'q': "How confident are you that a Large Language Model like GPT5 could have played this game better than you?", 'scale': 'confidence'},
    ]

}


# Game schedule for experiments
games_schedule_simple = [{'version': 'TCT', 'num_countries': 60, 'num_years': 2, 'num_agents': 3,
                    'seed': 1050, 'advisor': None, 'opponent_type': 'RB',
                    'message': 'To show that you are still paying attention, please select Country 34 and Joint Venture (JV) as mode. This does not count towards your game scores.',
                    'alt_target': 'game_attention_check'
                    },

                   {'version': 'TCT', 'num_countries': 60, 'num_years': 5, 'num_agents': 3,
                   'seed': 10, 'advisor': None, 'opponent_type': 'RB'
                   }

                  ]

games_schedule = [{'version': 'TCT', 'num_countries': 40, 'num_years': 10, 'num_agents': 3,
                   'seed': 1008, 'advisor': None, 'opponent_type': 'RB',
                   'message': 'You can click on the help button here to remind yourself about the game rules.',
                   'msg_first_only': True
                   },
                  {'version': 'TCT', 'num_countries': 80, 'num_years': 10, 'num_agents': 3,
                   'seed': 1002, 'advisor': None, 'opponent_type': 'RB'
                   },
                  {'version': 'TCT', 'num_countries': 60, 'num_years': 2, 'num_agents': 3,
                   'seed': 1050, 'advisor': None, 'opponent_type': 'RB',
                   'message': 'To show that you are still paying attention, please select Country 34 and Joint Venture (JV) as mode. This does not count towards your game scores.',
                   'alt_target': 'game_attention_check'
                   },
                  {'version': 'ROT', 'num_countries': 40, 'num_years': 10, 'num_agents': 3,
                   'seed': 1038, 'advisor': None, 'opponent_type': 'RB',
                    'message': 'In this and the following game there is two import differences: '
                               '\n1) You can now take 2 actions each year. For this purpose there are now sub-rounds. Profits are still only distributed after a year.'
                               '\n2) You can choose to buy an option when expanding with a JV. This options costs a premium on the JV price and varies for each country. The option allows you to leave the country later again and receive back your investment (excl. the cost of the option). It also allows you to upgrade the JV to a WOS, which will cost the difference between the cost of WOS and the cost for the JV you already paid.',
                   'msg_first_only': True
                   },
                  {'version': 'ROT', 'num_countries': 80, 'num_years': 10, 'num_agents': 3,
                   'seed': 1044, 'advisor': None, 'opponent_type': 'RB'
                   }
                  ]

# App Settings
APP_SETTINGS = {}

APP_SETTINGS['admin'] = {
    'root_page': 'login',
    'pages': {
        'landing': {'arguments': {'pages': ['quick_game','custom_game', 'user_games', 'admin', 'schedule']}},
        'user_games': {'arguments': {'allow_return': True, 'force_order': False}},
        'main': {'arguments': {'allow_return': True, 'return_destination': 'landing'}}
    }
}

attention_checks = {'attention_check_1':
                        [{'question': 'In the following games, what is your role?',
                            'type': 'comprehension',
                            'correct': 'Manager of a multinational enterprise (MNE)',
                            'alternatives': ['A policy advisor', 'A student learning economics']},
                           {'question': 'Uninvested capital always yields a fixed saving rate?',
                            'type': 'comprehension',
                            'correct': 'True',
                            'alternatives': ['False', "I don't know"]},
                           {'question': 'To confirm you read the instructions, please choose ‘Manager’ as your role below.',
                            'type': 'attention',
                            'correct': 'Manager',
                            'alternatives': ['Employee', 'Advisor']}
                         ],
                    'attention_check_2':
                        [{'question': 'In the game, expansion costs are the same across all countries',
                          'type': 'comprehension',
                          'correct': 'True',
                          'alternatives': ['False', "I don't know"]},
                         {'question': 'I am reading these questions.',
                          'type': 'attention',
                          'correct': 'Yes',
                          'alternatives': ['No', "I don't know"]},
                         {'question': 'My financial compensation is...',
                          'type': 'comprehension',
                          'correct': '... dependent on my in-game performance',
                          'alternatives': ['... based on luck', '... a fixed amount']},
                         ]
                    }

APP_SETTINGS['experiment'] = {
    'root_page': 'guest_login',
    'page_title': 'International Strategy Experiment',
    'pages': {
        'guest_login': {'arguments': {'target_destination': 'intro'}},
        'intro': {'template': 'text_info_base','arguments': {'target_destination': 'game_explanation_p1', 'content_path': 'web_gui/text_inputs/introduction.md'}},

        'game_explanation_p1': {'template': 'text_info_base', 'name': 'Explanations',
                                'arguments': {'target_destination': 'attention_check_1', 'content_path': 'web_gui/text_inputs/game_explanation_p1.md'}},
        'attention_check_1': {'template': 'attention_check_base',
                              'arguments': {'allow_return': True, 'return_destination': 'game_explanation_p1', 'target_destination': 'game_explanation_p2', 'check_id': 'attention_check_1', 'check_ups':  attention_checks['attention_check_1']},},

        'game_explanation_p2': {'template': 'text_info_base', 'name': 'Explanations',
                                'arguments': {'target_destination': 'attention_check_2', 'content_path': 'web_gui/text_inputs/game_explanation_p2.md'}},
        'attention_check_2': {'template': 'attention_check_base',
                              'arguments': {'allow_return': True, 'return_destination': 'game_explanation_p2',
                                            'target_destination': 'schedule', 'check_id': 'attention_check_2',
                                            'check_ups': attention_checks['attention_check_2']}},

        'schedule': {'arguments': {'target_destination': 'start_timer'}},
        'start_timer': {'arguments': {'target_destination': 'user_games'}},

        'user_games': {'arguments': {'allow_return': False, 'target_destination': 'end_timer_run', 'force_order': True, 'enumerate_only': True}},

        'main': {'arguments': {'allow_return': True, 'return_destination': 'user_games'}},
        'results': {'arguments': {'allow_return': True, 'return_destination': 'user_games'}},
        'game_attention_check': {'template': 'game_attention',
                                 'arguments': {'target_destination': 'user_games', 'attention_id': 'attention_check_3',
                                               'correct_country': 34, 'correct_mode': 'JV'}},

        'end_timer_run': {'template': 'end_timer', 'name': 'Final Steps', 'arguments': {'target_destination': 'user_info'}},

        'user_info': {'arguments': {'target_destination': 'deep_dive_1', 'allow_return': False}},
        'deep_dive_1': {'template': 'deep_dive_base','arguments': {'target_destination': 'final_confirmation', 'allow_return': False, 'headline': 'A few more questions','questions': deep_dive_questions['page_1']}},

        'final_confirmation': {'arguments': {'allow_return': False}}
    }
}