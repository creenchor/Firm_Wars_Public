import streamlit as st
import time

import web_gui.st_utils as web_gui_utils
import web_gui.st_config as web_gui_config
from web_gui.st_pages import register_page, PAGE_NAMINGS

new_version = False

@register_page('main', 'Game Interface')
def main_game(allow_return: bool = True, return_destination: str = 'landing', target_destination: str = 'results'):
    main_game = st.container()

    # Check authentication
    if not web_gui_utils.is_authenticated():
        st.warning("Please login first!")
        if st.button("Go to Login"):
            web_gui_utils.go_to("login")
        return main_game

    # --- Session state defaults ---
    for key, default in {
        "dropdown_choice": None,
        "submitted": False,
        "reset": False,
        "game_over": None,
        "wealth": None
    }.items():
        if key not in st.session_state:
            st.session_state[key] = default

    if st.session_state.submitted:
        web_gui_utils.focus_top_anchor()
        web_gui_utils.reset_page()
        st.toast("✅ Submission finalized!")
        st.session_state.submitted = False

    with main_game:
        #if st.session_state.reset:
        #    web_gui_utils.reset_page()

        st.set_page_config(layout="wide")

        #header_cols = st.columns([20,3])
        if 'curr_sub_round' in st.session_state.context.keys():
            is_ROT = True
        else:
            is_ROT = False

        st.header("Game Interface")
        helper = st.popover("Help", icon=":material/help:")

        with helper:
            text, version = web_gui_utils.load_md_file('web_gui/text_inputs/game_help.md')
            st.markdown(text)


            if is_ROT:
                ROT_supp, version = web_gui_utils.load_md_file('web_gui/text_inputs/game_help_ROT_supp.md')
                st.divider()
                st.markdown(ROT_supp)


        # Special message, if any
        if 'game_specials' in st.session_state:
            if st.session_state.game_id in st.session_state.game_specials:
                message = st.session_state.game_specials[st.session_state.game_id]['message']

                if message is not None:
                    show_message = False

                    if st.session_state.game_specials[st.session_state.game_id]['msg_first_only']:
                        if st.session_state.context['curr_year'] == 0:
                            show_message = True
                    else:
                        show_message = True

                    if show_message:
                        with st.container():
                            st.info(message)


        # --- Context Variables ---
        with st.container():
            context_header, context_body = st.columns([1, 6])

            with context_header:
                st.subheader("Context Variables")

            with context_body:
                # Context: option_premium_base, curr_sub_round, num_sub_rounds
                if is_ROT:
                    cols_per_row = 6
                else:
                    cols_per_row = 5

                if is_ROT:
                    if st.session_state.context['curr_sub_round'] == st.session_state.context['num_sub_rounds']:
                        adjusted_year = st.session_state.context['curr_year'] + 1
                    else:
                        adjusted_year = st.session_state.context['curr_year']
                else:
                    adjusted_year = st.session_state.context['curr_year'] + 1

                with st.container():
                    row_1 = st.columns(cols_per_row)
                    row_1[0].metric('Current Capital',
                                    f"{st.session_state.context['cumu_profit']:.0f}",
                                    f"{st.session_state.delta['cumu_profit']:.0f}",
                                    help="Currently available capital for expansion.")
                    row_1[1].metric('Experience',
                                    f"{st.session_state.context['exp']:.0%}",
                                    f"{st.session_state.delta['exp']:.0%}",
                                    help="Experience of the firm. Experience helps offset effects from Distance and Competition.")
                    row_1[2].metric('Brand Value',
                                    f"{st.session_state.context['brand_value']:.0%}",
                                    f"{st.session_state.delta['brand_value']:.0%}",
                                    help="Brand value helps offset effects from Competition. Local partners in JVs can erode brand value.")
                    row_1[3].metric('Game Passed',
                                    f"{st.session_state.context['curr_year'] / (st.session_state.context['num_years'] - 1):.0%}",
                                    help="% of the game that has passed.")
                    row_1[4].metric('Current Year', f"{adjusted_year:.0f}",
                                    help="Current year of the simulation")

                    if is_ROT:
                        if st.session_state.context['curr_sub_round'] == st.session_state.context['num_sub_rounds']:
                            adjusted_subround = 1
                        else:
                            adjusted_subround = st.session_state.context['curr_sub_round'] + 1
                        # adjusted_subround = st.session_state.context['curr_sub_round']

                        row_1[5].metric('Current Subround', f"{adjusted_subround:.0f}", help="Current Subround of the Game")

                with st.container():
                    row_2 = st.columns(cols_per_row)
                    row_2[0].metric('Wholly Owned Subsidiary (WOS) Cost',
                                    f"{st.session_state.context['WOS_cost']:.0f}",
                                    help="Cost to expand into any country using a WOS"
                                    )
                    row_2[1].metric('Joint Venture (JV) Cost',
                                    f"{st.session_state.context['JV_cost']:.0f}",
                                    help="Cost to expand into any country using a JV")
                    row_2[2].metric('Saving Rate',
                                    f"{st.session_state.context['saving_rate']:.2%}",
                                    help="Rate at which any unused capital increases each year")
                    row_2[3].metric('Number of Players',
                                    f"{st.session_state.context['num_agents']:.0f}",
                                    help="Number of players in the game (including yourself)")
                    row_2[4].metric('Game length (years)',
                                    f"{st.session_state.context['num_years']:.0f}",
                                    help="Total number of years in the game")

                    if is_ROT:
                        if new_version:
                            row_2[5].metric('Option Duration (Years)',
                                            f"{st.session_state.context['option_duration']:.0f}",
                                            help="Number of years for which options are valid.")
                        else:
                            row_2[5].metric('Subrounds / Year',
                                            f"{st.session_state.context['num_sub_rounds']:.0f}",
                                            help="Number of subrounds to be played each year. Each subround an action can be taken.")

                with st.expander("Additional Simulation Metrics"):



                    if new_version:
                        further_cols_r1 = st.columns(9)
                        further_cols_r2 = st.columns(9)
                    else:
                        further_cols_r1 = st.columns(8)
                        further_cols_r2 = st.columns(8)

                    # Group 1: JV_local_mitigation, loc_partn_int_uncert_power, partner_scaling_factor
                    # Group 1: LoF_strength, LoF_decay, mean_LoF_size
                    # Group 1: brand_power, brand_degradation
                    # Gorup: comp_int, , fma
                    # Exp: exp_comp_power, local_global_exch_fact, peak_y_in_ib

                    # Ungrouped: num_countries, sigma, option_premium_base

                    # Row 1
                    further_cols_r1[0].metric('Competitive Intensity', f"{st.session_state.context['comp_int']:.2f}",
                                              help="Competitive Intensity. Degree to which another competitor in a country reduces profits")
                    further_cols_r1[1].metric('Brand Power', f"{st.session_state.context['brand_power']:.2f}",
                                              help="Relevance of brand in offsetting competitive pressures")
                    further_cols_r1[2].metric('Exp/Comp Power', f"{st.session_state.context['exp_comp_power']:.2f}",
                                              help="Relevance of experience in offsetting competitive pressures")
                    further_cols_r1[3].metric('Mean LoF', f"{st.session_state.context['mean_LoF_size']:.2f}",
                                              help="Average losses from Liabilities of Foreignness (LoF) that will be experienced until end of game")
                    further_cols_r1[4].metric('LoF Strength', f"{st.session_state.context['LoF_strength']:.2f}",
                                              help="Intensity of Liabilities of Foreignness (LoF), which are driven by Distance")
                    further_cols_r1[5].metric('JV Mitigations', f"{st.session_state.context['JV_local_mitigation']:.2f}",
                                              help="Effect of JV in mitigating LoF and adverserial host country actions")
                    further_cols_r1[6].metric('Local Partner Scale',
                                              f"{st.session_state.context['partner_scaling_factor']:.2f}",
                                              help="Scaling factor determining number of available local partners")
                    further_cols_r1[7].metric('Number of Countries', f"{st.session_state.context['num_countries']:.0f}",
                                              help="Number of countries in the game")
                    further_cols_r1[8].metric('Internal Uncertainty Strength', f"{st.session_state.context['int_uncert_power']:.2f}",
                                              help="Strength of internal uncertainty effects")

                    # Row 2
                    further_cols_r2[0].metric('FMA', f"{st.session_state.context['fma']:.2f}",
                                              help="First-Mover Advantages (FMA) in years. Indicates over how many years protection from competitive pressures as a first-mover fades until it reaches 0")
                    further_cols_r2[1].metric('Brand Degradation', f"{st.session_state.context['brand_degradation']:.2f}",
                                              help="Impact size that local partners can have on brand value")
                    further_cols_r2[2].metric('Local/Global Factor',
                                              f"{st.session_state.context['local_global_exch_fact']:.2f}",
                                              help="Indicator how interchangable global experience can be for local experience (in any given country)")
                    further_cols_r2[3].metric('Peak IB Years', f"{st.session_state.context['peak_y_in_ib']:.2f}",
                                              help="Years until experience component from time in international business is maxxed out")
                    further_cols_r2[4].metric('LoF Decay', f"{st.session_state.context['LoF_decay']:.2f}",
                                              help="Indicator of how fast LoF fade")
                    further_cols_r2[5].metric('JV Int. Uncert.',
                                              f"{st.session_state.context['loc_partn_int_uncert_power']:.2f}",
                                              help="Indicator how relevant the local partner's integrity in reducing profits from internal uncertainty")
                    further_cols_r2[6].metric('Sigma', f"{st.session_state.context['sigma']:.2f}",
                                              help="Factor controlling strength of changes in market potential over time")

                    if is_ROT:
                        further_cols_r2[7].metric('Base Option Premium',
                                                  f"{st.session_state.context['option_premium_base']:.2%}",
                                                  help="Baseline option premium")

                        if new_version:
                            further_cols_r2[8].metric('Subrounds / Year',
                                            f"{st.session_state.context['num_sub_rounds']:.0f}",
                                            help="Number of subrounds to be played each year. Each subround an action can be taken.")

        st.markdown("---")

        # --- Country Table ---
        with st.container():
            country_header, country_body = st.columns([1, 6])

            with country_header:
                st.subheader("Overview of countries")

            with country_body:
                #if st.session_state.reset == False:
                countries, playhist = st.tabs(['Countries', 'Play History'])

                # countries

                with countries:
                    df_editable = web_gui_utils.interactive_df(st.session_state.df, allow_select=True)

                    st.session_state.sel_country = df_editable.selection.rows

                with playhist:
                    if st.session_state.context['curr_year'] > 0:
                        sel_comp = st.selectbox(
                            "Choose a competitor:",
                            list(st.session_state.comp_mapping.keys()),
                            index=0,
                            key="comp_choice"
                        )

                        #
                        # ['Competitor 1', 'Competitor 2']

                        if st.session_state['comp_choice'] is not None:
                            sel_comp_id = st.session_state.comp_mapping[st.session_state['comp_choice']]

                            playhist_df_visual = web_gui_utils.interactive_df(st.session_state.playhist[sel_comp_id], allow_select=False)
                        else:
                            playhist_df_visual = None
                    else:
                        st.write("First Year of game - No Play History yet.")

        st.markdown("---")

        # --- Mode Selection ---
        with st.container():
            mode_header, mode_body = st.columns([1, 6])

            with mode_header:
                st.subheader("Entry mode")

            with mode_body:
                usable_modes = [mode_name for mode_name, mode in web_gui_config.mode_mapping.items() if mode in st.session_state.modes]

                # Dropdown
                dropdown_value = st.selectbox(
                    "Choose an entry mode:",
                    usable_modes,
                    index=0,
                    key="dropdown_choice"
                )

        # --- Advisor Recommendation ---
        if st.session_state.advisor_action is not None:
            with st.container():
                advisor_header, advisor_body = st.columns([1, 6])

                with advisor_header:
                    player_type_mapping_rev = {value: key for key, value in web_gui_config.player_type_mapping['advisor'].items()}
                    advisor_name = player_type_mapping_rev[st.session_state.advisor]
                    st.subheader(f"{advisor_name} Recommendation")

                with advisor_body:
                    reversed_modes = {value: key for key, value in web_gui_config.mode_mapping.items()}

                    advisor_cols = st.columns(5)
                    advisor_cols[0].metric('Country', st.session_state.advisor_action['country'])
                    advisor_cols[1].metric('Mode', reversed_modes[st.session_state.advisor_action['mode']])

        # --- Submission Flow ---
        if st.button("Submit"):
            allowed, country_choice, mode_choice = web_gui_utils.validate_submission()

            if allowed:
                status_code = web_gui_utils.submit_action(country_choice, mode_choice)

                if status_code == 200:
                    if st.session_state.game_over:
                        # Check if alternative target destination was provided for the game id
                        alt_target = None
                        if 'game_specials' in st.session_state:
                            if st.session_state.game_id in st.session_state.game_specials:
                                alt_target = st.session_state.game_specials[st.session_state.game_id]['alt_target']

                        # Move to alternative target if specified, otherwise to function target
                        if alt_target is not None:
                            st.session_state.special_game_handle = {'country': country_choice, 'mode': mode_choice}
                            web_gui_utils.go_to(alt_target)
                        else:
                            web_gui_utils.go_to(target_destination)
                    else:
                        st.session_state.submitted = True

                        # reset_page()
                        st.session_state.reset = True

                    st.rerun()
                else:
                    st.error(f"Error {status_code} - Action not submitted")

        #if st.session_state.reset:
            #st.session_state.reset = False
            #st.rerun()

        # Display Success message for 3 seconds
        if st.session_state.submitted:
            st.rerun()


        # Butto to abort game
        if allow_return:
            st.markdown("---")
            if st.button(f"Return to {PAGE_NAMINGS[return_destination]}"):
                web_gui_utils.go_to(return_destination)

    return main_game