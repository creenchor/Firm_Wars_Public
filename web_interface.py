import streamlit as st


from web_gui.st_pages import get_page, register_page, PAGE_REGISTRY, PAGE_NAMINGS
from web_gui.st_config import APP_SETTINGS
import os
import web_gui.st_main_game
import web_gui.st_utils as web_gui_utils
import time

# Define which settings to load from environment variable, default to 'experiment'
layout = os.environ.get('FIRMWARS_APP_LAYOUT', 'admin')
if layout not in ('experiment', 'admin'):
    layout = 'admin'


# Register pages that are template based
for page in APP_SETTINGS[layout]['pages'].keys():
    if page not in PAGE_REGISTRY:
        template_name = APP_SETTINGS[layout]['pages'][page]['template']

        function = get_page(template_name)
        page_name = APP_SETTINGS[layout]['pages'][page].get('name', PAGE_NAMINGS[template_name])
        register_page(page, page_name)(function)

# --- UI layout ---
st.set_page_config(page_title = APP_SETTINGS[layout].get('page_title','Firmwars'), page_icon=':office:')
if "page" not in st.session_state:
    st.session_state.page = APP_SETTINGS[layout]['root_page']

# Display page object, with parametrization from app settings
anchor = web_gui_utils.create_top_anchor()

if 'start_time' in st.session_state:
    timer = web_gui_utils.create_timer(st.session_state.start_time)

page_args = APP_SETTINGS[layout]['pages'].get(st.session_state.page, {}).get('arguments', {})

display = get_page(st.session_state.page)(**page_args)