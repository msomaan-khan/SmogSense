"""SmogSense dashboard. Start with: streamlit run app.py"""
import streamlit as st

import ui

st.set_page_config(page_title='SmogSense, Lahore', page_icon='🌫️', layout='wide')
st.markdown(ui.css(), unsafe_allow_html=True)
st.logo(str(ui.ASSETS / 'logo.svg'), size='large')
st.navigation([
    st.Page('views/warning_view.py', title='Daily warning', icon=':material/foggy:', default=True),
    st.Page('views/map_view.py', title='City map', icon=':material/map:'),
    st.Page('views/results_view.py', title='Results', icon=':material/monitoring:'),
    st.Page('views/method_view.py', title='How it works', icon=':material/school:'),
    st.Page('views/hourly_view.py', title='First hourly system', icon=':material/schedule:')], position='top').run()
