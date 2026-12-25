"""SmogSense dashboard. Start with: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title='SmogSense • Lahore', page_icon='🌫️', layout='wide')
st.markdown("""<style>
.block-container{padding-top:2.5rem;max-width:1450px}
[data-testid="stVerticalBlockBorderWrapper"]{background:white}
.eyebrow{font-size:12px;color:#006a61;font-weight:750;letter-spacing:1.6px}
.num{font-size:34px;font-weight:720;letter-spacing:-1px;color:#12384b}
.num small{font-size:14px;letter-spacing:0;font-weight:450}
.note{color:#536b78;font-size:14px;margin:4px 0 10px}
.flag{display:inline-block;padding:4px 10px;border-radius:5px;font-size:13px;font-weight:650}
.verdict{border-radius:10px;padding:18px 22px;margin:4px 0 14px}
.verdict b{font-size:27px;letter-spacing:-.4px}
.verdict span{font-size:14.5px}
</style>""",unsafe_allow_html=True)

page = st.navigation([
    st.Page('views/results_view.py', title='Results', icon=':material/monitoring:', default=True),
    st.Page('views/warning_view.py', title='Daily warning', icon=':material/warning:'),
    st.Page('views/hourly_view.py', title='First hourly system', icon=':material/schedule:')])
st.sidebar.markdown('## SmogSense\nPM2.5 forecasts and smog warnings for Lahore')
page.run()
