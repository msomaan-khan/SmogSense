"""Shared look of the dashboard: colours, type, charts and the Lahore skyline."""
from base64 import b64encode
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ASSETS = Path(__file__).resolve().parent / 'assets'
INK, MUTED, LINE, PALE = '#16283a', '#566776', '#dde4ea', '#c3ced7'
BLUE, AMBER, BRICK = '#1b6f93', '#dd8a1c', '#b0392a'
NAMES = {'Yesterday ≥ 270': 'Smog in the last 24 h', 'Mean rule': '24-hour mean', 'Logistic regression': 'Logistic regression',
         'LSTM': 'LSTM', 'Transformer': 'Transformer'}


@st.cache_data
def css():
    font = b64encode((ASSETS / 'anek-latin.woff2').read_bytes()).decode()
    return """<style>
@font-face{font-family:'Anek Latin';font-weight:100 800;src:url(data:font/woff2;base64,""" + font + """) format('woff2')}
.stApp,[data-testid="stMarkdownContainer"],[data-testid="stMarkdownContainer"] b,.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,.stApp button,.stApp input,.stApp li,.stApp td,.stApp th{font-family:'Anek Latin',sans-serif}
.block-container{padding-top:4.6rem;padding-bottom:3rem;max-width:1240px}
.stApp h1{font-size:2.5rem;font-weight:650;letter-spacing:-.02em;padding-bottom:.2rem}
.stApp h2{font-size:1.6rem;font-weight:620;letter-spacing:-.01em}
.stApp h3{font-size:1.25rem;font-weight:620;letter-spacing:0}
.stApp p{font-size:1.05rem;line-height:1.5}
.lead{font-size:1.2rem;color:#566776;max-width:62ch;margin:0 0 1.2rem;line-height:1.45}
.sky{border-radius:14px;min-height:330px;padding:34px 40px;background-size:cover;background-position:center bottom;color:#fff;display:flex;flex-direction:column}
.sky .say{font-size:clamp(1.8rem,4vw,3.1rem);font-weight:680;line-height:1.08;letter-spacing:-.02em;max-width:17ch}
.sky .where{font-size:1.12rem;margin-top:12px;line-height:1.45}
.facts{display:flex;flex-wrap:wrap;gap:12px 34px;padding:16px 4px 6px}
.facts div{color:#566776;font-size:1rem;line-height:1.25}
.facts b{display:block;color:#16283a;font-size:1.65rem;font-weight:620;letter-spacing:-.01em}
.outcome{border-left:6px solid;padding:10px 16px;background:#fff;font-size:1.12rem;border-radius:0 8px 8px 0;margin:4px 0 8px}
.gauge{margin:0 0 20px}
.gauge .top{display:flex;justify-content:space-between;font-size:1.05rem;margin-bottom:7px}
.gauge .bar{position:relative;height:12px;background:#e3e9ee;border-radius:6px}
.gauge .fill{height:12px;border-radius:6px}
.gauge .cut{position:absolute;top:-5px;width:3px;height:22px;background:#16283a;border-radius:2px}
table.t{border-collapse:collapse;width:100%;font-size:1.03rem;font-variant-numeric:tabular-nums;margin:4px 0 14px}
table.t th{color:#566776;font-weight:500;text-align:right;padding:8px 10px;border:0;border-bottom:1.5px solid #16283a}
table.t td{text-align:right;padding:9px 10px;border:0;border-bottom:1px solid #dde4ea}
table.t td{white-space:nowrap}
table.t th:first-child,table.t td:first-child{text-align:left;padding-left:4px}
table.t tr.on td{font-weight:680;background:#e4eff5}
.wide{overflow-x:auto}
.days{display:flex;flex-wrap:wrap;gap:4px;margin:8px 0 6px}
.days i{width:15px;height:15px;border-radius:3px;display:block}
.key{color:#566776;margin-bottom:18px;font-size:1rem}
[data-testid="stMetricValue"] p{font-size:inherit;line-height:1.2}
.eyebrow{color:#566776}
.num{font-size:34px;font-weight:650;letter-spacing:-.02em}
.num small{font-size:15px;letter-spacing:0;font-weight:400}
.note{color:#566776;margin:4px 0 10px}
.flag{display:inline-block;padding:4px 10px;border-radius:5px;font-weight:600}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:0;margin:6px 0 26px;padding:0;list-style:none;counter-reset:s}
.steps li{counter-increment:s;border-top:3px solid #1b6f93;padding:14px 22px 0 0;margin:0;line-height:1.42;font-size:1.03rem;color:#566776}
.steps li:last-child{border-color:#dd8a1c}
.steps b{display:block;color:#16283a;font-size:1.2rem;margin-bottom:4px}
.steps b:before{content:counter(s) ". "}
@media(max-width:700px){.sky{padding:22px;min-height:290px}}
</style>"""


def _mix(a, b, t):
    pick = lambda c: np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)])
    return '#%02x%02x%02x' % tuple(np.round(pick(a) * (1 - t) + pick(b) * t).astype(int))


def skyline(pm):
    """An evening over Lahore. The haze grows with the measured PM2.5, from 30 to 330 µg/m³."""
    t = float(np.clip((pm - 30) / 300, 0, 1))
    haze = _mix('#7fa9bd', '#b98f5c', t)
    minaret = lambda x, y, s: (f'<g transform="translate({x} {y}) scale({s})"><path d="M-7 0V-118H7V0zM-10-118H10V-126H-10zM-6-126V-146H6V-126z'
                               'M-8-146Q-9-158 0-166Q9-158 8-146z"/><path d="M-1-166H1V-178H-1z"/></g>')
    dome = lambda x, y, s: (f'<g transform="translate({x} {y}) scale({s})"><path d="M-30 0C-42-26-26-46 0-66C26-46 42-26 30 0z"/>'
                            '<path d="M-1.500-64H1.500V-84H-1.500z"/></g>')
    mosque = ('<path d="M800 420V318H1090V420z"/><path d="M905 420V292H985V420z"/>' + dome(945, 292, 1.05) + dome(862, 318, .78) + dome(1028, 318, .78)
              + minaret(792, 420, 1.12) + minaret(1098, 420, 1.12))
    tower = ('<path d="M668 420Q690 400 694 340L699 210H711L716 340Q720 400 742 420z"/><path d="M693 214H717V206H693zM698 206Q697 192 705 184Q713 192 712 206z"/>'
             '<path d="M704 186H706V166H704z"/>')
    rng = np.random.default_rng(5)
    roofs, x = '', 0
    while x < 1240:
        w, h = rng.integers(34, 78), rng.integers(18, 58)
        roofs += f'<path d="M{x} 420V{404 - h}H{x + w}V420z"/>'
        if rng.random() < .4:
            roofs += f'<path d="M{x + 8} {404 - h}V{392 - h}H{x + 22}V{404 - h}z"/>'
        x += w
    lamps = ''.join(f'<circle cx="{a}" cy="{b}" r="2.600"/>' for a, b in zip(rng.integers(20, 1220, 34), rng.integers(382, 416, 34)))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 420" preserveAspectRatio="xMidYMax slice"><style>.d{{animation:m 46s ease-in-out infinite alternate}}.e{{animation-duration:71s;animation-direction:alternate-reverse}}@keyframes m{{from{{transform:translateX(-140px)}}to{{transform:translateX(140px)}}}}@media(prefers-reduced-motion:reduce){{.d{{animation:none}}}}</style><defs>
<filter id="b" x="-30%" y="-200%" width="160%" height="500%"><feGaussianBlur stdDeviation="34 11"/></filter>
<linearGradient id="s" x2="0" y2="1"><stop stop-color="{_mix('#0f3350', '#4a3a2b', t)}"/><stop offset=".55" stop-color="{_mix('#1f5877', '#6b5236', t)}"/><stop offset="1" stop-color="{_mix('#6da3bb', '#a47d4e', t)}"/></linearGradient>
<linearGradient id="h" x2="0" y2="1"><stop offset=".25" stop-color="{haze}" stop-opacity="0"/><stop offset="1" stop-color="{haze}"/></linearGradient></defs>
<path fill="url(#s)" d="M0 0H1240V420H0z"/><circle cx="1150" cy="86" r="24" fill="#fff3d6" opacity="{.85 - .7 * t:.2f}"/>
<g fill="{_mix('#1c4a64', '#5d4a35', t)}">{tower}{mosque}</g><path fill="url(#h)" opacity="{.18 + .8 * t:.2f}" d="M0 0H1240V420H0z"/>
<g fill="{_mix('#0b2437', '#382c22', t)}">{roofs}</g><g fill="#ffc766" opacity="{.95 - .45 * t:.2f}">{lamps}</g>
<g fill="{haze}" filter="url(#b)" opacity="{.12 + .55 * t:.2f}"><g class="d"><ellipse cx="860" cy="318" rx="330" ry="17"/><ellipse cx="250" cy="352" rx="300" ry="15"/></g><g class="d e"><ellipse cx="560" cy="372" rx="380" ry="16"/><ellipse cx="1090" cy="262" rx="240" ry="12"/></g></g>
<path fill="url(#h)" opacity="{.05 + .5 * t:.2f}" d="M0 0H1240V420H0z"/></svg>'''
    return b64encode(svg.encode()).decode()


def sky(pm, say, where):
    st.markdown(f'<div class="sky" style="background-image:url(data:image/svg+xml;base64,{skyline(pm)})"><div class="say">{escape(say)}</div>'
                f'<div class="where">{where}</div></div>', unsafe_allow_html=True)


def facts(items):
    st.markdown('<div class="facts">' + ''.join(f'<div><b>{escape(str(v))}</b>{escape(k)}</div>' for k, v in items) + '</div>', unsafe_allow_html=True)


def outcome(text, color):
    st.markdown(f'<div class="outcome" style="border-color:{color}">{text}</div>', unsafe_allow_html=True)


def gauge(name, value, cutoff, top, unit=''):
    warn = value >= cutoff
    show = (lambda v: f'{v:.0f}{unit}') if unit else (lambda v: f'{v:.2f}')
    st.markdown(f'<div class="gauge"><div class="top"><span>{escape(name)}</span><b>{"Warns" if warn else "No warning"}</b></div>'
                f'<div class="bar"><div class="fill" style="width:{min(100, 100 * value / top):.1f}%;background:{AMBER if warn else BLUE}"></div>'
                f'<div class="cut" style="left:{100 * cutoff / top:.1f}%"></div></div>'
                f'<div style="color:{MUTED};margin-top:7px">{show(value)}, warns from {show(cutoff)}</div></div>', unsafe_allow_html=True)


def table(frame, percent=(), decimals=None, highlight=None):
    decimals = decimals or {}

    def cell(column, value):
        if isinstance(value, str):
            return escape(value)
        if pd.isna(value):
            return '–'
        if column in percent:
            return f'{value:.1%}'
        return f'{value:.{decimals[column]}f}' if column in decimals else f'{value:,.0f}'
    head = ''.join(f'<th>{escape(c)}</th>' for c in frame)
    body = ''.join(f'<tr{" class=on" if row.iloc[0] == highlight else ""}>' + ''.join(f'<td>{cell(c, v)}</td>' for c, v in row.items()) + '</tr>'
                   for _, row in frame.iterrows())
    st.markdown(f'<div class="wide"><table class="t"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>', unsafe_allow_html=True)


def show(fig, height=330, legend=True, **options):
    fig.update_layout(height=height, margin=dict(t=34 if legend else 14, l=6, r=14, b=6), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                      font=dict(family='Anek Latin, sans-serif', size=15, color=INK), showlegend=legend,
                      legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0, font_size=15), hoverlabel=dict(bgcolor='white', font_family='Anek Latin, sans-serif', font_size=15))
    fig.update_xaxes(gridcolor=LINE, zeroline=False, automargin=True, tickfont_color=MUTED, title_font_color=MUTED)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, automargin=True, tickfont_color=MUTED, title_font_color=MUTED)
    return st.plotly_chart(fig, theme=None, config={'displayModeBar': False}, **options)
