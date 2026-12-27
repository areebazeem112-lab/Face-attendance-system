"""
ui.py - Look and feel of the Streamlit app.

Everything visual lives here: the stylesheet, the page header, KPI cards, badges,
callouts, empty states, result cards and styled tables. app.py only calls these
helpers, so the design can be changed in one place.

No business logic and no database access in this file.
"""

import html
from typing import Iterable, Optional

import pandas as pd
import streamlit as st

# (text colour, soft background) per tone
TONES = {
    "blue": ("#1D4ED8", "#E8EFFE"),
    "green": ("#15803D", "#E4F5EA"),
    "amber": ("#B45309", "#FEF0D9"),
    "red": ("#B91C1C", "#FDE8E8"),
    "grey": ("#475569", "#EDF0F5"),
    "violet": ("#6D28D9", "#EEE8FD"),
}

# value shown in a table cell -> tone
STATUS_TONES = {
    "PRESENT": "green", "OK": "green", "MATCH": "green",
    "LATE": "amber", "AT RISK": "amber", "AMBIGUOUS": "amber", "LOW_QUALITY": "amber",
    "SHORTAGE": "red", "UNKNOWN": "red", "SPOOF": "red", "ABSENT": "red",
    "NO CLASS DAYS": "grey",
}

CSS = """
<style>
:root {
  --navy: #0F2147; --blue: #2563EB; --ink: #0F1B33; --muted: #64748B;
  --line: #E3E8F2; --bg: #F4F6FB;
}

/* ---------- base ---------- */
html, body, .stApp, button, input, textarea, select {
  font-family: "Segoe UI", "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
}
.stApp { background: var(--bg); color: var(--ink); }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stToolbarActions"], #MainMenu, footer { display: none !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarCollapseButton"] {
  display: flex !important; visibility: visible !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] { color: var(--navy); }
.block-container { padding-top: 1.6rem; padding-bottom: 3.5rem; max-width: 1240px; }
h1, h2, h3 { letter-spacing: -0.01em; color: var(--ink); }
h3, [data-testid="stMarkdownContainer"] h3 { font-size: 1.12rem !important; font-weight: 700; margin-top: 1.1rem; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { background: var(--navy); border-right: none; }
section[data-testid="stSidebar"] .block-container, section[data-testid="stSidebar"] > div { padding-top: 1.4rem; }
section[data-testid="stSidebar"] * { color: #D3DDF3; }
.brand { display: flex; align-items: center; gap: .75rem; padding: .2rem .25rem 1.1rem .25rem; }
.brand .logo { width: 42px; height: 42px; flex: 0 0 42px; border-radius: 12px; font-size: 1.35rem;
  background: linear-gradient(135deg, #3B82F6, #1D4ED8); display: flex; align-items: center; justify-content: center;
  box-shadow: 0 6px 14px rgba(29, 78, 216, .45); }
.brand .t1 { color: #FFFFFF !important; font-weight: 700; font-size: .95rem; line-height: 1.25; }
.brand .t2 { color: #8FA4D0 !important; font-size: .74rem; margin-top: .1rem; }
.nav-caption { color: #7F93BF !important; font-size: .7rem; font-weight: 700; letter-spacing: .09em;
  text-transform: uppercase; padding: 0 .35rem .35rem .35rem; }
section[data-testid="stSidebar"] [role="radiogroup"] { gap: .2rem; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] {
  width: 100%; padding: .62rem .85rem; border-radius: 10px; cursor: pointer; transition: background .15s; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover { background: rgba(255, 255, 255, .08); }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {
  background: var(--blue); box-shadow: 0 6px 14px rgba(37, 99, 235, .35); }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] * { color: #FFFFFF; font-weight: 600; }
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p { font-size: .94rem; margin: 0; }
.side-foot { color: #7F93BF !important; font-size: .72rem; line-height: 1.5; padding: .2rem .35rem; }
section[data-testid="stSidebar"] hr { border-color: rgba(255, 255, 255, .12); }
section[data-testid="stSidebar"] [data-testid="stExpander"] { background: rgba(255, 255, 255, .05);
  border: 1px solid rgba(255, 255, 255, .1); border-radius: 12px; }
section[data-testid="stSidebar"] [data-testid="stExpander"] details,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary { background: transparent !important; }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary * { color: #FFFFFF !important; font-weight: 600; }
section[data-testid="stSidebar"] .stButton > button { background: rgba(255, 255, 255, .08); color: #FFFFFF;
  border: 1px solid rgba(255, 255, 255, .15); width: 100%; }

/* ---------- page header ---------- */
.page-head { display: flex; align-items: center; gap: 1rem; margin: .1rem 0 1.5rem 0; }
.page-head .icon { width: 50px; height: 50px; flex: 0 0 50px; border-radius: 15px; font-size: 1.5rem;
  background: linear-gradient(135deg, #2563EB, #1E40AF); display: flex; align-items: center;
  justify-content: center; box-shadow: 0 8px 18px rgba(37, 99, 235, .28); }
.page-head h1 { font-size: 1.7rem; font-weight: 750; color: var(--ink); margin: 0; padding: 0; line-height: 1.2; }
.page-head p { color: var(--muted); margin: .2rem 0 0 0; font-size: .95rem; }
.section-title { font-size: 1.02rem; font-weight: 700; color: var(--ink); margin: .1rem 0 .7rem 0; }
.section-sub { color: var(--muted); font-size: .85rem; margin: -.45rem 0 .8rem 0; }

/* ---------- cards ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] { background: #FFFFFF; border: 1px solid var(--line);
  border-radius: 16px; box-shadow: 0 1px 2px rgba(15, 23, 42, .04); }
.kpi { display: flex; align-items: center; gap: .9rem; background: #FFFFFF; border: 1px solid var(--line);
  border-radius: 16px; padding: 1rem 1.1rem; box-shadow: 0 1px 2px rgba(15, 23, 42, .04); min-height: 104px; }
.kpi .chip { width: 46px; height: 46px; flex: 0 0 46px; border-radius: 13px; font-size: 1.25rem;
  display: flex; align-items: center; justify-content: center; }
.kpi .label { font-size: .68rem; color: var(--muted); font-weight: 700; text-transform: uppercase; letter-spacing: .05em; }
.kpi .value { font-size: 1.75rem; font-weight: 750; color: var(--ink); line-height: 1.15; }
.kpi .hint { font-size: .76rem; color: var(--muted); margin-top: .05rem; }

.badge { display: inline-block; padding: .16rem .62rem; border-radius: 999px; font-size: .72rem;
  font-weight: 700; letter-spacing: .04em; white-space: nowrap; }
.callout { border-radius: 12px; padding: .85rem 1.05rem; font-size: .91rem; line-height: 1.55; border: 1px solid; margin: .2rem 0 .6rem 0; }
.callout.warn { background: #FFF8E8; border-color: #F4DEA6; color: #6B4A06; }
.callout.info { background: #EEF4FF; border-color: #CFDDFB; color: #1E3A8A; }
.callout.danger { background: #FEF0F0; border-color: #F6CACA; color: #7F1D1D; }
.callout.good { background: #EBF8F0; border-color: #BFE6CD; color: #14532D; }
.callout ul { margin: .35rem 0 0 1.1rem; padding: 0; }
.empty { text-align: center; padding: 2.4rem 1rem; color: var(--muted); background: #FFFFFF;
  border: 1.5px dashed #C9D4E8; border-radius: 16px; }
.empty .big { font-size: 2.1rem; }
.empty .t { font-weight: 700; color: var(--ink); margin-top: .35rem; }
.empty .d { font-size: .9rem; margin-top: .2rem; }

.result { display: flex; align-items: center; gap: 1rem; background: #FFFFFF; border: 1px solid var(--line);
  border-left-width: 5px; border-radius: 14px; padding: .85rem 1.1rem; margin: .5rem 0;
  box-shadow: 0 1px 2px rgba(15, 23, 42, .04); }
.result .avatar { width: 48px; height: 48px; flex: 0 0 48px; border-radius: 50%; font-weight: 800; font-size: 1.05rem;
  display: flex; align-items: center; justify-content: center; }
.result .name { font-weight: 700; font-size: 1.05rem; color: var(--ink); }
.result .meta { color: var(--muted); font-size: .85rem; margin-top: .1rem; }
.result .right { margin-left: auto; text-align: right; }

.step { display: flex; gap: .8rem; align-items: flex-start; margin: .55rem 0; }
.step .n { width: 28px; height: 28px; flex: 0 0 28px; border-radius: 50%; background: #E8EFFE; color: #1D4ED8;
  font-weight: 800; font-size: .85rem; display: flex; align-items: center; justify-content: center; }
.step .tx { color: var(--ink); font-size: .93rem; line-height: 1.5; }
.chips span { display: inline-block; background: #EDF1FA; color: #1E3A8A; border-radius: 999px; padding: .25rem .75rem;
  margin: 0 .35rem .4rem 0; font-size: .82rem; font-weight: 600; }

/* ---------- widgets ---------- */
button[data-baseweb="tab"] { font-weight: 600; padding: .65rem 1rem; }
div[data-baseweb="tab-list"] { gap: .2rem; border-bottom: 1px solid var(--line); }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  border-radius: 10px; font-weight: 600; padding: .5rem 1.15rem; }
div[data-baseweb="input"], div[data-baseweb="select"] > div, div[data-baseweb="textarea"] { border-radius: 10px; }
[data-testid="stFileUploaderDropzone"] { border-radius: 14px; background: #F8FAFE; border: 1.5px dashed #BFCDE6; }
[data-testid="stExpander"] { border-radius: 12px; border: 1px solid var(--line); background: #FFFFFF; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
[data-testid="stImage"] img { border-radius: 12px; }
[data-testid="stAlert"] { border-radius: 12px; }

/* ---------- login ---------- */
.login-wrap { text-align: center; margin: 3.5rem 0 1.2rem 0; }
.login-wrap .logo { width: 64px; height: 64px; margin: 0 auto .9rem auto; border-radius: 18px; font-size: 2rem;
  background: linear-gradient(135deg, #3B82F6, #1D4ED8); display: flex; align-items: center; justify-content: center;
  box-shadow: 0 10px 24px rgba(29, 78, 216, .35); }
.login-wrap h1 { font-size: 1.5rem; font-weight: 750; margin: 0; }
.login-wrap p { color: var(--muted); margin: .3rem 0 0 0; }
</style>
"""


def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Small HTML pieces
# --------------------------------------------------------------------------
def badge(text: str, tone: str = "grey") -> str:
    fg, bg = TONES.get(tone, TONES["grey"])
    return f'<span class="badge" style="color:{fg};background:{bg}">{esc(text)}</span>'


def page_header(icon: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="page-head"><div class="icon">{icon}</div>'
        f'<div><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div></div>', unsafe_allow_html=True)


def section_title(text: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-title">{esc(text)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{esc(subtitle)}</div>', unsafe_allow_html=True)


def kpi_card(label: str, value, icon: str, tone: str = "blue", hint: str = "") -> None:
    fg, bg = TONES.get(tone, TONES["blue"])
    hint_html = f'<div class="hint">{esc(hint)}</div>' if hint else ""
    st.markdown(
        f'<div class="kpi"><div class="chip" style="background:{bg};color:{fg}">{icon}</div>'
        f'<div><div class="label">{esc(label)}</div><div class="value">{esc(value)}</div>{hint_html}</div></div>',
        unsafe_allow_html=True)


def callout(kind: str, body_html: str) -> None:
    """kind: warn | info | danger | good. `body_html` is trusted HTML (escape user data with esc())."""
    st.markdown(f'<div class="callout {kind}">{body_html}</div>', unsafe_allow_html=True)


def empty_state(icon: str, title: str, text: str = "") -> None:
    st.markdown(f'<div class="empty"><div class="big">{icon}</div><div class="t">{esc(title)}</div>'
                f'<div class="d">{esc(text)}</div></div>', unsafe_allow_html=True)


def initials(name: Optional[str]) -> str:
    parts = [p for p in (name or "?").split() if p]
    return "".join(p[0] for p in parts[:2]).upper() or "?"


def result_card(tone: str, avatar: str, title: str, meta: str, badge_text: str, right: str = "") -> None:
    fg, bg = TONES.get(tone, TONES["grey"])
    right_html = f'<div class="right">{esc(right)}</div>' if right else ""
    st.markdown(
        f'<div class="result" style="border-left-color:{fg}">'
        f'<div class="avatar" style="background:{bg};color:{fg}">{esc(avatar)}</div>'
        f'<div><div class="name">{esc(title)}</div><div class="meta">{esc(meta)}</div></div>'
        f'<div class="right">{badge(badge_text, tone)}'
        f'{"<div class=meta>" + esc(right) + "</div>" if right else ""}</div></div>',
        unsafe_allow_html=True)


def steps(items: Iterable[str]) -> None:
    body = "".join(f'<div class="step"><div class="n">{i}</div><div class="tx">{text}</div></div>'
                   for i, text in enumerate(items, start=1))
    st.markdown(body, unsafe_allow_html=True)


def chips(items: Iterable[str]) -> None:
    st.markdown('<div class="chips">' + "".join(f"<span>{esc(i)}</span>" for i in items) + "</div>",
                unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def _cell_style(value) -> str:
    tone = STATUS_TONES.get(str(value).upper())
    if not tone:
        return ""
    fg, bg = TONES[tone]
    return f"background-color:{bg};color:{fg};font-weight:700;text-align:center"


def show_table(df: pd.DataFrame, status_cols: Iterable[str] = (), percent_col: Optional[str] = None,
               height: Optional[int] = None) -> None:
    """Show a DataFrame with coloured status cells and an optional % progress bar column."""
    status_cols = [c for c in status_cols if c in df.columns]
    data = df
    if status_cols:
        styler = df.style
        apply_cells = getattr(styler, "map", None) or styler.applymap     # pandas >= 2.1 / older
        data = apply_cells(_cell_style, subset=status_cols)
    config_map = {}
    if percent_col and percent_col in df.columns:
        config_map[percent_col] = st.column_config.ProgressColumn(
            percent_col, min_value=0, max_value=100, format="%.1f%%")
    kwargs = {"hide_index": True, "column_config": config_map}
    if height:
        kwargs["height"] = height
    st.dataframe(data, **kwargs)
