"""Reusable visual components for the Streamlit frontend."""
import html
import streamlit as st

COLORS = {0: "#e8f2ee", 1: "#b8d8c8", 2: "#f0d9a7", 3: "#c8d8ed", -1: "#263b35"}


def inject_styles():
    st.markdown("""<style>
    :root { --ink:#24342f; --muted:#687a73; --line:#d9e4df; --green:#27664d; --paper:#f5f8f6; --panel:#ffffff; }
    .stApp { background:var(--paper); color:var(--ink); font-family:Georgia,'Times New Roman',serif; }
    html, body, .stApp { font-family:Georgia,'Times New Roman',serif; }
    [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"],
    [data-testid="stCaptionContainer"] { font-family:Georgia,'Times New Roman',serif; }
    h1,h2,h3 { color:#233d32; font-family:Georgia,'Times New Roman',serif; letter-spacing:-.025em; }
    [data-testid="stSidebar"] { background:#edf3ef; border-right:1px solid var(--line); }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
      color:#243b31 !important; opacity:1 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { border-radius:6px; padding:.35rem .5rem; color:var(--ink); }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#dcebe2; }
    .brand-mark { color:var(--green); font-weight:700; font-size:1rem; }
    .brand-sub { color:var(--muted); font-size:.62rem; line-height:1.35; }
    .hero { padding:.65rem .85rem; border:1px solid var(--line); border-radius:9px; background:var(--panel); margin-bottom:.55rem; }
    .eyebrow { color:var(--green); font-size:.6rem; text-transform:uppercase; letter-spacing:.08em; font-weight:700; }
    .hero-title { font-weight:700; font-size:1.18rem; margin:.12rem 0; color:#233d32; }
    .hero-copy { color:var(--muted); max-width:760px; font-size:.76rem; }
    .grid-svg { width:100%; max-height:600px; background:#fff; border-radius:8px; padding:.25rem; border:1px solid var(--line); }
    .analytics-figure { width:100%; max-width:100%; overflow:hidden; }
    .analytics-figure svg { display:block; width:100% !important; height:auto !important; max-width:100%; }
    .stButton > button, [data-testid="stFormSubmitButton"] button, [data-testid="stDownloadButton"] button {
      min-height:2.65rem; border:1px solid #176345 !important; border-radius:8px !important;
      background:#176345 !important; color:#fff !important; font-weight:700 !important;
      opacity:1 !important; box-shadow:0 2px 5px #173d2c20;
    }
    .stButton > button p, [data-testid="stFormSubmitButton"] button p,
    [data-testid="stDownloadButton"] button p { color:#fff !important; font-weight:700 !important; }
    .stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover,
    [data-testid="stDownloadButton"] button:hover {
      background:#104b34 !important; border-color:#104b34 !important; color:#fff !important;
      box-shadow:0 3px 9px #173d2c30; transform:translateY(-1px);
    }
    .stButton > button:focus-visible, [data-testid="stFormSubmitButton"] button:focus-visible {
      outline:3px solid #78bd98 !important; outline-offset:2px;
    }
    [data-testid="stTextArea"] textarea { color:#173d2c !important; background:#fff !important;
      border:1px solid #a9c4b4 !important; border-radius:8px !important; font-size:.84rem !important; }
    [data-testid="stTextArea"] textarea:focus { border-color:#176345 !important;
      box-shadow:0 0 0 2px #17634526 !important; }
    [data-testid="stTextArea"] label, [data-testid="stSelectbox"] label { color:#263c33 !important; font-weight:650 !important; }
    [data-testid="stTabs"] button[role="tab"] { color:#385448 !important; font-weight:650 !important; }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color:#176345 !important; border-bottom-color:#176345 !important; }
    [data-testid="stSlider"] label, [data-testid="stCheckbox"] label,
    [data-testid="stRadio"] label, [data-testid="stRadio"] p,
    [data-testid="stSelectbox"] label { color:#30483d !important; font-weight:600 !important; }
    [data-testid="stSlider"] [data-testid="stTickBar"] { color:#53685e !important; }
    [data-testid="stMetricLabel"] p { color:#3c594b !important; font-weight:600 !important; }
    [data-testid="stMetricValue"] { color:#173d2c !important; font-family:Georgia,'Times New Roman',serif !important; }
    [data-testid="stRadio"] input:checked + div { background:#176345 !important; border-color:#176345 !important; }
    [data-testid="stRadio"] label:hover { color:#173d2c !important; }
    html, body, [data-testid="stAppViewContainer"] p, [data-testid="stSidebar"] p,
    [data-testid="stWidgetLabel"] p, [data-testid="stCaption"] { font-size:.84rem !important; }
    h1 { font-size:1.55rem !important; } h2 { font-size:1.28rem !important; }
    h3 { font-size:1.05rem !important; }
    [data-testid="stMetricValue"] { font-size:1.55rem !important; }
    [data-testid="stDataFrame"] { font-size:.74rem !important; }
    [data-testid="stSlider"] [data-testid="stTickBar"] { font-size:.68rem !important; }
    [data-testid="stTabs"] button[role="tab"] { font-size:.78rem !important; padding:.35rem .55rem !important; }
    [data-testid="stExpander"] details > summary { display:flex !important; align-items:center !important;
      gap:.55rem !important; min-height:2.6rem !important; padding:.55rem .85rem !important;
      color:#24342f !important; font-family:Georgia,'Times New Roman',serif !important; }
    [data-testid="stExpander"] details > summary > span { display:flex !important;
      align-items:center !important; gap:.5rem !important; line-height:1.35 !important; }
    [data-testid="stExpander"] details > summary p { margin:0 !important; line-height:1.35 !important;
      color:#24342f !important; font-family:Georgia,'Times New Roman',serif !important; }
    [data-testid="stExpander"] details > summary svg { flex:0 0 1rem !important;
      width:1rem !important; height:1rem !important; }
    </style>""", unsafe_allow_html=True)


def hero(eyebrow, title, copy):
    st.markdown(f'<div class="hero"><div class="eyebrow">{html.escape(eyebrow)}</div><div class="hero-title">{html.escape(title)}</div><div class="hero-copy">{html.escape(copy)}</div></div>', unsafe_allow_html=True)


def draw(grid, start, rival, stops, path=(), flooded=(), fog=None):
    rows, cols = grid.shape; size = max(12, min(28, 660 // max(rows, cols)))
    mid = lambda cell: (cell[1] * size + size // 2, cell[0] * size + size // 2)
    svg = [f'<svg class="grid-svg" viewBox="0 0 {cols * size} {rows * size}">']
    for r in range(rows):
        for c in range(cols):
            color = COLORS.get(int(grid[r, c]), "#222")
            if fog is not None and max(abs(r - start[0]), abs(c - start[1])) > fog: color = "#0a120e"
            if (r, c) in flooded: color = "#1d6fa5"
            svg.append(f'<rect x="{c * size}" y="{r * size}" width="{size - 1}" height="{size - 1}" fill="{color}"/>')
    for a, b in zip(path, list(path)[1:]):
        (x1, y1), (x2, y2) = mid(a), mid(b); svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#7dffb0" stroke-width="3"/>')
    for cell, color in [(start, "#1769aa"), (rival, "#d97706")] + [(p, "#805ad5") for p in stops]:
        x, y = mid(cell); svg.append(f'<circle cx="{x}" cy="{y}" r="{size * 0.25}" fill="{color}"/>')
    svg.append("</svg>"); st.markdown("".join(svg), unsafe_allow_html=True)
    st.caption("Blue: agent | orange: rival | purple: delivery stop | green: planned route")
