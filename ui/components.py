"""Reusable visual components for the Streamlit frontend."""
import html
import streamlit as st
from world.fog import visible_mask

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
    [data-testid="stExpander"] details > summary { display:flex !important; align-items:center !important;
      gap:.55rem !important; min-height:2.6rem !important; padding:.55rem .85rem !important;
      color:#24342f !important; font-family:Georgia,'Times New Roman',serif !important; }
    [data-testid="stExpander"] details > summary > span { display:flex !important;
      align-items:center !important; gap:.5rem !important; line-height:1.35 !important; }
    [data-testid="stExpander"] details > summary p { margin:0 !important; line-height:1.35 !important;
      color:#24342f !important; font-family:Georgia,'Times New Roman',serif !important; }
    [data-testid="stExpander"] details > summary svg { flex:0 0 1rem !important;
      width:1rem !important; height:1rem !important; }
    .stApp { background:#F4F0E6; color:#202520; }
    .atlas { border-top:4px solid #202520; border-bottom:1px solid #78866B; padding:1rem 0; }
    .atlas small,.eyebrow,.st-key-cell_readout { font-family:Consolas,monospace; letter-spacing:.09em; }
    .atlas h1 { font:normal clamp(2.6rem,7vw,5.3rem)/1 Georgia,serif !important; padding:.3rem 0; }
    .atlas p,.stApp [data-testid="stMarkdownContainer"] p { font-family:system-ui,sans-serif; }
    .hero { background:transparent; border:0; border-left:4px solid #C65D3B; border-radius:0; }
    .grid-svg { background:#D5D0C5; border-radius:0; }
    </style>""", unsafe_allow_html=True)


def hero(eyebrow, title, copy):
    st.markdown(f'<div class="hero"><div class="eyebrow">{html.escape(eyebrow)}</div><div class="hero-title">{html.escape(title)}</div><div class="hero-copy">{html.escape(copy)}</div></div>', unsafe_allow_html=True)


def draw(grid, start, rival, stops, path=(), flooded=(), fog=None,
         executed_path=(), search_windows=(), allowed_edges=None):
    path = [tuple(cell) for cell in path]
    executed_path = [tuple(cell) for cell in executed_path]
    stops = [tuple(cell) for cell in stops]
    rows, cols = grid.shape; size = max(12, min(28, 660 // max(rows, cols)))
    mid = lambda cell: (cell[1] * size + size // 2, cell[0] * size + size // 2)
    known = visible_mask(grid.shape, start, fog) if fog is not None else None
    svg = [f'<svg class="grid-svg" viewBox="0 0 {cols * size} {rows * size}">']
    svg.append('<defs><pattern id="grass" width="8" height="8" patternUnits="userSpaceOnUse"><path d="M2 6l2-3" stroke="#78866b"/></pattern><pattern id="mud" width="6" height="6" patternUnits="userSpaceOnUse"><circle cx="3" cy="3" r="1" fill="#996842"/></pattern><pattern id="ford" width="8" height="6" patternUnits="userSpaceOnUse"><path d="M0 3q2-2 4 0t4 0" fill="none" stroke="#497e85"/></pattern></defs>')
    for r in range(rows):
        for c in range(cols):
            color = COLORS.get(int(grid[r, c]), "#222")
            if fog is not None and max(abs(r - start[0]), abs(c - start[1])) > fog: color = "#0a120e"
            if (r, c) in flooded: color = "#1d6fa5"
            svg.append(f'<rect x="{c * size}" y="{r * size}" width="{size - 1}" height="{size - 1}" fill="{color}"/>')
            pattern = {1:"grass", 2:"mud", 3:"ford"}.get(int(grid[r,c]))
            if pattern and (known is None or known[r,c]):
                svg.append(f'<rect x="{c*size}" y="{r*size}" width="{size-1}" height="{size-1}" fill="url(#{pattern})"/>')
    for center, radius, color in search_windows:
        top = max(0, int(center[0]) - int(radius))
        left = max(0, int(center[1]) - int(radius))
        bottom = min(rows - 1, int(center[0]) + int(radius))
        right = min(cols - 1, int(center[1]) + int(radius))
        width = max(0, (right - left + 1) * size - 3)
        height = max(0, (bottom - top + 1) * size - 3)
        svg.append(f'<rect x="{left * size + 1}" y="{top * size + 1}" width="{width}" height="{height}" fill="none" stroke="{color}" stroke-width="2.5" stroke-dasharray="7 4" pointer-events="none"/>')
    if allowed_edges is not None:
        edge_set = {(tuple(a), tuple(b)) for a, b in allowed_edges}
        svg.append('<defs><marker id="street-arrow" markerWidth="5" markerHeight="5" refX="4" refY="2.5" orient="auto"><path d="M0,0 L5,2.5 L0,5 Z" fill="#455d53"/></marker></defs>')
        for source in sorted({a for a, _ in edge_set}):
            directed = sorted(target for a, target in edge_set
                              if a == source and (target, source) not in edge_set)
            if not directed:
                continue
            target = directed[0]
            (x1, y1), (x2, y2) = mid(source), mid(target)
            svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#455d53" stroke-width="1.2" marker-end="url(#street-arrow)" pointer-events="none"/>')
    for a, b in zip(executed_path, executed_path[1:]):
        (x1, y1), (x2, y2) = mid(a), mid(b)
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#176345" stroke-width="3.5" stroke-linecap="round"/>')
    for a, b in zip(path, path[1:]):
        (x1, y1), (x2, y2) = mid(a), mid(b)
        provisional = known is not None and (not known[a] or not known[b])
        color = "#c18416" if provisional else "#12a36c"
        dash = ' stroke-dasharray="4 4"' if provisional else ""
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="3" stroke-linecap="round"{dash}/>')
    for cell, color in [(start, "#1769aa"), (rival, "#d97706")]:
        x, y = mid(cell); svg.append(f'<circle cx="{x}" cy="{y}" r="{size * 0.25}" fill="{color}"/>')
    visited_stops = list(dict.fromkeys(cell for cell in path if cell in stops))
    delivery_order = visited_stops + [cell for cell in stops if cell not in visited_stops]
    for number, cell in enumerate(delivery_order, start=1):
        x, y = mid(cell)
        radius = size * 0.43
        font_size = max(8, min(12, size * 0.58))
        svg.append(f'<circle cx="{x}" cy="{y}" r="{radius:.1f}" fill="#805ad5" stroke="#ffffff" stroke-width="1.6"/>')
        svg.append(f'<text x="{x}" y="{y + font_size * 0.34:.1f}" text-anchor="middle" font-family="Georgia,serif" font-size="{font_size:.1f}" font-weight="700" fill="#ffffff">{number}</text>')
    svg.append("</svg>"); st.markdown("".join(svg), unsafe_allow_html=True)
    if len(path) > 1 or len(executed_path) > 1:
        legend = "Blue dot: current agent | orange dot: rival | numbered purple badges: delivery stops | solid green: traveled path | solid teal: planned through visible cells | dashed amber: provisional plan through fog."
    else:
        legend = "Blue dot: current agent | orange dot: rival | numbered purple badges: delivery destinations in configured order | teal line: planned path when available."
    if allowed_edges is not None:
        legend += " Small arrows show a one-way street direction."
    st.caption(legend + " Coordinates are zero-based (row, column). Cell colors show terrain; dark cells are obstacles or hidden by fog.")
