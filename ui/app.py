"""AEGIS Streamlit application shell."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = str(Path(__file__).resolve().parent)
sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != Path(UI_DIR)]
sys.path.insert(0, str(ROOT))

import streamlit as st
import numpy as np

from common import MEMBERS, stamp
from config import CMS_IDS
from oel_instance import make_instance
from ui.backend import (INSTANCE, make_edges, make_problem, load_ui_grid, plan,
                        read_csv, run_search)
from ui.components import inject_styles
from ui.config import AppContext, PAGES
from ui.pages import render


def build_context():
    instance, grid = make_instance(CMS_IDS)
    start = tuple(instance["start"])
    stops = [tuple(stop) for stop in instance["delivery_stops"]]
    free_cells = [tuple(cell) for cell in np.argwhere(grid >= 0)]
    farthest = max(abs(cell[0] - start[0]) + abs(cell[1] - start[1])
                   for cell in free_cells)
    rival = min(cell for cell in free_cells
                if abs(cell[0] - start[0]) + abs(cell[1] - start[1]) == farthest)
    from ui import backend
    backend.INSTANCE = instance
    backend.INSTANCE_ID = instance["instance_id"]
    return AppContext(grid, start, rival, stops)


def main():
    st.set_page_config(page_title="AEGIS", page_icon="◈", layout="wide")
    inject_styles()
    ctx = build_context()
    st.sidebar.markdown('<div class="brand-mark">◈ AEGIS</div><div class="brand-sub">AUTONOMOUS DELIVERY<br>INTELLIGENCE</div>', unsafe_allow_html=True)
    st.sidebar.markdown('<span class="pill">ONLINE</span><span class="pill">LOCAL WORLD MODEL</span>', unsafe_allow_html=True)
    page = st.sidebar.radio("OEL sections", PAGES)
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Project team**")
    for name, cms_id in MEMBERS:
        st.sidebar.caption(f"{name} | CMS ID: {cms_id}")
    st.sidebar.caption(f"Instance ID: {ctx.instance_id}")
    render(page, ctx)
    st.caption(stamp() + f" | instance_id: {INSTANCE['instance_id']}")


if __name__ == "__main__":
    main()


__all__ = ["INSTANCE", "make_edges", "make_problem", "load_ui_grid", "plan",
           "read_csv", "run_search", "build_context", "main"]
