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
    st.set_page_config(page_title="AEGIS | The Living City", layout="wide")
    inject_styles()
    ctx = build_context()
    st.markdown('<header class="atlas"><small>AEGIS / CS-370</small><h1>The Living City</h1><p>An experiment in autonomous decision-making.</p></header>', unsafe_allow_html=True)
    st.caption(f"Instance {ctx.instance_id} | {stamp()}")
    chapters = ["01 The World", "02 The Search", "03 The Rival", "04 The Dispatcher", "05 The Evidence"]
    chapter = st.radio("Research chapters", chapters, horizontal=True, label_visibility="collapsed")
    page = PAGES[chapters.index(chapter)]
    if chapter == chapters[-1]:
        section = st.radio("Research record", ["Experiment results", "Mission playback"], horizontal=True)
        page = "Analytics" if section == "Experiment results" else PAGES[4]
    render(page, ctx)
    st.caption(stamp() + f" | instance_id: {INSTANCE['instance_id']}")


if __name__ == "__main__":
    main()


__all__ = ["INSTANCE", "make_edges", "make_problem", "load_ui_grid", "plan",
           "read_csv", "run_search", "build_context", "main"]
