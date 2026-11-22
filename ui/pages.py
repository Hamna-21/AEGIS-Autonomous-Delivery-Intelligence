"""Streamlit page renderers. Each page calls existing AEGIS backends."""
import json
import html
import streamlit as st
import numpy as np
import random
import time

from common import stamp
from config import GRID
from part_c.game import ReducedDeliveryGame, alpha_beta, minimax
from part_d.interface import AEGISCommandInterface
from world.fog import observe
from world.transitions import is_legal_move, legal_neighbors

from .backend import (INSTANCE, PLANNERS, ROOT, read_csv, make_problem,
                      custom_mission, generated_scenario, make_edges,
                      official_mission, validate_mission)
from .config import AppContext
from .components import draw, hero


def _build_rival_game(ctx, agent_position, rival_position, target, rival_type, depth,
                      one_way):
    radius = max(4, depth + 1)
    passable = {(r, c)
                for r in range(max(0, rival_position[0] - radius),
                               min(ctx.grid.shape[0], rival_position[0] + radius + 1))
                for c in range(max(0, rival_position[1] - radius),
                               min(ctx.grid.shape[1], rival_position[1] + radius + 1))
                if ctx.grid[r, c] >= 0}
    passable.update((tuple(agent_position), tuple(rival_position)))
    edges = None
    if one_way:
        edges = {(a, b) for a, b in make_edges(
            ctx.grid, getattr(ctx, "instance_id", INSTANCE["instance_id"]),
            ctx.start, ctx.stops) if a in passable and b in passable}
    return ReducedDeliveryGame(passable, tuple(rival_position), tuple(agent_position),
                               [tuple(target)], horizon=max(4, depth + 1),
                               allowed_edges=edges, rival_type=rival_type)


def _tree_svg(tree, max_nodes=85):
    if not tree:
        return ""
    by_id = {node["id"]: node for node in tree}
    children = {}
    for node in tree:
        if node["parent"] is not None:
            children.setdefault(node["parent"], []).append(node["id"])
    ordered = []
    queue = [tree[0]["id"]]
    while queue and len(ordered) < max_nodes:
        node_id = queue.pop(0)
        ordered.append(node_id)
        queue.extend(children.get(node_id, []))
    layers = {}
    for node_id in ordered:
        depth = by_id[node_id]["remaining"]
        layers.setdefault(depth, []).append(node_id)
    max_layer = max(map(len, layers.values()))
    width = max(740, max_layer * 145)
    height = max(layers) * 92 + 80
    positions = {}
    for remaining, ids in layers.items():
        y = 40 + (max(layers) - remaining) * 92
        for i, node_id in enumerate(ids):
            positions[node_id] = (width * (i + 1) / (len(ids) + 1), y)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" style="display:block;width:100%;height:auto" role="img" aria-label="Recorded Minimax or Alpha-Beta game tree">']
    for node_id in ordered:
        node = by_id[node_id]
        parent = node["parent"]
        if parent in positions:
            x1, y1 = positions[parent]
            x2, y2 = positions[node_id]
            color = "#c65b5b" if node["kind"] == "pruned" else "#9aafa3"
            dash = ' stroke-dasharray="5 4"' if node["kind"] == "pruned" else ""
            svg.append(f'<line x1="{x1:.1f}" y1="{y1+18:.1f}" x2="{x2:.1f}" y2="{y2-18:.1f}" stroke="{color}" stroke-width="1.4"{dash}/>')
    for node_id in ordered:
        node = by_id[node_id]
        x, y = positions[node_id]
        kind = node["kind"]
        fill, stroke = ("#fff1f1", "#c65b5b") if kind == "pruned" else (("#e8f2ee", "#4c8066") if node["actor"] == "MAX" else ("#fff4df", "#bb8a37"))
        move = html.escape(str(node["action"] or "root"))
        score = "pruned" if kind == "pruned" else (f"score {node['score']:.1f}" if kind == "leaf" and node["score"] is not None else f"d={node['remaining']}")
        svg.append(f'<rect x="{x-43:.1f}" y="{y-17:.1f}" width="86" height="36" rx="7" fill="{fill}" stroke="{stroke}"/>')
        svg.append(f'<text x="{x:.1f}" y="{y-2:.1f}" text-anchor="middle" font-family="Georgia,serif" font-size="11" font-weight="700" fill="#243b31">{node["actor"]}</text>')
        svg.append(f'<text x="{x:.1f}" y="{y+11:.1f}" text-anchor="middle" font-family="Georgia,serif" font-size="9" fill="#40574c">{move} | {score}</text>')
    svg.append("</svg>")
    return "".join(svg)


def _mission_rival_analysis(ctx, state, rival_type, depth, engine, one_way, slip):
    attribution = {"team_members": stamp(), "instance_id": INSTANCE["instance_id"]}
    game = _build_rival_game(ctx, state["agent"], state["rival"], state["agent"],
                             rival_type, depth, one_way)
    search = alpha_beta if engine == "Alpha-Beta" else minimax
    decision = search(game, depth=depth, trace=True)
    baseline_nodes = minimax(game, depth=depth).stats.nodes if engine == "Alpha-Beta" else decision.stats.nodes
    nodes_pruned = max(0, baseline_nodes - decision.stats.nodes)
    legal = dict(game.legal_moves(game.start_state.agent))
    next_position = legal.get(decision.move, state["rival"])
    previous = state.get("previous_rival")

    with st.expander("Rival Strategy Analysis", expanded=False):
        st.caption("This is the rival's next strategic move from the current mission state. It is not a complete delivery route.")
        initial_distance = abs(ctx.start[0] - ctx.rival[0]) + abs(ctx.start[1] - ctx.rival[1])
        st.write(f"Rival starts at {ctx.rival}, the farthest passable cell from agent start {ctx.start}. Manhattan distance: {initial_distance}.")
        st.code("distance = |r1 - r2| + |c1 - c2|", language="text")
        st.caption("Ties use row and column order. This rule makes starting positions repeatable for strategy comparisons.")
        strategy_text = {
            "chaser": "The rival_separation feature is positive for greater Manhattan distance. In this wrapper the rival is MAX, so the current chaser score rewards moving away rather than pursuit.",
            "interceptor": "The rival_separation feature measures distance to the agent-target midpoint. With the rival as MAX, a larger midpoint distance raises this feature.",
            "blocker": "The rival_separation feature is target distance difference, using the current rival and agent positions. Its weighted contribution appears below.",
        }[rival_type]
        st.caption(f"{rival_type.title()} | {engine}: {strategy_text}")
        st.write(f"Engine: {engine} | Depth: {depth} | Rival type: {rival_type} | Slip probability: {float(slip):.0%}")
        metrics = st.columns(6)
        metrics[0].metric("Selected move", decision.move)
        metrics[1].metric("Evaluation score", f"{decision.value:.2f}")
        metrics[2].metric("Nodes explored", decision.stats.nodes)
        metrics[3].metric("Nodes pruned", nodes_pruned)
        metrics[4].metric("Cutoff branches", decision.stats.pruned_branches)
        metrics[5].metric("Search time", f"{decision.runtime_seconds * 1000:.2f} ms")
        st.write({"previous_rival_position": previous,
                  "current_rival_position": tuple(state["rival"]),
                  "chosen_next_position": tuple(next_position), **attribution})

        st.markdown("**Why this move received its score**")
        st.caption("The root is MAX in Mission Control because its game agent is initialized at the rival position. Scores below are the actual five weighted evaluation features for the current reduced-game state. The selected score is the minimax backed-up value across the searched leaves.")
        features = game.evaluation_features(game.start_state)
        feature_rows = [{"feature": name, "weight": game.weights[name],
                         "current feature value": value,
                         "weighted contribution": game.weights[name] * value,
                         **attribution} for name, value in features.items()]
        st.dataframe(feature_rows, width="stretch", hide_index=True)
        candidate_rows = [{"first move": move, "backed-up score": score,
                           "selected": move == decision.move, **attribution}
                          for move, score in decision.candidates]
        if candidate_rows:
            st.bar_chart(candidate_rows, x="first move", y="backed-up score",
                         x_label="Candidate rival move", y_label="Minimax score",
                         alt="Candidate rival moves scored by the active search algorithm")
            st.dataframe(candidate_rows, width="stretch", hide_index=True)
        st.markdown("**Recorded search tree**")
        st.caption("MAX and MIN are evaluated game turns. Leaf nodes show measured evaluation scores. Dashed red branches are moves skipped at Alpha-Beta cutoffs. The node-saved metric compares this search with Minimax on the identical state and depth.")
        if decision.stats.tree:
            st.markdown(_tree_svg(decision.stats.tree), unsafe_allow_html=True)
            if len(decision.stats.tree) > 85:
                st.caption(f"Tree view shows 85 of {len(decision.stats.tree)} captured search records; the metrics above count the full search.")

        st.markdown("**Minimax and Alpha-Beta by depth**")
        max_depth = min(6, int(INSTANCE["adversary_search_depth"]))
        cache_key = (engine, rival_type, tuple(state["agent"]), tuple(state["rival"]),
                     max_depth, bool(one_way))
        cached = state.get("rival_profile_cache")
        if cached and cached["key"] == cache_key:
            profile = cached["rows"]
        else:
            profile = []
            for search_depth in range(2, max_depth + 1):
                profile_game = _build_rival_game(ctx, state["agent"], state["rival"],
                                                 state["agent"], rival_type,
                                                 search_depth, one_way)
                mm = minimax(profile_game, depth=search_depth)
                ab = alpha_beta(profile_game, depth=search_depth)
                reduction = 100.0 * (mm.stats.nodes - ab.stats.nodes) / max(1, mm.stats.nodes)
                for item in (mm, ab):
                    profile.append({"depth": search_depth, "algorithm": item.algorithm,
                                    "selected_move": item.move, "evaluation": item.value,
                                    "nodes": item.stats.nodes,
                                    "nodes_pruned": max(0, mm.stats.nodes - ab.stats.nodes) if item.algorithm == "Alpha-Beta" else 0,
                                    "cutoff_branches": item.stats.pruned_branches,
                                    "node_reduction_percent": reduction if item.algorithm == "Alpha-Beta" else 0.0,
                                    "runtime_ms": item.runtime_seconds * 1000,
                                    **attribution})
            state["rival_profile_cache"] = {"key": cache_key, "rows": profile}
        if profile:
            st.dataframe(profile, width="stretch", hide_index=True)
            st.caption("Depth comparisons are timed live using the selected positions and rival type. Each Minimax and Alpha-Beta pair searches the same local game state and returns the same value.")
        else:
            st.info("The generated rival depth is below 2, so there is no supported depth comparison.")

        st.markdown("**Recorded game outcomes**")
        games = [row for row in _result_csv("part_c_games_raw.csv")
                 if row.get("instance_id") == INSTANCE["instance_id"]]
        if games:
            outcome_rows = []
            for condition in sorted({row.get("configuration", "unknown") for row in games}):
                subset = [row for row in games if row.get("configuration") == condition]
                for outcome in ("win", "draw", "loss"):
                    count = sum(row.get("outcome") == outcome for row in subset)
                    low, high = _wilson(count, len(subset))
                    outcome_rows.append({"configuration": condition, "outcome": outcome,
                                         "games": len(subset), "count": count,
                                         "rate": count / len(subset),
                                         "95% CI low": low, "95% CI high": high,
                                         **attribution})
            st.dataframe(outcome_rows, width="stretch", hide_index=True)
        else:
            st.info("No Part C game CSV for this instance is available. Run the Part C experiment to generate recorded outcomes.")
        st.caption(f"Search assumes deterministic actions. Simulation applies the configured {float(slip):.0%} slip probability to movement, then replans from the actual position after an unexpected move. Slip does not change the current deterministic search tree.")


def mission_control(ctx):
    hero("MISSION CONTROL", "Autonomous delivery mission", "Configure the mission, then step or run the agent and rival.")
    st.markdown("""<style>
    [data-testid="stAppViewContainer"] { background:#f3f7f4; }
    [data-testid="stMetric"] { background:#ffffff; border:1px solid #d4e2d9; border-radius:10px; padding:12px 14px; }
    [data-testid="stMetricLabel"] p { color:#486257 !important; font-size:14px !important; }
    [data-testid="stMetricValue"] { color:#173d2c !important; font-weight:700 !important; }
    [data-testid="stSlider"] label, [data-testid="stCheckbox"] label { color:#263c33 !important; font-weight:600 !important; }
    [data-testid="stRadio"] label, [data-testid="stSelectbox"] label { color:#263c33 !important; font-weight:650 !important; }
    [data-testid="stRadio"] p, [data-testid="stRadio"] span { color:#263c33 !important; }
    [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] { background:#24734d !important; }
    </style>""", unsafe_allow_html=True)
    st.subheader("Part A: World and mission configuration")
    mode = st.radio("Mission mode", ["Official Instance", "Custom Mission", "Generated Scenario"],
                    horizontal=True, key="mission_mode")
    mission_seed = None
    if mode == "Official Instance":
        try:
            mission_grid, mission_start, mission_stops, mission_id, mission_data = official_mission()
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Official instance could not be verified: {error}")
            return
    elif mode == "Generated Scenario":
        mission_seed = int(st.number_input("Reproducible scenario seed", value=0,
                                           step=1, key="mission_scenario_seed"))
        mission_grid, mission_start, mission_stops, mission_id = generated_scenario(mission_seed)
        mission_data = INSTANCE
    else:
        mission_grid, mission_data = GRID.copy(), INSTANCE
        free = [tuple(map(int, cell)) for cell in np.argwhere(mission_grid >= 0)]
        default_start = tuple(mission_data["start"])
        start_index = free.index(default_start) if default_start in free else 0
        mission_start = st.selectbox("Starting position", free, index=start_index,
                                     format_func=lambda cell: f"row {cell[0]}, column {cell[1]}",
                                     key="mission_custom_start")
        stop_options = [cell for cell in free if cell != tuple(mission_start)]
        default_stops = [tuple(stop) for stop in mission_data["delivery_stops"]
                         if tuple(stop) in stop_options]
        if not default_stops and stop_options:
            default_stops = [stop_options[0]]
        mission_stops = st.multiselect(
            "Delivery destinations", stop_options, default=default_stops,
            format_func=lambda cell: f"row {cell[0]}, column {cell[1]}",
            key="mission_custom_stops")
        mission_start = tuple(mission_start)
        mission_stops = [tuple(stop) for stop in mission_stops]
        _, mission_start, mission_stops, mission_id, _ = custom_mission(
            mission_start, mission_stops, one_way=False)

    st.markdown("**Active environment twists**")
    st.caption("Mission controls affect this run only. Official research scenarios continue to use the CMS-generated configuration.")
    active = set(mission_data["twists"])
    twist_cols = st.columns(3)
    fog_on = twist_cols[0].checkbox("Fog", value="fog_partial_observability" in active, key="mission_fog")
    one_way_on = twist_cols[1].checkbox("One-way streets", value="one_way_streets" in active, key="mission_oneway")
    deadline_on = twist_cols[2].checkbox("Parcel deadlines", value=True, key="mission_deadlines")
    fog_radius = st.slider("Fog sensing radius", 0, max(mission_grid.shape),
                           min(max(mission_grid.shape), int(mission_data.get("fog_radius_assumption", 4))),
                           key="mission_fog_radius", disabled=not fog_on)
    allowed_edges = make_edges(mission_grid, mission_id, mission_start, mission_stops) if one_way_on and mission_stops else None
    issues = validate_mission(mission_grid, mission_start, mission_stops, allowed_edges)
    if issues:
        for issue in issues:
            st.error(issue)
        return
    free_cells = [tuple(map(int, cell)) for cell in np.argwhere(mission_grid >= 0)]
    farthest_distance = max(abs(cell[0] - mission_start[0]) + abs(cell[1] - mission_start[1])
                            for cell in free_cells)
    mission_rival = min(cell for cell in free_cells
                        if abs(cell[0] - mission_start[0]) + abs(cell[1] - mission_start[1]) == farthest_distance)
    ctx = AppContext(mission_grid, tuple(mission_start), mission_rival,
                     list(mission_stops), mission_id)
    rival_options = ["chaser", "blocker", "interceptor"]
    rival_default = INSTANCE.get("adversary", "chaser")
    rival_type = st.selectbox("Rival behaviour", rival_options,
                              index=rival_options.index(rival_default), key="mission_rival_type")
    st.subheader("Part B and C: Planner and rival controls")
    status = st.columns(3)
    status[0].metric("Rival", str(rival_type).title())
    status[1].metric("Instance depth", int(INSTANCE["adversary_search_depth"]))
    status[2].metric("Instance slip", f"{float(INSTANCE['slip_probability']):.0%}")
    st.markdown("**Mission controls**")
    controls = st.columns(2)
    slip = controls[0].slider("Slip probability", 0.0, 1.0, float(INSTANCE["slip_probability"]), .01, key="mission_slip")
    depth = controls[1].slider("Rival search depth", 2, int(INSTANCE["adversary_search_depth"]), int(INSTANCE["adversary_search_depth"]), key="mission_depth")
    planner = st.selectbox("Planner", list(PLANNERS), index=5, key="mission_planner")
    rival_engine = st.radio("Rival search algorithm", ["Alpha-Beta", "Minimax"],
                            horizontal=True, key="mission_rival_engine")
    signature = (mode, mission_id, tuple(ctx.start), tuple(ctx.stops), bool(fog_on),
                 int(fog_radius),
                 bool(one_way_on), bool(deadline_on), float(slip), int(depth),
                 planner, rival_type, rival_engine)
    state = st.session_state.get("mission_state")
    if state is None or state.get("configuration_signature") != signature:
        state = {"agent": ctx.start, "rival": ctx.rival, "previous_rival": None,
                 "delivered": set(), "replans": 0, "path": [ctx.start],
                 "planned_path": [ctx.start], "cost": 0.0, "finished": False,
                 "rng": random.Random(f"{mission_id}:{mission_seed}"),
                 "last_runtime": 0.0, "last_search": None,
                 "configuration_signature": signature}
        st.session_state["mission_state"] = state
    stops_left = [s for i,s in enumerate(ctx.stops) if i not in state["delivered"]]
    def step_once():
        started = time.perf_counter()
        current_stops = [s for i,s in enumerate(ctx.stops) if i not in state["delivered"]]
        if not current_stops or state["finished"]:
            return
        edges = allowed_edges
        problem = make_problem(ctx.grid, state["agent"], current_stops,
                               one_way=one_way_on, instance_id=mission_id,
                               allowed_edges=edges, fog_enabled=fog_on,
                               fog_radius=fog_radius)
        problem.fog_enabled = fog_on
        if not deadline_on: problem.deadlines = ()
        result = PLANNERS[planner](problem)
        if not result.found:
            state["last_search"] = {"found": False, "algorithm": planner,
                                     "cost": None, "nodes": result.nodes_expanded,
                                     "runtime": result.runtime_seconds}
            state["finished"] = True
            state["error"] = "No legal route exists to the remaining delivery stops under the selected environment rules."
            return
        if len(result.path) < 2:
            if state["agent"] in current_stops:
                state["delivered"].add(ctx.stops.index(state["agent"]))
                state["planned_path"] = [state["agent"]]
                if len(state["delivered"]) == len(ctx.stops):
                    state["finished"] = True
                return
            state["finished"] = True
            state["error"] = "Planner returned no next move for the remaining mission."
            return
        state["planned_path"] = list(result.path)
        state["last_search"] = {"found": result.found, "algorithm": planner,
                                 "cost": result.cost, "nodes": result.nodes_expanded,
                                 "runtime": result.runtime_seconds}
        intended = tuple(result.path[1])
        actual = intended
        if not is_legal_move(ctx.grid, state["agent"], intended, edges):
            actual = state["agent"]
        elif state["rng"].random() < slip:
            options = [tuple(cell) for cell in legal_neighbors(ctx.grid, state["agent"], edges)]
            if options: actual = state["rng"].choice(options)
        if actual != intended: state["replans"] += 1
        state["cost"] += float(INSTANCE["terrain_cost"].get({0:"road",1:"grass",2:"mud",3:"ford"}.get(int(ctx.grid[actual]),"road"),1))
        state["agent"] = actual
        if actual in current_stops: state["delivered"].add(ctx.stops.index(actual))
        if state["agent"] == state["rival"]: state["finished"] = True; state["error"] = "Agent intercepted by rival"; return
        rival_game = _build_rival_game(ctx, state["agent"], state["rival"],
                                       state["agent"], rival_type, depth, one_way_on)
        rival_search = alpha_beta if rival_engine == "Alpha-Beta" else minimax
        rival_decision = rival_search(rival_game, depth=depth)
        rival_move = dict(rival_game.legal_moves(state["rival"])).get(rival_decision.move, state["rival"])
        state["previous_rival"] = state["rival"]
        state["rival"] = rival_move
        if state["agent"] == state["rival"]: state["finished"] = True; state["error"] = "Agent intercepted by rival"
        state["path"].append(state["agent"])
        if len(state["delivered"]) == len(ctx.stops): state["finished"] = True
        state["last_runtime"] = time.perf_counter() - started
    b1,b2,b3 = st.columns(3)
    if b1.button("Step", type="primary", key="mission_step", width="stretch"): step_once()
    if b2.button("Run mission", type="primary", key="mission_run", width="stretch"):
        for _ in range(max(1, sum(abs(a[0]-b[0])+abs(a[1]-b[1]) for a,b in zip([ctx.start]+ctx.stops,ctx.stops)) * 3)):
            if state["finished"]: break
            step_once()
    if b3.button("Reset", key="mission_reset", width="stretch"):
        st.session_state.mission_state = {"agent":ctx.start,"rival":ctx.rival,"previous_rival":None,"delivered":set(),"replans":0,"path":[ctx.start],"planned_path":[ctx.start],"cost":0.0,"finished":False,"rng":random.Random(f"{mission_id}:{mission_seed}"),"last_runtime":0.0,"last_search":None,"configuration_signature":signature}
        state = st.session_state.mission_state
    st.caption(f"Mission: {mode} | scenario: {mission_id} | Rival starts at the passable cell farthest from the selected start by Manhattan distance. Ties use row and column order.")
    m1,m2,m3,m4=st.columns(4); m1.metric("Agent",f"({state['agent'][0]}, {state['agent'][1]})"); m2.metric("Rival",f"({state['rival'][0]}, {state['rival'][1]})"); m3.metric("Replans",int(state["replans"])); m4.metric("Last step",f"{state['last_runtime']:.3f} s")
    last_search = state.get("last_search")
    if last_search:
        st.caption(f"Part B last plan: {last_search['algorithm']} | found: {last_search['found']} | cost: {last_search['cost']} | expanded: {last_search['nodes']} | search time: {last_search['runtime']:.4f} s")
    st.caption(f"Fog view: {int(observe(ctx.grid, state['agent'], fog_radius)[1].sum())} visible cells | legal exits: {len(legal_neighbors(ctx.grid, state['agent'], allowed_edges))} | slip: {float(slip):.0%}")
    if state.get("error"): st.warning(state["error"])
    elif state["finished"]: st.success("Mission complete" if len(state["delivered"]) == len(ctx.stops) else "Mission ended")
    draw(ctx.grid,state["agent"],state["rival"],stops_left,state["planned_path"],
         fog=fog_radius if fog_on else None)

    _mission_rival_analysis(ctx, state, rival_type, depth, rival_engine, one_way_on, slip)


def assistant(ctx):
    hero("PART D: LLM DISPATCHER", "Validated command interface", "Use natural-language delivery commands during the demonstration.")
    if "interface" not in st.session_state:
        st.session_state.interface = AEGISCommandInterface(grid=ctx.grid, log_path=ROOT / "outputs" / "ui_part_d_events.jsonl")
    interface = st.session_state.interface
    if interface.mode == "unavailable":
        st.warning("Gemini key not found. Add GOOGLE_API_KEY to the project-root .env file, then restart Streamlit.")
        st.code("GOOGLE_API_KEY=your-key\nGEMINI_MODEL=gemini-3-flash-preview", language="ini")
    else:
        last = getattr(interface, "last_result", None)
        st.success(f"Gemini ready | primary: {interface.models[0]}")
        if last:
            st.caption(f"Answered by {last['model']} | cache {'hit' if last['cache_hit'] else 'miss'}")
    with st.container(border=True):
        st.subheader("Delivery command")
        st.caption("Describe the route or simulation request. Results below come from validated project tools.")
        command = st.text_area(
            "Natural-language request",
            value=f"Plan a route from ({ctx.start[0]}, {ctx.start[1]}) to ({ctx.stops[0][0]}, {ctx.stops[0][1]}) using A*",
            placeholder="Example: Visit the delivery stops in order and avoid mud.",
            height=105,
            key="assistant_command_input",
        )
        if st.button("Run assistant command", type="primary", key="assistant_execute", width="stretch"):
            try:
                st.session_state.assistant_result = interface.handle(command)
            except Exception as error:
                st.error(str(error))
    result_data = st.session_state.get("assistant_result")
    if result_data:
        result = result_data["result"]
        st.divider()
        st.subheader("Delivery plan")
        st.success("Route found" if result.get("found", result.get("ok")) else "No route found")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Route cost", result.get("cost", result.get("planned_cost", "N/A")))
        m2.metric("Steps", max(0, len(result.get("path", [])) - 1) if result.get("path") else "N/A")
        m3.metric("Expanded nodes", result.get("nodes_expanded", "N/A"))
        m4.metric("Model", result_data.get("model", "N/A"))
        path = result.get("path", [])
        if path:
            draw(ctx.grid, tuple(path[0]), ctx.rival, ctx.stops, path)
            st.caption(f"Instance {result.get('instance_id', INSTANCE.get('instance_id'))} | Algorithm {result.get('algorithm', 'simulation')}")
        if path:
            st.caption("Route: " + " → ".join(f"({r}, {c})" for r, c in path))
        trace = result_data.get("trace", [])
        st.caption("Sense → Reason → Act: " + " → ".join(event["phase"] for event in trace))


def _result_csv(name):
    for folder in (ROOT / "outputs" / "research", ROOT / "results"):
        path = folder / name
        if path.is_file():
            return read_csv(path)
    return []


def _part_csv(part, name):
    for folder in (ROOT / "results" / part, ROOT / part / "results"):
        path = folder / name
        if path.is_file():
            return read_csv(path)
    return []


def _mean(values):
    return sum(values) / len(values) if values else None


def _wilson(successes, total):
    if total <= 0:
        return 0.0, 0.0
    z = 1.96
    rate = successes / total
    denom = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denom
    margin = z * ((rate * (1 - rate) / total + z * z / (4 * total * total)) ** 0.5) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _mean_ci(values):
    if not values:
        return None, None
    mean = _mean(values)
    if len(values) == 1:
        return mean, mean
    # Normal 95% interval is used for this compact on-screen descriptive view.
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    margin = 1.96 * (variance / len(values)) ** 0.5
    return mean - margin, mean + margin


def analytics(ctx):
    hero("ANALYTICS", "Research results", "Current charts and tables use generated AEGIS measurements. Missing experiments are identified explicitly.")
    st.caption(f"Instance {INSTANCE.get('instance_id', 'unknown')} | {stamp()}")
    overview_tab, world_tab, search_tab, rival_tab, llm_tab = st.tabs(
        ["Overview", "Part A: world", "Part B: search", "Part C: rival", "Part D: AI dispatcher"]
    )

    search_rows = _result_csv("part_b_search_raw.csv")
    rival_rows = _result_csv("part_c_rival_raw.csv")
    game_rows = _result_csv("part_c_games_raw.csv")
    llm_rows = _result_csv("part_d_llm_raw.csv")
    ablation_rows = _result_csv("ablation_a_star_raw.csv")
    failures = _result_csv("failure_analysis.csv")

    with overview_tab:
        st.subheader("Overall scenario results")
        if not search_rows:
            st.info("Search experiment data is missing. Run `python run_all.py` to create it.")
        else:
            configs = sorted({row["configuration"] for row in search_rows})
            algorithms = sorted({row["algorithm"] for row in search_rows})
            chosen_algorithm = st.selectbox("Scenario algorithm", algorithms, key="analytics_overview_algorithm")
            scenario_summary = []
            for config in configs:
                subset = [row for row in search_rows if row["configuration"] == config and
                          row["algorithm"] == chosen_algorithm]
                solved = [row for row in subset if row.get("found") == "True"]
                low, high = _wilson(len(solved), len(subset))
                costs = [float(row["cost"]) for row in solved if row.get("cost") not in (None, "")]
                runtimes = [float(row["runtime_seconds"]) for row in subset if row.get("runtime_seconds")]
                cost_low, cost_high = _mean_ci(costs)
                time_low, time_high = _mean_ci(runtimes)
                scenario_summary.append({
                    "configuration": config, "runs": len(subset), "solved": len(solved),
                    "success_rate": len(solved) / len(subset) if subset else 0.0,
                    "success_CI95_low": low, "success_CI95_high": high,
                    "mean_cost": _mean(costs), "cost_CI95_low": cost_low, "cost_CI95_high": cost_high,
                    "mean_runtime_seconds": _mean(runtimes), "runtime_CI95_low": time_low,
                    "runtime_CI95_high": time_high,
                })
            st.bar_chart(scenario_summary, x="configuration", y="success_rate",
                         x_label="Environment configuration", y_label="Scenario success rate",
                         alt="Observed route success rate by generated environment configuration")
            st.caption("The chart shows the measured fraction of generated routes solved. The table gives Wilson 95% intervals for success and normal 95% intervals for continuous means.")
            st.dataframe(scenario_summary, width="stretch", hide_index=True)

        if ablation_rows:
            st.subheader("Ablation: effect of heuristic guidance")
            variants = sorted({row["variant"] for row in ablation_rows})
            ablation_summary = []
            for variant in variants:
                subset = [row for row in ablation_rows if row["variant"] == variant and row.get("found") == "True"]
                nodes = [float(row["nodes_expanded"]) for row in subset]
                costs = [float(row["cost"]) for row in subset if row.get("cost")]
                ablation_summary.append({"variant": variant, "scenarios": len(subset),
                                         "mean_nodes": _mean(nodes), "mean_cost": _mean(costs)})
            st.bar_chart(ablation_summary, x="variant", y="mean_nodes", x_label="Ablation variant",
                         y_label="Mean expanded nodes", alt="Measured node counts for heuristic ablation")
            st.caption("Removing the heuristic increases search work when the measured node count is higher. Solution cost is listed to show whether route quality changed.")
            st.dataframe(ablation_summary, width="stretch", hide_index=True)

        if failures:
            st.subheader("Recorded failures")
            st.dataframe(failures[:50], width="stretch", hide_index=True)
        else:
            st.info("No failure-analysis CSV is available in the generated results.")

        graph_names = [
            "graph1_search_runtime.svg", "graph2_search_nodes.svg", "graph3_rival_nodes.svg",
            "graph4_rival_outcomes_ci.svg", "graph5_scenario_success_ci.svg",
            "graph6_ablation_nodes.svg", "graph7_ablation_cost.svg", "graph8_dispatch_success_ci.svg",
        ]
        graph_paths = []
        for name in graph_names:
            path = next((folder / name for folder in (ROOT / "outputs" / "research", ROOT / "results")
                         if (folder / name).is_file()), None)
            if path:
                graph_paths.append((name, path))
        st.subheader("Generated research figures")
        if graph_paths:
            for name, path in graph_paths:
                svg = path.read_text(encoding="utf-8")
                svg = svg.replace('<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="620">',
                                  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 620" preserveAspectRatio="xMidYMid meet" style="display:block;width:100%;height:auto">')
                svg = svg.replace('<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="640">',
                                  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 640" preserveAspectRatio="xMidYMid meet" style="display:block;width:100%;height:auto">')
                st.markdown(f'<div class="analytics-figure">{svg}</div>', unsafe_allow_html=True)
                st.caption(name.replace("_", " ").removesuffix(".svg"))
        else:
            st.info("No research figures exist yet. Run `python run_all.py`.")

    with world_tab:
        st.subheader("Generated terrain distribution")
        summary_path = ROOT / "results" / "part_a" / "world_summary.json"
        if not summary_path.is_file():
            summary_path = ROOT / "part_a" / "results" / "world_summary.json"
        benchmark = _part_csv("part_a", "cost_map_benchmark.csv")
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            terrain = summary.get("terrain_counts", {})
            distribution = [{"terrain": name.title(), "cells": int(count)} for name, count in terrain.items()]
            st.bar_chart(distribution, x="terrain", y="cells", x_label="Terrain type",
                         y_label="Grid cells", alt="Cell counts by generated terrain type")
            st.caption("Counts are loaded from the current CMS-generated world summary. Obstacles are included as a terrain category.")
            st.dataframe(distribution, width="stretch", hide_index=True)
            total = sum(int(value) for value in terrain.values())
            obstacle_count = int(terrain.get("obstacles", 0))
            left, right = st.columns(2)
            left.metric("Obstacle cells", obstacle_count)
            right.metric("Obstacle share", f"{obstacle_count / total:.1%}" if total else "N/A")
        else:
            st.info("World summary is missing. Run `python run_all.py` to generate Part A evidence.")
        if benchmark:
            vector = [float(row["vectorized_seconds"]) * 1000 for row in benchmark]
            loop = [float(row["python_loop_seconds"]) * 1000 for row in benchmark]
            times = [{"sample": int(row["sample"]), "NumPy vectorized (ms)": float(row["vectorized_seconds"]) * 1000,
                      "Python loop (ms)": float(row["python_loop_seconds"]) * 1000} for row in benchmark]
            st.subheader("NumPy and Python-loop cost-map timing")
            st.line_chart(times, x="sample", y=["NumPy vectorized (ms)", "Python loop (ms)"],
                          x_label="Benchmark sample", y_label="Execution time (milliseconds)",
                          alt="Measured cost-map execution time by implementation")
            left, right = st.columns(2)
            left.metric("Mean measured speed-up", f"{_mean([float(row['speedup']) for row in benchmark]):.2f}x")
            right.metric("Samples", len(benchmark))
            st.caption("Each point is a real benchmark sample. The speed-up is computed from the recorded loop and vectorized times.")
            st.dataframe(times, width="stretch", hide_index=True)
        else:
            st.info("Cost-map benchmark data is missing. Run `python run_all.py`.")

    with search_tab:
        st.subheader("Six search algorithms on generated scenarios")
        detailed = _part_csv("part_b", "search_algorithms.csv")
        if not search_rows:
            st.info("Part B scenario results are missing. Run `python run_all.py`.")
        else:
            config_names = ["All configurations"] + sorted({row["configuration"] for row in search_rows})
            selected_config = st.selectbox("Search configuration", config_names, key="analytics_search_config")
            alg_names = ["All algorithms"] + sorted({row["algorithm"] for row in search_rows})
            selected_alg = st.selectbox("Search algorithm", alg_names, key="analytics_search_algorithm")
            subset = [row for row in search_rows
                      if (selected_config == "All configurations" or row["configuration"] == selected_config)
                      and (selected_alg == "All algorithms" or row["algorithm"] == selected_alg)]
            summary = []
            for algorithm in sorted({row["algorithm"] for row in subset}):
                group = [row for row in subset if row["algorithm"] == algorithm]
                solved = [row for row in group if row.get("found") == "True"]
                summary.append({"algorithm": algorithm, "scenarios": len(group),
                                "solved": len(solved), "mean_nodes": _mean([float(row["nodes_expanded"]) for row in group]),
                                "mean_runtime_seconds": _mean([float(row["runtime_seconds"]) for row in group]),
                                "mean_cost": _mean([float(row["cost"]) for row in solved if row.get("cost")])})
            st.bar_chart(summary, x="algorithm", y="mean_nodes", x_label="Search algorithm",
                         y_label="Mean expanded nodes", alt="Search algorithm nodes expanded")
            st.caption("All algorithms use the same generated scenario seeds within a selected configuration. Bounded DLS and IDS may report a failed search when the solution exceeds the configured depth bound.")
            time_rows = [{"algorithm": row["algorithm"], "runtime_ms": row["mean_runtime_seconds"] * 1000}
                         for row in summary if row["mean_runtime_seconds"] is not None]
            cost_rows = [{"algorithm": row["algorithm"], "cost": row["mean_cost"]}
                         for row in summary if row["mean_cost"] is not None]
            cols = st.columns(2)
            with cols[0]:
                st.subheader("Mean execution time")
                st.bar_chart(time_rows, x="algorithm", y="runtime_ms", x_label="Algorithm",
                             y_label="Mean runtime (milliseconds)", alt="Runtime by search algorithm")
            with cols[1]:
                st.subheader("Mean solution cost")
                st.bar_chart(cost_rows, x="algorithm", y="cost", x_label="Algorithm",
                             y_label="Mean cost of solved routes", alt="Route cost by search algorithm")
            st.dataframe(summary, width="stretch", hide_index=True)

        if detailed:
            st.subheader("Peak memory on the same generated route")
            st.caption("This benchmark runs all six planners against the actual instance and the same first delivery stop. Memory is measured with tracemalloc.")
            detailed_numeric = [{**row, "nodes_expanded": int(row["nodes_expanded"]),
                                 "runtime_seconds": float(row["runtime_seconds"]),
                                 "solution_cost": float(row["solution_cost"]),
                                 "peak_memory_bytes": int(row["peak_memory_bytes"])} for row in detailed]
            st.bar_chart(detailed_numeric, x="algorithm", y="peak_memory_bytes", x_label="Search algorithm",
                         y_label="Peak Python memory (bytes)", alt="Peak traced memory by search algorithm")
            st.dataframe(detailed_numeric, width="stretch", hide_index=True)
        else:
            st.info("The detailed peak-memory comparison is missing.")

        heuristics = _part_csv("part_b", "heuristic_comparison.csv")
        if heuristics:
            st.subheader("Custom heuristic and two admissible baselines")
            heuristics_numeric = [{**row, "nodes_expanded": int(row["nodes_expanded"]),
                                   "solution_cost": float(row["solution_cost"]),
                                   "runtime_seconds": float(row["runtime_seconds"]),
                                   "peak_memory_bytes": int(row["peak_memory_bytes"])} for row in heuristics]
            st.bar_chart(heuristics_numeric, x="heuristic", y="nodes_expanded", x_label="Heuristic",
                         y_label="Expanded nodes", alt="Heuristic comparison using expanded nodes")
            st.caption("The table compares the custom multi-stop lower bound, scaled Manhattan distance, and farthest-stop distance using the same generated task.")
            st.dataframe(heuristics_numeric, width="stretch", hide_index=True)
        else:
            st.info("Heuristic comparison data is missing.")

        weighted = _part_csv("part_b", "inadmissible_heuristic.csv")
        worse = [row for row in weighted if row.get("found_worse_route") == "True"]
        if worse:
            example = max(worse, key=lambda row: float(row["cost_gap"]))
            comparison = [
                {"planner": "Optimal UCS", "cost": float(example["optimal_ucs_cost"]), "nodes": float(example["custom_astar_nodes"]),
                 "runtime_ms": float(example["custom_astar_runtime_seconds"]) * 1000},
                {"planner": f"Weighted A* (w={example['weight']})", "cost": float(example["weighted_a_star_cost"]),
                 "nodes": float(example["weighted_nodes"]), "runtime_ms": float(example["weighted_runtime_seconds"]) * 1000},
            ]
            st.subheader("Inadmissible heuristic: faster, costlier case")
            st.bar_chart(comparison, x="planner", y="cost", x_label="Planner",
                         y_label="Measured solution cost", alt="Solution cost gap from weighted A star")
            a, b, c = st.columns(3)
            a.metric("Cost gap", f"+{float(example['cost_gap']):.1f}")
            b.metric("Weighted expanded nodes", example["weighted_nodes"])
            c.metric("Custom A* expanded nodes", example["custom_astar_nodes"])
            st.metric("Heuristic weight", example["weight"])
            st.caption(f"In this measured case the weighted heuristic returned cost {example['weighted_a_star_cost']} versus optimal cost {example['optimal_ucs_cost']}. The recorded gap is {example['cost_gap']}. Lower expansions do not guarantee an optimal route.")
            st.bar_chart(comparison, x="planner", y="runtime_ms", x_label="Planner",
                         y_label="Measured runtime (milliseconds)", alt="Runtime comparison for the weighted heuristic example")
            st.caption("This runtime chart uses the same worse-route experiment row as the cost comparison above.")
            st.dataframe(comparison, width="stretch", hide_index=True)
        elif weighted:
            st.warning("The generated inadmissible-heuristic experiment contains no worse-route example. Do not infer a cost gap from this run.")
        else:
            st.info("The inadmissible-heuristic experiment has not been generated.")

        memory_rows = _part_csv("part_b", "ids_vs_astar_memory.csv")
        if memory_rows:
            st.subheader("IDS versus A* under the recorded memory limit")
            memory_numeric = [{**row, "peak_memory_bytes": int(row["peak_memory_bytes"]),
                               "memory_limit_bytes": int(row["memory_limit_bytes"]),
                               "nodes_expanded": int(row["nodes_expanded"]),
                               "runtime_seconds": float(row["runtime_seconds"])} for row in memory_rows]
            st.bar_chart(memory_numeric, x="algorithm", y="peak_memory_bytes", x_label="Algorithm",
                         y_label="Peak memory (bytes)", alt="IDS and A star measured memory use")
            st.caption(f"Memory limit: {memory_numeric[0]['memory_limit_bytes'] / (1024 * 1024):.0f} MiB. The table reports the measured peak and whether each run stayed under the limit.")
            st.dataframe(memory_numeric, width="stretch", hide_index=True)
        else:
            st.info("IDS versus A* memory results are missing.")

    with rival_tab:
        st.subheader("Minimax and Alpha-Beta by depth")
        if rival_rows:
            depth_values = sorted({int(row["depth"]) for row in rival_rows})
            selected_depths = st.multiselect("Depths to include", depth_values, default=depth_values,
                                             key="analytics_rival_depths")
            selected_rows = [row for row in rival_rows if int(row["depth"]) in selected_depths]
            profile = []
            pruning = []
            for depth in selected_depths:
                entry = {"depth": depth}
                for engine in ("Minimax", "Alpha-Beta"):
                    values = [float(row["nodes"]) for row in selected_rows
                              if int(row["depth"]) == depth and row["algorithm"] == engine]
                    entry[engine] = _mean(values)
                profile.append(entry)
                prunes = [float(row["pruning_percent"]) for row in selected_rows
                          if int(row["depth"]) == depth and row.get("pruning_percent") not in (None, "")]
                pruning.append({"depth": depth, "mean_pruning_percent": _mean(prunes)})
            st.line_chart(profile, x="depth", y=["Minimax", "Alpha-Beta"], x_label="Search depth",
                          y_label="Mean nodes expanded", alt="Minimax and alpha beta nodes by depth")
            st.caption("Alpha-Beta returns the same minimax value while pruning branches that cannot affect the final choice.")
            st.dataframe(profile, width="stretch", hide_index=True)
            st.subheader("Mean Alpha-Beta pruning")
            st.bar_chart(pruning, x="depth", y="mean_pruning_percent", x_label="Search depth",
                         y_label="Nodes pruned (percent)", alt="Alpha beta pruning percentage by depth")
            st.dataframe(pruning, width="stretch", hide_index=True)
        else:
            st.info("Rival search measurements are missing.")

        weights = _part_csv("part_c", "weight_tuning.csv")
        if weights:
            st.subheader("Evaluation-weight tuning")
            tuning = [{"weights": f"target {row['target_distance_weight']}, separation {row['rival_separation_weight']}",
                       "mean_points": float(row["mean_points"]), "wins": int(row["wins"]),
                       "draws": int(row["draws"]), "losses": int(row["losses"])} for row in weights]
            st.bar_chart(tuning, x="weights", y="mean_points", x_label="Tested weight pair",
                         y_label="Mean points per tuning game", alt="Measured evaluation-weight tuning results")
            st.caption("Each bar is the observed game score for a tested evaluation-weight pair.")
            st.dataframe(tuning, width="stretch", hide_index=True)
        else:
            st.info("Evaluation-weight tuning results are missing.")

        if game_rows:
            st.subheader("Game outcomes and slip effects")
            conditions = sorted({row["configuration"] for row in game_rows})
            outcomes = []
            slip_metrics = []
            for condition in conditions:
                subset = [row for row in game_rows if row["configuration"] == condition]
                for label in ("win", "draw", "loss"):
                    count_value = sum(row["outcome"] == label for row in subset)
                    low, high = _wilson(count_value, len(subset))
                    outcomes.append({"condition": condition, "outcome": label,
                                     "count": count_value, "games": len(subset),
                                     "rate": count_value / len(subset) if subset else 0.0,
                                     "CI95_low": low, "CI95_high": high})
                slip_metrics.append({"condition": condition, "games": len(subset),
                                     "mean_slips": _mean([float(row["slips"]) for row in subset]),
                                     "mean_replans": _mean([float(row["replans"]) for row in subset]),
                                     "mean_extra_cost": _mean([float(row["slip_extra_cost"]) for row in subset])})
            outcome_chart = []
            for condition in conditions:
                row = {"condition": condition}
                for label in ("win", "draw", "loss"):
                    match = next(item for item in outcomes
                                 if item["condition"] == condition and item["outcome"] == label)
                    row[label.title()] = match["rate"]
                outcome_chart.append(row)
            st.bar_chart(outcome_chart, x="condition", y=["Win", "Draw", "Loss"],
                         color=["#24734d", "#e5aa3a", "#c85858"],
                         x_label="Movement condition", y_label="Outcome rate",
                         alt="Win draw and loss rates with measured 95 percent intervals in table")
            st.caption("Rates use the recorded game outcomes. Wilson 95% intervals are shown in the table. Slip cost can be negative when a random move shortens a route.")
            st.dataframe(outcomes, width="stretch", hide_index=True)
            st.dataframe(slip_metrics, width="stretch", hide_index=True)
        else:
            st.info("Game outcome data is missing.")

    with llm_tab:
        st.subheader("Gemini versus direct planner")
        if not llm_rows:
            st.info("No live Gemini evaluation data is available. Run `python run_all.py` with GOOGLE_API_KEY configured. No offline parser results are substituted.")
        else:
            available = sorted({row.get("validation", "") for row in llm_rows if row.get("attempted", "True") == "True"})
            validation_profile = []
            for setting in available:
                setting_rows = [row for row in llm_rows if row.get("validation") == setting and
                                row.get("attempted", "True") == "True"]
                llm_success = sum(row.get("success") == "True" for row in setting_rows)
                direct_rows = [row for row in setting_rows if row.get("direct_success") not in (None, "")]
                direct_success = sum(row.get("direct_success") == "True" for row in direct_rows)
                llm_low, llm_high = _wilson(llm_success, len(setting_rows))
                direct_low, direct_high = _wilson(direct_success, len(direct_rows))
                validation_profile.append({
                    "validation": "On" if setting == "True" else "Off",
                    "Gemini success rate": llm_success / len(setting_rows) if setting_rows else 0.0,
                    "Gemini CI95 low": llm_low, "Gemini CI95 high": llm_high,
                    "Direct success rate": direct_success / len(direct_rows) if direct_rows else 0.0,
                    "Direct CI95 low": direct_low, "Direct CI95 high": direct_high,
                    "Gemini tool calls": sum(int(row.get("tool_calls") or 0) for row in setting_rows),
                    "Direct tool calls": sum(int(row.get("direct_tool_calls") or 0) for row in setting_rows),
                })
            st.subheader("Validation on versus off")
            st.bar_chart(validation_profile, x="validation",
                         y=["Gemini success rate", "Direct success rate"],
                         x_label="Preflight validation", y_label="Success rate",
                         alt="Measured Gemini and direct planner success with validation enabled and disabled")
            st.caption("Both settings use the same generated request set. Confidence limits and tool-call totals are included in the table.")
            st.dataframe(validation_profile, width="stretch", hide_index=True)
            selected_validation = st.selectbox("Validation setting", available,
                                               format_func=lambda value: "On" if value == "True" else "Off",
                                               key="analytics_llm_validation")
            subset = [row for row in llm_rows if row.get("validation") == selected_validation and
                      row.get("attempted", "True") == "True"]
            comparisons = []
            for label, success_key, cost_key, calls_key in (
                ("Gemini tool", "success", "cost", "tool_calls"),
                ("Direct planner", "direct_success", "direct_cost", "direct_tool_calls"),
            ):
                successes = [row for row in subset if row.get(success_key) == "True"]
                costs = [float(row[cost_key]) for row in successes if row.get(cost_key) not in (None, "")]
                success_low, success_high = _wilson(len(successes), len(subset))
                comparisons.append({"method": label, "attempted": len(subset), "successes": len(successes),
                                    "success_rate": len(successes) / len(subset) if subset else 0.0,
                                    "success_CI95_low": success_low, "success_CI95_high": success_high,
                                    "mean_success_cost": _mean(costs),
                                    "mean_tool_calls": _mean([float(row.get(calls_key) or 0) for row in subset])})
            invalid_counts = {
                "wrong tool": sum(row.get("wrong_tool") == "True" for row in subset),
                "invented arguments": sum(row.get("invented_arguments") == "True" for row in subset),
                "ignored constraints": sum(row.get("ignored_constraints") == "True" for row in subset),
                "validation rejected": sum(row.get("validation_rejected") == "True" for row in subset),
            }
            model_names = sorted({row["model"] for row in subset if row.get("model")})
            st.write({"requests": len({row.get("request_id") for row in subset}),
                      "answering models": model_names,
                      "direct outcome matches": sum(row.get("direct_planner_match") == "True" for row in subset),
                      "failure counts": invalid_counts})
            st.bar_chart(comparisons, x="method", y="success_rate", x_label="Execution path",
                         y_label="Success rate", alt="Gemini tool and direct planner success rates")
            st.caption("The direct planner executes the parsed tool arguments against the project planner. Cost uses successful requests only; call counts include unsuccessful requests too.")
            st.dataframe(comparisons, width="stretch", hide_index=True)
            cost_comparison = [{"method": row["method"], "mean_cost": row["mean_success_cost"]} for row in comparisons]
            call_comparison = [{"method": row["method"], "mean_calls": row["mean_tool_calls"]} for row in comparisons]
            cols = st.columns(2)
            with cols[0]:
                st.subheader("Successful solution cost")
                st.bar_chart(cost_comparison, x="method", y="mean_cost", x_label="Execution path",
                             y_label="Mean successful cost", alt="Successful cost for Gemini and direct planner")
            with cols[1]:
                st.subheader("Tool calls per request")
                st.bar_chart(call_comparison, x="method", y="mean_calls", x_label="Execution path",
                             y_label="Mean calls per request", alt="Tool calls per request comparison")
            st.caption("Validation comparison across settings is recorded in the experiment CSV; select On and Off to inspect each measured set.")
    with st.expander("Experiment data downloads", expanded=False):
        research_dir = ROOT / "outputs" / "research"
        csv_files = sorted(research_dir.glob("*.csv")) if research_dir.is_dir() else []
        if csv_files:
            selected_csv = st.selectbox("Research CSV", csv_files,
                                        format_func=lambda path: path.name,
                                        key="analytics_download_csv")
            st.download_button("Download selected CSV", selected_csv.read_bytes(),
                               file_name=selected_csv.name, mime="text/csv",
                               key="analytics_download_selected")
            summary_path = research_dir / "summary_tables.csv"
            if summary_path.is_file():
                st.caption("Summary table from the generated experiment pipeline.")
                st.dataframe(read_csv(summary_path), width="stretch", hide_index=True)
        else:
            st.info("No generated experiment CSVs are available yet. Run python run_all.py.")
    st.caption(stamp())


def render(page, ctx):
    {"Mission Control": mission_control,
     "Part D: LLM Dispatcher": assistant,
     "Analytics": analytics}[page](ctx)
