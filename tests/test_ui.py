import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ui.app import build_context, load_ui_grid, make_edges, make_problem, run_search
from ui.backend import custom_mission, generated_scenario, official_mission, validate_mission
from ui.pages import analytics, assistant, mission_control
from ui.components import inject_styles
from part_c.game import ReducedDeliveryGame
from common import MEMBERS, stamp
from config import CMS_IDS, INSTANCE, INSTANCE_ID
from oel_instance import make_instance
from ui.config import PAGES


class TestSessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


class UITests(unittest.TestCase):
    def test_navigation_has_one_location_for_simulation_dispatcher_and_analytics(self):
        self.assertEqual(PAGES, ["Mission Control", "Part D: LLM Dispatcher", "Analytics"])
        self.assertEqual(len(PAGES), len(set(PAGES)))

    def test_hamna_first_in_shared_stamp_without_changing_generated_instance(self):
        self.assertEqual(MEMBERS[0], ("Hamna Mushtaq", "486820"))
        self.assertTrue(stamp().startswith("Hamna Mushtaq (486820) |"))
        self.assertEqual(INSTANCE_ID, make_instance(sorted(CMS_IDS))[0]["instance_id"])

    def test_grid_source_and_edges(self):
        grid, source = load_ui_grid()
        self.assertEqual(grid.ndim, 2)
        self.assertTrue(source)
        self.assertTrue(make_edges(grid))

    def test_official_mission_uses_checked_assignment_data(self):
        grid, start, stops, scenario_id, metadata = official_mission()
        self.assertEqual(scenario_id, INSTANCE_ID)
        self.assertEqual(start, tuple(INSTANCE["start"]))
        self.assertEqual(stops, [tuple(stop) for stop in INSTANCE["delivery_stops"]])
        self.assertEqual(grid.shape, (metadata["grid_size"], metadata["grid_size"]))
        self.assertEqual(validate_mission(grid, start, stops), [])

    def test_custom_mission_validates_cells_and_directed_reachability(self):
        _, start, stops, _, _ = official_mission()
        grid, chosen_start, chosen_stops, scenario_id, issues = custom_mission(
            start, stops[:2], one_way=True)
        self.assertFalse(issues)
        self.assertNotEqual(scenario_id, INSTANCE_ID)
        edges = make_edges(grid, scenario_id, chosen_start, chosen_stops)
        self.assertEqual(validate_mission(grid, chosen_start, chosen_stops, edges), [])
        self.assertTrue(validate_mission(grid, (-1, 0), chosen_stops))
        obstacle = tuple(map(int, np.argwhere(grid < 0)[0]))
        self.assertTrue(any("obstacle" in issue for issue in
                            validate_mission(grid, start, [obstacle])))

    def test_generated_scenario_repeats_by_seed_and_supports_one_way_routes(self):
        grid_a, start_a, stops_a, id_a = generated_scenario(3817)
        grid_b, start_b, stops_b, id_b = generated_scenario(3817)
        grid_c, start_c, stops_c, id_c = generated_scenario(3818)
        self.assertEqual(id_a, id_b)
        self.assertTrue(np.array_equal(grid_a, grid_b))
        self.assertEqual((start_a, stops_a), (start_b, stops_b))
        self.assertNotEqual((id_a, grid_a.tolist(), start_a, stops_a),
                            (id_c, grid_c.tolist(), start_c, stops_c))
        edges = make_edges(grid_a, id_a, start_a, stops_a)
        self.assertEqual(validate_mission(grid_a, start_a, stops_a, edges), [])

    def test_rival_start_uses_farthest_free_cell_with_ascending_tie_break(self):
        ctx = build_context()
        free = [tuple(cell) for cell in np.argwhere(ctx.grid >= 0)]
        distance = max(abs(cell[0] - ctx.start[0]) + abs(cell[1] - ctx.start[1])
                       for cell in free)
        expected = min(cell for cell in free
                       if abs(cell[0] - ctx.start[0]) + abs(cell[1] - ctx.start[1]) == distance)
        self.assertEqual(ctx.rival, expected)

    def test_live_search_controls_use_real_algorithms(self):
        grid = np.zeros((5, 5), dtype=int)
        for label in ("BFS", "Uniform Cost Search", "Depth-Limited Search", "Iterative Deepening Search", "Greedy Best-First", "A*"):
            result = run_search(make_problem(grid, (0, 0), [(4, 4)]), label)
            self.assertTrue(result.found, label)
        street_edges = make_edges(grid, "ui-custom", (0, 0), [(4, 4)])
        for label in ("BFS", "Uniform Cost Search", "Depth-Limited Search", "Iterative Deepening Search", "Greedy Best-First", "A*"):
            problem = make_problem(grid, (0, 0), [(4, 4)], one_way=True,
                                   fog_enabled=False, instance_id="ui-custom",
                                   allowed_edges=street_edges)
            self.assertTrue(run_search(problem, label).found, label)

    def test_twist_controls_change_the_planning_problem(self):
        grid = np.zeros((5, 5), dtype=int)
        plain = make_problem(grid, (0, 0), [(4, 4)], one_way=False, fog_enabled=False)
        twisted = make_problem(grid, (0, 0), [(4, 4)], one_way=True, fog_enabled=True)
        self.assertFalse(plain.fog_enabled)
        self.assertTrue(twisted.fog_enabled)
        self.assertIsNone(plain.allowed_edges)
        self.assertTrue(twisted.allowed_edges)

    def test_rival_type_control_changes_game_evaluation(self):
        cells = {(r, c) for r in range(5) for c in range(5)}
        values = []
        for rival_type in ("chaser", "blocker", "interceptor"):
            game = ReducedDeliveryGame(cells, (0, 0), (4, 4), [(0, 4)],
                                       rival_type=rival_type)
            values.append(game.evaluation(game.start_state))
        self.assertEqual(len(set(values)), 3)

    def test_mission_control_explains_real_rival_rules_and_live_state(self):
        ctx = build_context()
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"), patch("ui.pages.draw"):
            rendered_columns = []
            def columns(count):
                values = [MagicMock(__enter__=lambda self: self, __exit__=lambda *args: False)
                          for _ in range(count)]
                rendered_columns.extend(values)
                for value in values:
                    value.button.return_value = False
                    value.slider.side_effect = lambda label, *args, **kwargs: (
                        float(INSTANCE["slip_probability"]) if "Slip" in label
                        else int(INSTANCE["adversary_search_depth"]))
                return values
            fake_st.columns.side_effect = columns
            fake_st.expander.return_value.__enter__.return_value = MagicMock()
            fake_st.checkbox.side_effect = [True, True, True]
            fake_st.selectbox.side_effect = ["chaser", "A*"]
            fake_st.radio.side_effect = ["Official Instance", "Alpha-Beta"]
            fake_st.slider.return_value = int(INSTANCE.get("fog_radius_assumption", 4))
            fake_st.button.return_value = False
            fake_st.session_state.setdefault.return_value = {
                "agent": ctx.start, "rival": ctx.rival, "delivered": set(), "replans": 3,
                "path": [ctx.start], "planned_path": [ctx.start], "cost": 0.0,
                "finished": False, "rng": __import__("random").Random(0), "last_runtime": 0.0123,
            }
            mission_control(ctx)
        self.assertIn("Rival Strategy Analysis", repr(fake_st.expander.call_args_list))
        rendered = repr(fake_st.write.call_args_list)
        self.assertIn(str(ctx.start), rendered)
        self.assertIn(f"({int(ctx.rival[0])}, {int(ctx.rival[1])})", rendered)
        self.assertIn("Alpha-Beta", repr(fake_st.caption.call_args_list))
        self.assertIn("Last step", repr([column.metric.call_args_list
                                         for column in rendered_columns]))

    def test_mission_control_rival_analysis_shows_live_metrics_tree_and_csv_outcomes(self):
        ctx = build_context()
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"), patch("ui.pages.draw"):
            fake_st.session_state = {}
            rendered_columns = []
            def columns(count):
                values = [MagicMock() for _ in range(count)]
                rendered_columns.extend(values)
                for column in values:
                    column.button.return_value = False
                    column.checkbox.return_value = True
                    column.slider.side_effect = lambda label, *args, **kwargs: (
                        float(INSTANCE["slip_probability"]) if "Slip" in label
                        else int(INSTANCE["adversary_search_depth"]))
                return values
            fake_st.columns.side_effect = columns
            fake_st.button.return_value = False
            fake_st.radio.side_effect = ["Official Instance", "Alpha-Beta"]
            fake_st.selectbox.side_effect = ["chaser", "A*"]
            fake_st.slider.return_value = int(INSTANCE.get("fog_radius_assumption", 4))
            fake_st.expander.return_value.__enter__.return_value = MagicMock()
            mission_control(ctx)
        rendered_text = repr(fake_st.write.call_args_list)
        self.assertIn("previous_rival_position", rendered_text)
        self.assertIn("chosen_next_position", rendered_text)
        all_calls = repr([column.metric.call_args_list for column in rendered_columns])
        self.assertIn("Nodes explored", all_calls)
        svg_calls = [call for call in fake_st.markdown.call_args_list
                     if "<svg" in str(call.args[0])]
        self.assertTrue(svg_calls)
        self.assertIn("MAX", str(svg_calls[0].args[0]))
        self.assertIn("MIN", str(svg_calls[0].args[0]))
        dataframes = repr(fake_st.dataframe.call_args_list)
        self.assertIn("95% CI low", dataframes)

    def test_mission_step_run_and_reset_buttons_keep_distinct_behaviors(self):
        ctx = build_context()

        def no_route(problem):
            return SimpleNamespace(found=False, nodes_expanded=0,
                                   runtime_seconds=0.001, cost=float("inf"), path=[])

        planners = dict(__import__("ui.backend", fromlist=["PLANNERS"]).PLANNERS)
        planners["A*"] = no_route
        for clicked in ("Step", "Run mission", "Reset"):
            with self.subTest(button=clicked), \
                    patch("ui.pages.st") as fake_st, patch("ui.pages.hero"), \
                    patch("ui.pages.draw"), patch("ui.pages.PLANNERS", planners):
                call_number = 0
                def columns(count):
                    nonlocal call_number
                    call_number += 1
                    values = [MagicMock() for _ in range(count)]
                    for column in values:
                        column.button.side_effect = lambda label, **kwargs: label == clicked
                        column.checkbox.side_effect = lambda label, value=False, **kwargs: value
                        column.slider.side_effect = lambda label, *args, **kwargs: (
                            0.0 if "Slip" in label else int(INSTANCE["adversary_search_depth"]))
                    return values
                fake_st.columns.side_effect = columns
                fake_st.session_state = TestSessionState()
                fake_st.radio.side_effect = ["Official Instance", "Alpha-Beta"]
                fake_st.selectbox.side_effect = ["chaser", "A*"]
                fake_st.slider.return_value = int(INSTANCE.get("fog_radius_assumption", 4))
                fake_st.expander.return_value.__enter__.return_value = MagicMock()
                mission_control(ctx)
                mission_state = fake_st.session_state["mission_state"]
                if clicked == "Reset":
                    self.assertEqual(mission_state["agent"], ctx.start)
                    self.assertIsNone(mission_state["last_search"])
                else:
                    self.assertFalse(mission_state["last_search"]["found"])
                    self.assertTrue(mission_state["finished"])


    def test_analytics_reads_generated_research_and_reports_llm_attempts(self):
        research = Path(__file__).resolve().parents[1] / "outputs" / "research"
        results = Path(__file__).resolve().parents[1] / "results"
        required = ("part_b_search_raw.csv", "part_c_rival_raw.csv", "part_c_games_raw.csv")
        if not all((research / name).is_file() or (results / name).is_file() for name in required):
            self.skipTest("run python run_all.py to generate the experiment CSVs")
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"):
            fake_st.tabs.return_value = [MagicMock(__enter__=lambda self: self, __exit__=lambda *args: False)
                                         for _ in range(5)]
            fake_st.columns.side_effect = lambda count: [MagicMock(__enter__=lambda self: self,
                                                                    __exit__=lambda *args: False)
                                                          for _ in range(count)]
            fake_st.selectbox.side_effect = lambda label, options, **kwargs: options[0]
            fake_st.multiselect.side_effect = lambda label, options, default=None, **kwargs: default
            analytics(build_context())
        self.assertGreaterEqual(fake_st.bar_chart.call_count, 10)
        self.assertGreaterEqual(fake_st.line_chart.call_count, 2)
        figures = [call.args[0] for call in fake_st.markdown.call_args_list
                   if "analytics-figure" in str(call.args[0])]
        self.assertEqual(len(figures), 8)
        self.assertIn('viewBox="0 0 1080 620"', figures[0])
        self.assertIn('style="display:block;width:100%;height:auto"', figures[0])
        displayed_tables = repr(fake_st.dataframe.call_args_list)
        self.assertIn("A*_default_heuristic", displayed_tables)
        displayed_summary = repr(fake_st.write.call_args_list)
        self.assertIn("requests", displayed_summary)
        self.assertIn("validation", repr(fake_st.selectbox.call_args_list))
        self.assertEqual(fake_st.download_button.call_count, 1)
        headings = repr(fake_st.subheader.call_args_list)
        for expected in ("Generated terrain distribution", "Six search algorithms",
                         "Minimax and Alpha-Beta", "Gemini versus direct planner"):
            self.assertIn(expected, headings)

    def test_assistant_command_and_submit_control_are_visible(self):
        fake_interface = MagicMock()
        fake_interface.mode = "unavailable"
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"), \
                patch("ui.pages.AEGISCommandInterface", return_value=fake_interface):
            fake_st.container.return_value.__enter__.return_value = MagicMock()
            fake_st.columns.side_effect = lambda count: [MagicMock(__enter__=lambda self: self,
                                                                    __exit__=lambda *args: False)
                                                          for _ in range(count)]
            fake_st.session_state.get.return_value = None
            fake_st.button.return_value = False
            assistant(build_context())
        self.assertEqual(fake_st.text_area.call_args.args[0], "Natural-language request")
        self.assertEqual(fake_st.text_area.call_args.kwargs["height"], 105)
        self.assertEqual(fake_st.button.call_args.args[0], "Run assistant command")
        self.assertTrue(fake_st.button.call_args.kwargs["type"] == "primary")

    def test_assistant_submit_button_executes_the_dispatcher(self):
        ctx = build_context()
        fake_interface = MagicMock()
        fake_interface.mode = "gemini_langchain"
        fake_interface.models = ["configured-model"]
        fake_interface.handle.return_value = {
            "result": {"found": False, "path": []}, "model": "configured-model", "trace": []}
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"), \
                patch("ui.pages.AEGISCommandInterface", return_value=fake_interface):
            fake_st.session_state = TestSessionState(interface=fake_interface)
            fake_st.container.return_value.__enter__.return_value = MagicMock()
            fake_st.columns.side_effect = lambda count: [MagicMock() for _ in range(count)]
            fake_st.text_area.return_value = "deliver to the first stop"
            fake_st.button.return_value = True
            assistant(ctx)
        fake_interface.handle.assert_called_once_with("deliver to the first stop")

    def test_button_styles_force_readable_foreground_and_background(self):
        with patch("ui.components.st") as fake_st:
            inject_styles()
        style = fake_st.markdown.call_args.args[0]
        self.assertIn("color:#fff !important", style)
        self.assertIn("background:#176345 !important", style)
        self.assertIn("focus-visible", style)
        self.assertIn("Georgia,'Times New Roman',serif", style)
        self.assertIn("[data-testid=\"stRadio\"] p", style)
        self.assertIn("font-size:.84rem !important", style)


if __name__ == "__main__":
    unittest.main()
