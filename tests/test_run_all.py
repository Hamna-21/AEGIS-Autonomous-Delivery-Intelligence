import csv
import tempfile
import unittest
from pathlib import Path

from experiments.run_all import ci95, game_for_seed, generated_request_cases, team_fields
from config import GRID, INSTANCE


class ResearchPipelineTests(unittest.TestCase):
    def test_confidence_interval_and_team_metadata(self):
        low, high = ci95([1, 0, 1, 1])
        self.assertLessEqual(low, 0.75)
        self.assertGreaterEqual(high, 0.75)
        self.assertIn("team_members", team_fields())
        self.assertIn("cms_ids", team_fields())

    def test_csv_round_trip_shape(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raw.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["seed", "team_members"])
                writer.writeheader(); writer.writerow({"seed": 1, "team_members": team_fields()["team_members"]})
            with path.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["seed"], "1")
            self.assertTrue(rows[0]["team_members"])

    def test_dispatcher_cases_use_live_instance_and_all_tools(self):
        cases = generated_request_cases()
        self.assertEqual(len(cases), 20)
        self.assertEqual({row["expected_tool"] for row in cases},
                         {"plan_route", "simulate", "observe_fog"})
        start = tuple(INSTANCE["start"])
        self.assertIn(f"({start[0]},{start[1]})", cases[0]["request"])

    def test_research_rival_uses_a_local_window_of_the_generated_grid(self):
        game = game_for_seed(12)
        self.assertLess(len(game.passable), GRID.size)
        self.assertEqual(game.start_state.agent, tuple(INSTANCE["start"]))
        self.assertEqual(game.rival_type, INSTANCE["adversary"])
        self.assertIn(game.targets[0], game.passable)


if __name__ == "__main__":
    unittest.main()
