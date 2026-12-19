# AEGIS-OEL — CS-370 requirements and verification audit

**Group:** Hamna Mushtaq (486820) | Khansa Farooq (471827) | Sara Amin (462417) | Faiza Malik (475313)

**Instance:** `64409bfc` (saved generated instance). **Review date:** 14 December 2026.

Scope: the uploaded *CS-370 AI — Open Ended Lab (OEL) Autonomous Delivery Agent Fall 2026* specification (not the semester project). The existing AEGIS-OEL repository is the only repository reviewed and edited. CityPulse-AI is outside this repository. The original generator and generated city were not changed.

## 1. Instance and requirements

The saved manifest records a 38 × 38 city, start `(26, 3)`, delivery stops `(25, 9)`, `(31, 9)`, `(1, 23)`, costs road 1, grass 3, mud 7, ford 8, obstacle density parameter 0.285, chaser rival, engine slip probability 0.11, and adversarial depth 6. The official generator produces these values using all four group IDs. There is a discrepancy between the prose describing the stop count/three IDs and the generator, which accepts a list of IDs and can generate three stops. Preserve the actual generator; ask the instructor if a different group or stop rule is required.

Statuses below distinguish inspected implementation and existing saved evidence from fresh execution. No end-to-end runtime result was obtained in this review.

| Specification item | Status | Source and evidence / remaining gap |
| --- | --- | --- |
| Three or four members, original seeded instance | Implemented | `common.py`, `config.py`, `oel_instance.py`, `results/manifest.json`; current environment cannot regenerate without NumPy. |
| Two assigned twists modify the model | Implemented | `world/fog.py`, `world/transitions.py`, `part_a/environment.py`, `part_b/search.py`; fog limits observations and directed streets restrict legal moves. Sensor radius 4 and the deterministic street rule are project assumptions. |
| Third twist, approved and unique | Partial | Parcel deadlines affect elapsed-cost state and penalties in `part_b/search.py` and mission outcomes in `ui/mission.py`. Instructor approval/uniqueness is not evidenced. Planner treats lateness as a soft cost whereas Mission Control terminates on a missed deadline; document this distinction and confirm that it matches the approved twist. |
| Identification in outputs and UI | Implemented, static inspection | All 42 files under `results/` contain the four name/ID pairs and instance ID; UI includes the group stamp. Live display/console coverage still needs runtime checking. `check_all.py` now accepts the same group in either display order. |
| A: vectorized NumPy versus loop cost map | Implemented; historical data | `world/grid.py`, `part_a.py`, `results/part_a/cost_map_benchmark.csv` contains seven paired observations. |
| A: PEAS, environment types, agent choice, reflex limitations | Documented | `part_a/README.md`, `part_a/environment.py`. |
| B: BFS, UCS, DLS, IDS, greedy and A* from scratch | Implemented | `part_b/search.py`; all six algorithms have existing raw rows. No prohibited search-library imports found in the inspected Python files. |
| B: multi-stop state, custom admissible heuristic, justification and consistency | Implemented; historical data | `part_b/search.py`, `part_b/README.md`, `results/part_b/heuristic_consistency.json`. The relaxed heuristic uses the cheapest terrain and a shortest Manhattan tour of undelivered stops. |
| B: compare two baseline heuristics and cost/node/time/memory | Implemented; historical data | `results/part_b/heuristic_comparison.csv` compares custom, nearest and farthest Manhattan variants. |
| B: inadmissible heuristic faster but worse example | Implemented; historical data | `results/part_b/inadmissible_heuristic.csv` records a higher cost with fewer nodes for weighted A*. |
| B: memory-constrained IDS versus A*, cycle avoidance | Partial | `results/part_b/ids_vs_astar_memory.csv`, `part_b/search.py`. IDS checks its current recursion path. Both measured peaks are below 64 MiB, but there is no enforced search-process memory budget and IDS did not have a smaller measured peak in this run. |
| C: reduced board, rival, Minimax and Alpha-Beta, ordering, depth study | Implemented; historical data | `part_c/game.py`, `experiments/part_c_adversarial.py`, `results/part_c/search_depths.csv` records depths 2–6. |
| C: custom evaluation using four or more features and tuned weights | Implemented; historical data | `part_c/game.py`, `results/part_c/weight_tuning.csv`. The tuning sample is small; do not claim broad generalization. |
| C: slips, replanning and extra cost, ≥30 games and 95% intervals | Implemented; historical data | `results/part_c/game_summary.csv`, `game_results.csv` in the same folder, and `results/part_c_games_raw.csv`. Separate protocols should not be merged. |
| D: real LLM, three tools and safe validation | Implemented; historical data | `part_d/interface.py` uses Gemini tool calls and checks inputs. Tools: `plan_route`, `simulate`, `observe_fog`. No hidden offline substitute. Live access not verified here. |
| D: 20 requests, direct baseline, failures and validation comparison | Partial | Historical `results/part_d_llm_raw.csv` has 20 requests in both validation conditions, but 29 of 40 rows were cached and the old direct baseline replayed model arguments. The corrected `experiments/run_all.py` runs the independently specified expected arguments, checks ordered simulations and separates task success from tool execution. Needs regeneration. The historical sample shows no demonstrated validation improvement. |
| D: two traces and sense–reason–act mapping | Historical evidence | `results/trace_1.txt`, `results/trace_2.txt`, and `part_d/README.md`. Traces show tool decisions, arguments and outcomes, not private reasoning. |
| E: working integrated UI and live parameter change | Implemented, runtime unverified | `app.py`, `ui/`. Mission Control uses actual planner, rival and movement functions. Launch and live rerun timing must be checked in a configured environment. |
| E: one-command experiments and 30 scenarios per configuration | Implemented; historical data | `run_all.py`, `experiments/run_all.py`, `results/part_b_search_raw.csv`: 900 rows, five configurations × 30 scenarios × six algorithms. |
| E: confidence intervals, ablation, failures and ethics | Implemented; historical data/documentation | `results/summary_tables.csv`, `results/ablation_a_star_raw.csv`, `results/failure_analysis.csv`, `part_e/README.md`. 30 scenarios per ablation arm. |
| E: 8–10 page IEEE report and viva/live demonstration | Not complete | Part READMEs contain material, but no final IEEE PDF was found. The live demonstration and each member's understanding require confirmation. |

## 2. Selected saved observations (not a new run)

All source records identify instance `64409bfc` and the four group members. These are measurements from the existing artifacts; do not present them as results of the corrected code until the relevant experiments have been regenerated.

| Measurement | Recorded value | Source |
| --- | --- | --- |
| Vectorized cost map speedup | 16.4–51.4× across seven observations | `results/part_a/cost_map_benchmark.csv` |
| Heuristic consistency | 1,651 states, 3,316 tested edges, 0 violations | `results/part_b/heuristic_consistency.json` |
| Heuristic comparison | All three cost 215; expanded nodes: custom 850, nearest 1,035, farthest 934 | `results/part_b/heuristic_comparison.csv` |
| Inadmissible weighted A* (weight 5) | cost 226 versus optimum 215; 114 versus 850 expanded nodes | `results/part_b/inadmissible_heuristic.csv` |
| IDS and A* measured memory | 70,504 and 67,872 bytes respectively on the one-stop task, both below 64 MiB | `results/part_b/ids_vs_astar_memory.csv` |
| Rival depth 6 | Minimax 1,349 nodes, Alpha-Beta 361; same value -9; 73.24% fewer nodes | `results/part_c/search_depths.csv` |
| Deterministic reduced games | 27 wins, 3 draws, 0 losses in 30; win 95% Wilson CI 74.38–96.54% | `results/part_c/game_summary.csv` |
| Stochastic reduced games | 27 wins, 2 draws, 1 loss in 30; 41 slip events, 25 actual changed moves/replans; paired extra cost +1.53 | `results/part_c/game_summary.csv` |
| Historical dispatcher | 16/20 successful tool executions in each condition; no observed validation improvement | `results/part_d_llm_raw.csv` |

## 3. Corrective maintenance

- `part_b/search.py`: a parcel's late penalty is only added on its first delivery, not on revisiting its already-delivered stop. Added a regression test in `tests/test_search.py`.
- `experiments/run_all.py`: independent direct-tool baseline from expected request arguments, ordered simulation requests, stricter task success, and separate tool execution success. Corrected duplicate pending rows after provider failure. Added three related assertions/tests in `tests/test_run_all.py`.
- `check_all.py`: checks all member name/ID pairs rather than rejecting equivalent stamps with a different order; requires direct-baseline provenance before accepting the new Part D evidence.
- `part_d/README.md`: labels old metrics historical and explains why the previous comparison did not prove independent task accuracy.

The generated data, generator, and existing dashboard design remain unchanged. Re-run the deadline experiments, corrected Part D benchmark, and all tests before submission. A validation challenge set and IEEE report also remain outstanding.

## 4. Fresh verification and how to run

The accessible Python executable is `C:\Python314\python.exe`. It lacks NumPy, pytest, Streamlit and python-dotenv. No local built wheels were cached. A dependency-resolution attempt (`pip install --dry-run -r requirements.txt`) returned `No matching distribution found for numpy>=1.26` from the available package index. Checks in this review:

| Check | Actual outcome |
| --- | --- |
| Syntax parsing of five changed Python files | Passed |
| Git whitespace check of changes | Passed |
| Static inspection of result identities | 42/42 saved files have correct group and instance ID |
| `python -m unittest discover -s tests -v` | Eight module import errors; no passing test count can be claimed |
| `python check_all.py` | Blocked on missing `dotenv` |
| `python run_all.py` | Blocked on missing `numpy` |
| `python -m streamlit run app.py` | Blocked on missing `streamlit` |

The earlier passing-test log is not a fresh verification of this checkout. For the full mixed unittest/pytest suite, use pytest as well as, or instead of, unittest discovery. Install from the normal user PowerShell with access to PyPI. Confirm Gemini credentials and save a copy of the historical results before rerunning: the current experiment runner replaces previous generated outputs, including prior Part D results when no API key is available.

```powershell
cd C:\Users\Dell\Desktop\AEGIS-OEL
python -m pip install -r requirements.txt
python -m pytest -v
python run_all.py
python check_all.py
python -m streamlit run app.py --server.port 8501
```

Use the local `.env` for `GOOGLE_API_KEY`; do not publish the key. To complete the viva, demonstrate an official delivery mission, change fog radius or slip probability, run again and verify that the results change based on actual legal actions. Confirm the run completes within the instructor's live-rerun time allowance.

**Verdict:** the inspected OEL largely implements Parts A–E and has substantial existing experimental evidence. It is not yet fully confirmed submission-ready: dependency access, end-to-end retesting, the corrected direct comparison and validation evidence, the memory-budget limitation, third-twist approval, and the IEEE report remain unresolved.
