# CS-370 OEL checklist

Group: Hamna Mushtaq (486820), Khansa Farooq (471827), Sara Amin (462417), Faiza Malik (475313).
Instance: 64409bfc.

| PDF requirement | Present evidence | Verification or remaining gap |
| --- | --- | --- |
| CMS-generated city and two assigned twists | Instructor generator, saved grid, fog and one-way transitions | Saved instance hash preserved |
| A: NumPy cost map and Python benchmark | world/grid.py, results/part_a | Reproduced in isolated run |
| A: PEAS, environment and agent classification | World chapter, part_a/README.md | Present |
| B: six original search algorithms and multi-stop state | part_b/search.py | Automated tests pass |
| B: heuristic proof, two baselines, consistency and inadmissible gap | part_b/README.md, results/part_b | Evidence present |
| B: IDS memory-limit comparison | results/part_b/ids_vs_astar_memory.csv | Measurements present, enforced memory cap remains unverified |
| C: Minimax, Alpha-Beta, ordering, depth comparison | part_c/game.py, Rival chapter | Tests and saved evidence present |
| C: slips, replanning, weighted evaluation, 30 games and confidence intervals | ui/mission.py, results/part_c | Reproduced, UI step and reset exercised |
| D: LLM dispatcher and three validated tools | part_d/interface.py | Implementation and recorded trials present, fresh live evaluation pending credentials |
| D: 20 requests, direct comparison, validation improvement and two traces | results/part_d_llm_raw.csv, trace files | Historical evidence present, fresh corrected evaluation required |
| E: working UI, parameters and member identities | ui/, five research chapters | Browser smoke checks passed |
| E: reproducible scenarios, intervals, ablation and failures | run_all.py, results/ | Isolated run produced 900 search, 60 game and 60 ablation rows |
| Ethics and reflection | part_e/README.md | Present |
| 8-10 page IEEE report | report/AEGIS_IEEE_Aligned.pdf | 10 pages, final content alignment needs review |
| Approved unique third twist | Parcel deadlines in search and simulation | Instructor approval must be supplied |
| All outputs stamped | stamp() helper and research attribution | Full export coverage remains unverified |
| Viva and live parameter modification | UI controls and project documentation | Team explanation and instructor assessment pending |

## Launch

Run `python -m pip install -r requirements.txt`, then `python -m streamlit run app.py`.

For Streamlit Community Cloud, select repository
`Hamna-21/AEGIS-Autonomous-Delivery-Intelligence`, branch `main`,
entry point `app.py`. Configure GOOGLE_API_KEY privately for live dispatcher
execution. Publishing the code and deploying the hosted app are separate steps.

## Verification scope

The latest complete test run passed 85 tests with two skipped.
The repository audit passed 28 checks and failed one: saved Part D evidence
does not yet demonstrate the corrected independent direct-planner baseline.
The five chapters opened in Chrome. Live A* and the solution-state inspector
worked, and mission step/reset worked. The full pipeline completed in a
temporary copy with Part D skipped because that copy had no API key.
The saved planner benchmarks matched on found status, cost, path length
and nodes expanded.
