# AEGIS

AEGIS is a CS-370 autonomous delivery agent project. The world is generated
from the group's CMS IDs by the instructor's `make_instance` function. Search,
adversarial planning, the Gemini dispatcher, and the Streamlit UI use that
generated world.

## Run

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_all.py
python check_all.py
python -m streamlit run app.py
```

Set `GOOGLE_API_KEY` in a local `.env` file for live Gemini commands. The key
is not stored in source control. The dispatcher does not substitute an offline
parser for the LLM. If credentials or quota are unavailable, Part D is marked
unavailable and the other experiments still complete.

## Project areas

| Area | Implementation | Evidence |
| --- | --- | --- |
| Part A world and agent model | `world/`, `part_a/` | `part_a/README.md`, `part_a/results/` |
| Part B route planning | `part_b/` | `part_b/README.md`, tests and generated research CSVs |
| Part C rival planning | `part_c/` | `part_c/README.md`, tests and generated research CSVs |
| Part D language dispatcher | `part_d/` | `part_d/README.md`, live-call logs and traces when available |
| Part E integration and evaluation | `ui/`, `experiments/`, `run_all.py` | `part_e/README.md`, `outputs/research/` and `results/` |

The required algorithms are implemented in project code. `run_all.py` runs
the Part A benchmark, the detailed Part B and Part C experiments, and the
seeded research pipeline. It writes their evidence to `part_a/results/`,
`part_b/results/`, `part_c/results/`, `outputs/research/`, and copies the
deliverables into `results/`. The research pipeline creates raw CSV data,
summary tables, eight figures, and a failure log. Seeds are derived from the
CMS IDs. Execution timings can vary between machines and runs.

The interface keeps the generated grid and lets the presenter change the
planner, slip probability, rival search depth and type, fog, one-way streets,
and the parcel-deadline rule. Mission actions call the same planners and world
movement rules as the research code.

## Streamlit layout

The sidebar has three destinations. **Mission Control** contains the official,
custom, and seeded scenario modes, Part A environment controls, Part B route
planner, and Part C rival analysis. **Part D: LLM Dispatcher** contains the
validated natural-language tools. **Analytics** contains the distinct Part A
through Part D result views and a compact experiment CSV download section.
Report downloads live in Analytics with the graphs and tables. Static module
architecture is documented here rather than shown on a separate screen.

Mission Control is the single location for live planner, fog, street, slip,
deadline, rival type, depth, and rival search engine settings. Step, Run mission,
and Reset remain separate because they advance once, continue the mission, and
restore the selected configuration respectively. The sidebar has one section
selector; the group stamp remains at the bottom of every page.

See the Part-specific READMEs for assumptions, limitations, experiment design,
and explanations suitable for a project demonstration.
