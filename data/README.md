# Data directory

This directory holds datasets used by the package, its tests and the research
scripts under `scripts/` and `benchmarks/`. Only three of them are installed
with the wheel (see `[tool.setuptools.package-data]` in `pyproject.toml`):

| File | Loader | Purpose |
| --- | --- | --- |
| `Swissmetro_final.csv` | `SearchLibrium.load_swiss_metro_data()` | README quick start |
| `TravelMode.csv` | `SearchLibrium.load_travel_mode_data()` | `MultinomialLogit` examples |
| `electricity.csv` | `SearchLibrium.load_electricity_data()` | mixed logit / panel examples |

These three also live under `src/SearchLibrium/data/` so they resolve after
installation (`sample_data._load_bytes`); keep the two copies in step if they
are ever updated.

Every other file here is research data. It is deliberately *not* packaged:
the wheel would otherwise carry tens of megabytes of CSVs that no installed
code path reads. Scripts and benchmarks reference these by path, so they must
stay in the repository checkout, but nothing in `src/` depends on them at
import time.

Notable ones:

- `DATA_SYNTHE_ASC.csv` — synthetic ASC panel used by the nested-logit search
  scripts (`scripts/debug/main_debug.py`, `Mode_Activity_Nested.py`).
- `SM_XX2.csv` — Swissmetro SP frame with availability, used by
  `scripts/debug/SEARCH_SM_MARIO.py`.
- `Berlin_Data.csv`, `electricity.csv` (root copy) — alternative-availability
  cycling/plan-choice frames used by `scripts/debug/check_mario_searches.py`.
- `rrm_*.csv`, `FER_NEST4.csv`, `JOINT_SWISS_FINAL.csv`, `akshay_*.csv`,
  `BSTM_*.csv`, `spdataMaaS.*` — benchmark and paper-specific inputs.
