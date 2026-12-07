# HypoLoop

Spec: docs/SPEC.md. Environment: `conda activate hypoloop` (Python 3.12), run everything from `~/hypoloop`.

# Commands
- Run a stage: `python pipeline/01_data.py` (each stage prints a short summary and writes logs/<stage>.log)
- Smoke mode: `HYPO_SMOKE=1 python pipeline/02_embed.py` (500 images)
- Tests: `python -m pytest -q tests` ; one file: `python -m pytest -q tests/test_01_data.py`

# Gotchas
- HF labels are integers; 8 = Pneumothorax (see LABELS in pipeline/common.py).
- NIH metadata CSV and split lists are in datatest/ (downloaded by datatest/00_setup_check.py).
- Never print arrays or tables to the console; write them to data/ or out/.
- Keys live in .env (ANTHROPIC_API_KEY); never print them.
