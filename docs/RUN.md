# HypoLoop: run order (after the Chalk GPU job)

**Fully on Chalk (lid closed):** `python chalk/finish_job.py start` queues stages 4-8 on Chalk; it waits for the GPU job, then runs them. Morning: `python chalk/finish_job.py fetch` then `streamlit run app/app.py`. The table below is the manual route.

**Overnight watchdog:** `python chalk/monitor_job.py start` queues a Chalk job that checks progress every 10 min, tests every new piece (chunks, probe/SAE results, outputs, pytest), has Opus/Sonnet re-check Claude's names and labels, re-runs stages 4-8 if they fail, and pushes alerts to the ntfy app (topic printed at start). Morning: `python chalk/monitor_job.py fetch` (writes logs/monitor_report.md).

**Drain test (hypothesis-driven):** `python chalk/drain_job.py start` (Claude labels chest drains on 800 test X-rays; model AUC with vs without a drain; SAE neurons that track drains; Sonnet re-checks 100 labels).

**Night experiments:** `python chalk/night_job.py start` (ROC curves by group, probe learning curve, PyTorch SAE sweep, seed stability; each plot goes to ntfy as an image). Each call pauses itself before Chalk's ~75-min limit; run `start` again to continue. Morning: `python chalk/night_job.py fetch` (unpacks into night/).

**Mailer:** `python chalk/mailer_job.py start` emails every new plot in night/ as images (needs Chalk secret GMAIL_APP_PASSWORD).

Every command from `~/hypoloop` with `conda activate hypoloop`. Each step is light for the Mac.

| # | Command | Needs | Writes |
|---|---|---|---|
| 0 | `pip install -q -r requirements.txt` | once | packages |
| 1 | `python chalk/run_gpu.py fetch` | GPU job finished | data/probe.npy, runs/acts_seed*.npy |
| 2 | `python pipeline/04_select.py` | 1 | out/neurons.csv |
| 3 | `python pipeline/05_name.py` | `.env` with ANTHROPIC_API_KEY | out/grids/, out/concepts.json |
| 4 | `streamlit run app/label_gold.py` (optional, 10 min) | 3 | out/gold.csv |
| 5 | `python pipeline/06_annotate.py` | Chalk secret ANTHROPIC_API_KEY (or `HYPO_LOCAL=1`) | out/annotations.parquet |
| 6 | `python pipeline/07_checks.py` | 5 | out/checks.csv |
| 7 | `python pipeline/08_verdict.py` | 6 | out/verdicts.json |
| 8 | `streamlit run app/app.py` | 7 | the demo |
| 9 | `python chalk/eval.py` | 4 | Chalk evaluation run |
| 10 | `cd chalk_features && cp ../datatest/chalk.yaml . && chalk apply && python upload.py` | 7 | Chalk features |

Keys: create `.env` yourself with one line `ANTHROPIC_API_KEY=...`; never paste it into a chat.
Tests: `python -m pytest -q tests` (14 tests, no API calls).
