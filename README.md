# HypoLoop

**Is your chest X-ray AI right for the right reason?** HypoLoop finds the concepts a medical imaging model uses, has Claude name them, and only believes an explanation once it survives hard statistical checks. Built at MomenTUM 2026 for the Chalk challenge.

## Why
On NIH ChestX-ray14, a pneumothorax model scored AUC 0.94 on cases with a chest drain but 0.77 without one ([Oakden-Rayner et al. 2020](https://arxiv.org/abs/1909.12475)): it partly learned the treatment, not the disease.

## How it works
1. **Audited model**: TorchXRayVision DenseNet features + a logistic-regression probe for pneumothorax (112,120 NIH X-rays, patient-level split).
2. **Concepts**: sparse autoencoders on the features ([HypotheSAEs](https://github.com/rmovva/HypotheSAEs)), 3 seeds.
3. **Naming**: Claude names each concept from 16 X-rays where it fires vs 16 where it doesn't.
4. **Six checks**: AUC on unseen patients, stability across seeds, Fisher test on Claude labels (Bonferroni), same effect across AP/PA, first/follow-up, sex and age, concept type, AUC with vs without the concept.
5. **Verdict**: confirmed, shortcut, unstable, context-dependent or rejected. Opus and Sonnet re-check Claude's names and labels.

## Chalk
| Job | File | What it does |
|---|---|---|
| GPU job (H100) | `chalk/gpu_jobs.py` | embeds all X-rays, trains the probe and 3 SAEs |
| Pipeline | `chalk/finish_job.py` | stages 4-8: select, name, label, check, verdict |
| Watchdog | `chalk/monitor_job.py` | checks every 10 min, tests each piece, re-runs failed stages, phone alerts |
| Night experiments | `chalk/night_job.py` | ROC by group, learning curve, PyTorch SAE sweep, random-SAE and shuffled-label baselines, seed stability |
| Drain test | `chalk/drain_job.py` | Claude labels chest drains on test X-rays; model AUC with vs without a drain |
| Mailer | `chalk/mailer_job.py` | emails every new plot as images |

State lives on a Chalk volume (`hypoloop-cache`); API keys are Chalk secrets.

## Results so far
- Audited model: test AUC **0.749** (25,592 X-rays of unseen patients); bedside AP 0.72 vs PA 0.749.
- 15 concepts proposed by SAE + Claude, **0 survived** the checks; a second model agreed with only 4 of 15 names.

## Run
```bash
pip install -r requirements.txt
python -m pytest -q tests          # no API calls
python chalk/run_gpu.py start      # GPU job on Chalk
python chalk/finish_job.py start   # stages 4-8 on Chalk
python chalk/monitor_job.py start  # watchdog
streamlit run app/app.py           # demo app
```
