# HypoLoop X-ray: spec

**Goal.** Find what a chest X-ray model uses to predict pneumothorax, name each visual concept, and test whether it is medicine or a shortcut. Demo target: rediscover the chest-drain shortcut (Oakden-Rayner et al. 2020) on NIH ChestX-ray14 without being told.

**Data.** `chehablab/NIHChestXR` (Hugging Face, 224 px, 112,120 images, labels 0-14, 8 = Pneumothorax) joined with `Data_Entry_2017_v2020.csv` (view AP/PA, follow-up). Image file name = `f"{patient_id:08d}_{scan_id:03d}.png"`. Official NIH `test_list.txt` is the test split (patient-wise); train_val is split 85/15 by patient into train/val. Ages over 100 are dropped.

**Data test findings (Sat 20:28).** 5,302 pneumothorax images (1,487 patients). Pneumothorax share: first scans 0.87%, follow-ups 6.19%; PA first 0.68%, PA follow-up 8.04%. CheXpert DenseNet has a Pneumothorax output, AUC 0.687 on 256 images; 26 images/s on MPS.

**Audited model.** TorchXRayVision `densenet121-res224-chex` backbone (1,024 features per image) plus its pneumothorax output; optionally a probe trained on NIH train labels (decided after `03_feasibility.py`).

**Compute rule.** Heavy work never runs on the Mac. `chalk/run_gpu.py` runs embeddings (all 112K), the 3 SAEs (M=1024, K=8) and the probe on Chalk GPUs and writes the same files as stages 2-3; local `02_embed.py` / `03_sae.py` are fallbacks only. Feasibility (6,000 images): probe AUC 0.75 vs CheXpert-as-is 0.64, so the probe is the audited model.

## Stages (each: script -> files -> test -> summary of at most 15 lines in logs/)

| # | Script | Writes | Done when |
|---|---|---|---|
| 1 | pipeline/01_data.py | data/meta.parquet | no patient in two splits; subset holds every pneumothorax image |
| 2 | pipeline/02_embed.py | data/emb.npy, data/score.npy, data/emb_rows.npy | no NaN; resumable; test AUC printed |
| 3 | pipeline/03_sae.py | runs/sae_seed{0,1,2}/ | R2, dead share < 20%, K active per row |
| 4 | pipeline/04_select.py | out/neurons.csv (top 15) | planted-signal test passes |
| 5 | pipeline/05_name.py | out/grids/, out/concepts.json | valid JSON per neuron |
| 6 | pipeline/06_annotate.py | out/annotations.parquet | Chalk eval accuracy >= 80% on 50 gold labels |
| 7 | pipeline/07_checks.py | out/checks.csv | unit tests with known answers |
| 8 | pipeline/08_verdict.py | out/verdicts.json | deterministic rules |
| 9 | app/app.py | Streamlit, 3 screens | screenshots checked |

## Checks per concept (thresholds fixed before the run)
1. Unseen patients: neuron AUC on test > 0.6.
2. Seed stability: matching neuron (activation correlation > 0.5) in >= 2 of 3 seeds.
3. Downstream annotation: Claude's yes/no labels predict pneumothorax, Fisher p < 0.05 after Bonferroni.
4. Context shift: same effect sign in AP, PA, first scan, follow-up, F, M, age bands (groups with >= 30 positives).
5. Concept type (Claude): disease/anatomy vs device/treatment vs artifact.
6. Does it matter: model AUC on positives with vs without the concept (report only).

Verdict order: rejected (fails 1 or 3) -> unstable (fails 2) -> shortcut (type is device/treatment/artifact, or effect > 3x larger in follow-up or AP) -> context-dependent (fails 4) -> confirmed.

## Chalk jobs
Features (`@features class XRay`, `ChalkClient().multi_upload_features(df)`), Function (`@chalkcompute.function` annotate, `.defer` + `chalkcompute.gather`), Evaluation (`DatasetClient().upload`, `Evaluation.create(..., scorers=[exact_match])`), MCP (`chalk mcp configure-claude`).

## Rules
Scripts print <= 15 lines, details go to files. Cache everything. Smoke run (500 images) before full run. Keys only in `.env`.
