# HypoLoop

What does a chest X-ray model actually look at when it predicts a collapsed lung?

HypoLoop takes a trained model, splits its internal features into concepts with a sparse autoencoder, lets an LLM name each concept, and then tests every name against patients the model has never seen. I built it at the MomenTUM hackathon (December 2026, Chalk challenge) as an attempt to bring [HypotheSAEs](https://arxiv.org/abs/2502.04382) from text to medical images.

## The problem

On NIH ChestX-ray14, a pneumothorax classifier scored AUC 0.94 on patients who already had a chest drain and 0.77 on patients without one ([Oakden-Rayner et al., 2020](https://arxiv.org/abs/1909.12475)). The drain is the treatment. The model had partly learned to find the tube.

## What I found

All numbers are from 112,120 X-rays with patient-level splits.

**1. The drain shortcut shows up in this model too.** Claude Opus labeled chest drains on 800 test X-rays. The probe scores AUC 0.79 on pneumothorax cases with a drain and 0.71 on cases without (95% CI 0.76–0.82 vs 0.67–0.76). The labels are noisy: a second model agreed on 63% of them.

**2. 31 of 1,024 SAE neurons are linked to pneumothorax in all five patient folds.** When the strongest one fires, 30% of the X-rays show a pneumothorax, against 4.7% overall.

![Neurons that replicate across folds](docs/img/enriched.png)

**3. Naming the neurons is the weak part.** Two LLMs looked at the same images and agreed on 4 of 14 concept names.

**4. I chose the wrong score at first.** My first run required each neuron to reach AUC 0.60 on unseen patients, and 15 of 15 failed. A neuron that fires on 1% of images cannot move AUC far from 0.5, however informative it is. Cross-validation with odds ratios (point 2) gave a different picture.

**5. A trained SAE barely beat a random one on that same AUC score** (0.64 vs 0.63), in line with [Sanity Checks for Sparse Autoencoders](https://arxiv.org/abs/2602.14111).

![Model AUC by group, drain test, SAE sweep](docs/img/results.png)

## How it works

![Sparse autoencoder sketch](docs/img/sae.png)

1. **Model.** A pretrained DenseNet ([TorchXRayVision](https://github.com/mlmed/torchxrayvision)) turns each X-ray into 1,024 pooled features. A logistic-regression probe on top predicts pneumothorax (AUC 0.78 ± 0.01 in 5-fold cross-validation, 0.75 on the official NIH test split).
2. **Concepts.** Sparse autoencoders (1,024 neurons, 8 active per image, 3 seeds) rewrite those features.
3. **Names.** Claude sees 16 X-rays where a neuron fires and 16 where it does not, and describes the difference.
4. **Tests.** Held-out patients, stability across seeds, a Fisher test on LLM labels with Bonferroni correction, consistency across view, sex, age and follow-up status.

## Chalk

Everything heavy ran on Chalk, overnight, with the laptop closed.

![Chalk jobs](docs/img/chalk.png)

| Job | File | What it does |
|---|---|---|
| `pipeline_job` | `chalk/gpu_jobs.py` | H100: embeds all X-rays, trains the probe and three SAEs |
| `finish_job` | `chalk/finish_job.py` | selects, names, labels, checks |
| `monitor_job` | `chalk/monitor_job.py` | checks every 10 minutes, re-runs failed stages, sends phone alerts |
| `night_job` | `chalk/night_job.py` | ROC by group, learning curve, PyTorch SAE sweep, random baselines |
| `drain_job` | `chalk/drain_job.py` | the drain test |
| `cv_job` | `chalk/cv_job.py` | patient-level cross-validation and the enrichment test |
| `mailer_job` | `chalk/mailer_job.py` | emails each new plot |

The jobs share one Chalk volume for checkpoints, so each can resume after a crash. API keys are Chalk secrets.

## Limits

- One model, one dataset, one weekend.
- The SAEs see pooled features, so location is lost. A thin tube covers a few of 49 image regions and is averaged away. Training on the spatial feature map is the obvious next step.
- X-rays are 224 px. Fine findings are hard to label at that size, for an LLM and for a person.
- The 31 replicating neurons are not named or checked against the drain labels yet.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests           # 36 tests, no API calls
python chalk/run_gpu.py start       # GPU job
python chalk/finish_job.py start    # naming and checks
python chalk/cv_job.py start        # cross-validation
streamlit run app/app.py            # browse the verdicts
```

You need a Chalk account and the secret `ANTHROPIC_API_KEY`. More detail is in [docs/RUN.md](docs/RUN.md) and [docs/SPEC.md](docs/SPEC.md).

## Credit

Built on [HypotheSAEs](https://github.com/rmovva/HypotheSAEs) (Movva, Peng, Garg, Kleinberg, Pierson) and NIH ChestX-ray14. Written with Claude.
