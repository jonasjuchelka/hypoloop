# HypoLoop

**Does a chest X-ray model look at the collapsed lung, or at the tube that treats it?**

![32 chest X-rays from NIH ChestX-ray14: 16 with pneumothorax, 16 with no finding](docs/img/dataset.jpg)

<sub>32 X-rays from NIH ChestX-ray14. Look at the top half: tubes, lines and ECG electrodes. A model can learn those instead of the lung.</sub>

HypoLoop audits a trained X-ray model. A sparse autoencoder splits the model's features into concepts, Claude names each concept from X-rays, and every name is tested on patients the model has never seen. I built it in one weekend at the MomenTUM hackathon (December 2026, Chalk challenge), as a first try at taking [HypotheSAEs](https://arxiv.org/abs/2502.04382) from text to medical images.

| Question | What I found |
|---|---|
| Does this model use the drain shortcut? | Yes, though less than the published case: AUC 0.79 with a drain, 0.71 without |
| Do SAE concepts replicate on new patients? | 31 of 1,024 neurons do, in all 5 patient folds |
| Can an LLM name them reliably? | Not yet. Two models agreed on 4 of 14 names |
| Does a trained SAE beat a random one? | Barely, on AUC: 0.64 vs 0.63 |

All numbers come from 112,120 X-rays, split by patient.

## The shortcut

[Oakden-Rayner et al. (2020)](https://arxiv.org/abs/1909.12475) found that a pneumothorax model on this dataset scored AUC 0.94 on patients who already had a chest drain and 0.77 on those without one. The drain is the treatment, so the model had partly learned to find the tube.

I checked whether my model does the same. Claude Opus labeled chest drains on 800 test X-rays: 57% of the pneumothorax X-rays have one, against 31% of the others. The model scores 0.79 (95% CI 0.76–0.82) on cases with a drain and 0.71 (0.67–0.76) without. It is the same direction as the paper, with a smaller gap. The drain labels are noisy: a second model agreed with 63% of them.

![AUC with vs without a drain, and SAE neurons that track drains](docs/img/drain.png)

## What a concept looks like

The sparse autoencoder rewrites the model's 1,024 features as 1,024 neurons, and only 8 may fire per X-ray, so each neuron has to stand for something specific. To name a neuron, Claude gets exactly this picture: the 16 training X-rays where it fires most and 16 where it is silent.

![Neuron 360: 16 X-rays where it fires vs 16 where it is silent](docs/img/concept_n360.jpg)

Neuron 360 had the highest AUC of the 15 neurons I picked, and it is also the neuron that best predicts the drain labels (right panel of the plot above). Claude called it "asymmetric lung opacity or pleural abnormality". It still did not pass: its AUC on new patients was 0.64, but the X-rays Claude labeled with that concept were not significantly more often pneumothorax (p = 0.25 after Bonferroni).

The first hint came before the full run. In a 6,000-image test, one of the three best pneumothorax neurons fired mostly on bedside (portable) films full of lines and wires:

![First test run: the 8 X-rays one neuron fired on most](docs/img/early_neuron.jpg)

## Which concepts hold up

I picked neurons on four patient folds and tested them on the fifth, five times. 31 neurons are linked to pneumothorax in every fold. When the strongest one (n787) fires, 30% of the X-rays show a pneumothorax, against 4.7% overall.

![SAE neurons that replicate in all 5 patient folds](docs/img/enriched.png)

The model itself is stable across folds (AUC 0.78 ± 0.01). A neuron's AUC on held-out patients matches its AUC where it was picked, so selection is not inflating the numbers. Very few neurons get past 0.60, though.

![Probe AUC per fold, and neuron AUC picked vs held-out](docs/img/cross_validation.png)

## What did not work

**My first pass rule was wrong.** I required each neuron to reach AUC 0.60 on unseen patients, and all 15 failed. A neuron that fires on 1% of X-rays cannot move AUC far from 0.5, however informative it is. The fold-by-fold odds ratios above are a fairer test.

**A trained SAE barely beat a random one on that score** (best neuron 0.642 vs 0.627). Both are far above shuffled labels (0.536), in line with [Sanity Checks for Sparse Autoencoders](https://arxiv.org/abs/2602.14111).

![Trained vs random SAE, and the shuffled-label null](docs/img/baselines.png)

**Naming is the weak link.** Claude Sonnet named the 15 neurons. Claude Opus named them again from the same grids without seeing the first names, and Claude Haiku judged whether each pair meant the same thing. They matched on 4, differed on 10, and one call failed.

## How it works

![Sparse autoencoder: 1,024 tangled features in, 1,024 concept neurons, 8 active per X-ray](docs/img/sae.png)

| Step | File | What happens |
|---|---|---|
| 1 | `pipeline/01_data.py` | 112,120 X-rays, split by patient: 73,406 train, 13,106 val, 25,592 test |
| 2 | `pipeline/02_embed.py` | [TorchXRayVision](https://github.com/mlmed/torchxrayvision) DenseNet turns each X-ray into 1,024 features; a logistic-regression probe predicts pneumothorax |
| 3 | `pipeline/03_sae.py` | HypotheSAEs TopK autoencoder, 1,024 neurons, 8 active, 3 seeds |
| 4 | `pipeline/04_select.py` | the 15 neurons that best predict pneumothorax on train |
| 5 | `pipeline/05_name.py` | Claude names each neuron from its grid |
| 6 | `pipeline/06_annotate.py` | Claude labels held-out X-rays for each named concept |
| 7 | `pipeline/07_checks.py` | AUC on new patients, Fisher test with Bonferroni, seed stability, consistency across view, sex, age and follow-up |
| 8 | `pipeline/08_verdict.py` | fixed rules decide pass or reject; Claude only writes the explanation |

## Running on Chalk

Everything heavy ran on [Chalk](https://chalk.ai) overnight, with the laptop closed. Each job is `chalk/<name>.py`; the GPU job lives in `chalk/gpu_jobs.py` and is started by `chalk/run_gpu.py`.

![Seven Chalk functions around one shared volume](docs/img/chalk.png)

<details>
<summary><b>More plots from the overnight run</b></summary>

<br>

ROC by group. Bedside (AP) films score lower than standing (PA) ones, 0.72 vs 0.75.

![ROC curves by group](docs/img/roc.png)

More training data keeps helping: test AUC goes from 0.65 with 1,000 X-rays to 0.75 with 73,406.

<img src="docs/img/learning_curve.png" width="480" alt="Probe learning curve">

A sweep with my own PyTorch SAE. Without the auxiliary loss that HypotheSAEs uses, 81–96% of its neurons die.

![SAE sweep: loss, dead neurons, best neuron AUC](docs/img/sae_sweep.png)

A second concept, named "low contrast, washed-out gray image". It is an image-quality concept, not a disease.

![Neuron 445: fires vs silent](docs/img/concept_n445.jpg)

</details>

## Repo

```
pipeline/   the 8 stages above, plus 09_review.py (not run yet)
chalk/      the Chalk jobs
app/        Streamlit app to browse the verdicts
datatest/   step 0: downloads the NIH metadata and runs the first data and model checks
tests/      36 tests, no API calls
docs/       SPEC.md (thresholds fixed before the run), RUN.md, figures
```

## Limits

- One model, one dataset, one weekend.
- The autoencoder sees pooled features, so location is lost. A thin tube covers a few of 49 image regions and gets averaged away. Training on the spatial feature map is the obvious next step.
- X-rays are 224 px. Fine findings are hard to label at that size, for an LLM and for a person.
- The 31 replicating neurons are not named or checked against the drain labels yet.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests           # 36 tests, no API calls
python datatest/00_setup_check.py   # downloads the NIH metadata and split lists
python chalk/run_gpu.py start       # GPU job on Chalk
python chalk/finish_job.py start    # naming and checks
python chalk/cv_job.py start        # cross-validation
python docs/make_figures.py         # the X-ray figures in this README
streamlit run app/app.py            # browse the verdicts
```

You need a Chalk account and the Chalk secret `ANTHROPIC_API_KEY`. Details are in [docs/RUN.md](docs/RUN.md) and [docs/SPEC.md](docs/SPEC.md).

## Credit

Built on [HypotheSAEs](https://github.com/rmovva/HypotheSAEs) (Movva, Peng, Garg, Kleinberg, Pierson), [TorchXRayVision](https://github.com/mlmed/torchxrayvision) and NIH ChestX-ray14 (used through the [Hugging Face copy](https://huggingface.co/datasets/chehablab/NIHChestXR), CC0). Written with Claude. Code under the MIT license.
