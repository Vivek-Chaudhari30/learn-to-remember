# learn-to-remember

Teaching a small open model (`Qwen/Qwen3-1.7B`, chosen by the M3 probe) to **use a text memory well** with a hand-written GRPO + LoRA loop. The memory is a notes index over a synthetic company workspace, imperfect on purpose. The model decides which notes to read, whether to trust them, and when to fall back to the raw files. Reward = correctness + format bonus − λ · tokens read.

Successor to [GRPO-Zero](https://github.com/Vivek-Chaudhari30/GRPO-Zero), which provides the GRPO engine. Inspired by Engram's [*Learning in a world of notes*](https://engram.com/blog/learning-in-a-world-of-notes).

- Design spec: [`docs/PROJECT.md`](docs/PROJECT.md)
- Decision log (every design choice, dated, with its reason): [`docs/DECISIONS.md`](docs/DECISIONS.md)
- Measured numbers: [`docs/RESULTS.md`](docs/RESULTS.md); every RQ table with CIs and paired tests: [`results/report.md`](results/report.md)

## Status

**Done.** All code (M0–M6) is written and tested, and the full experiment ran on one RTX A6000 (bf16) from 2026-11-25 to 2026-11-29: probe, base-model baselines (7 evals), an overfit check, five training runs of 200 steps, and 13 evals of the trained models. A 21-hour stop in the middle (an accidental Ctrl-C in the tmux window) was resumed from the last checkpoint.

| Milestone | Measured |
|---|---|
| M0–M2: GRPO core, workspace, tools, reward, oracle | oracle 98.7–100% on eval (the task is solvable) |
| M3: rollout, eval harness, model probe, baselines | Qwen3-1.7B passes the probe (Qwen2.5-1.5B does not); base model 34.5% on company A with notes |
| M4: multi-turn GRPO training | main run 34.5 → 39.6% (+5.1 points, paired p = 0.006) |
| M5: experiments 3–6 | see the table below |
| M6: figures, analysis notebook, write-up | `figures/`, this README |

## The question

Can a small model learn, from reward alone, *how to use* a notes index: look up the right note, notice when a note is missing or out of date, fall back to the raw files only then, and read no more than it needs?

**Short answer: partly.** GRPO training made the model more accurate (+5 points with notes, +3 without), mostly by getting much better at multi-step questions. It did not learn to use the notes *better than the raw files*, the cost penalty did not cut reading, and transfer to the unseen company is only suggestive.

### What training improved (GPU run, RTX A6000)

![What GRPO training improved](figures/headline_improvement.png)

Each bar is the paired change in eval accuracy, trained model minus the untrained Qwen3-1.7B, on the same questions (company A: 293, company B: 300). Orange bars have a 95% CI that excludes 0. The biggest gain is on multihop questions, which nearly doubled. On the unseen company B the gain points the same way, but its CI touches 0.

![Main training run](figures/train_main_accuracy.png)

The main run (notes v3, λ = 0.2) over its 200 steps. These are the training batches, so they are noisy. Fraction correct rose from 0.22 over the first 10 steps to 0.36 over the last 20; held-out accuracy went from 34.5% to 39.6%. Every other run's curves are in [`figures/`](figures/INDEX.md).

How to read the numbers: every number is greedy decoding on the full eval sets (company A: 293 questions, company B: 300), with 95% bootstrap CIs over questions. Comparisons between runs are paired on the same questions, with a bootstrap CI on the difference and an exact McNemar p for accuracy. A difference counts only when its CI excludes 0. "Points" are accuracy percentage points.

| | Question | Hypothesis (spec) | Result | Supported? |
|---|---|---|---|---|
| RQ1 | Do notes and GRPO training add up? | notes + training > notes only > base, and notes + training > training without notes | training helps (+5.1 with notes, +3.1 without); notes do not help, before or after training | partly |
| RQ2 | Can a cost penalty buy efficiency without losing accuracy? | a moderate λ cuts tokens read by ≥30% for ≤2 points of accuracy | λ = 0.2 reads +1.6% vs λ = 0; λ = 0.5 reads −2.7%; accuracy within noise | no |
| RQ3 | Does the skill survive notes drift? | trained on v0 beats base on v1–v3; retraining on v3 helps only a little | trained on v0 is not better than base on any version | no |
| RQ4 | Strategy or memorization? | trained on company A transfers to unseen company B | +2.7 [+0.0, +5.3], p = 0.077 | not shown |
| RQ5 | Which behaviors change? | more file fallback on gap/stale questions, narrower lookups, fewer zero-lookup answers | multihop 11.7 → 21.7%; fewer runs out of turns; file fallback on gap questions went *down* | mostly no |

### RQ1: notes × training

![RQ1](figures/rq1_notes_x_training.png)

| company A, accuracy % [95% CI] | no notes | notes (v3) |
|---|---|---|
| base model | 38.2 [33.1, 43.7] | 34.5 [29.0, 39.9] |
| trained (λ = 0.2) | 41.3 [35.8, 46.8] | 39.6 [34.1, 45.7] |

- **Training helps.** With notes: +5.1 points [+2.0, +8.5], p = 0.006, the clearest result in the study. Without notes: +3.1 [+0.3, +5.8], p = 0.049.
- **Notes do not help this model.** The untrained model is 3.8 points worse with notes ([−10.2, +2.7], not significant), and after training the notes run is still 1.7 points behind the no-notes run ([−8.5, +5.5]). With notes the base model is far better on `lookup` questions (48 → 87%), but it trusts the notes on `gap` and `stale` questions when it should check the raw files (gap 60 → 38%, stale 52 → 17%). Training did not undo that trade.

### RQ2: the cost penalty

![RQ2](figures/rq2_cost_tradeoff.png)

| run (company A, notes v3) | accuracy % | tokens read / question |
|---|---|---|
| base | 34.5 [29.0, 39.9] | 710 [677, 745] |
| trained λ = 0 | 38.2 [32.8, 43.7] | 677 [646, 710] |
| trained λ = 0.2 | 39.6 [34.1, 45.7] | 689 [660, 718] |
| trained λ = 0.5 | 38.9 [33.4, 44.7] | 659 [628, 690] |

The hypothesis is not supported. Against λ = 0, λ = 0.2 read +1.6% [−1.0, +4.3] and λ = 0.5 read −2.7% [−5.2, +0.0], far from a 30% cut, and accuracy did not change significantly. Two likely reasons, neither tested here: the base model already reads about as much as the oracle (710 vs 682 tokens per question), so a 30% cut would mean reading less than the oracle needs; and in this reward the reading cost is small next to correctness (about 0.035 at λ = 0.2 for a typical 700-token trajectory, vs 1.0 for a right answer).

### RQ3: notes drift

![RQ3](figures/rq3_drift.png)

| accuracy %, company A | v0 | v1 | v2 | v3 |
|---|---|---|---|---|
| base | 23.9 | 28.3 | 34.8 | 34.5 |
| trained on v0 | 24.9 | 28.3 | 34.8 | 37.5 |
| trained on v3 | 23.2 | 27.6 | 33.1 | 39.6 |

Not supported. Training on the v0 notes did not beat the base model on any notes version (largest: +3.1 on v3, [−0.3, +6.5], p = 0.11), and its own training accuracy barely moved (27.8% over the first 10 steps, 30.2% over the last 20). The v3-trained model is best on v3 but no better than base on the older versions. No difference in this table is significant.

### RQ4: transfer to the unseen company B

![RQ4](figures/rq4_transfer.png)

Base 32.7% [27.7, 38.3]. Trained on company A with v3 notes: 35.3% (+2.7 [+0.0, +5.3], p = 0.077). Trained with v0 notes: 34.7% (+2.0 [−0.3, +4.3], p = 0.18). Both point the same way as the company A gains, but neither CI excludes 0, so transfer is not shown.

### RQ5: what changed in behavior

![RQ5](figures/rq5_behavior_by_qtype.png)

| accuracy %, company A, v3 | lookup | multihop | aggregate | gap | stale |
|---|---|---|---|---|---|
| base | 86.7 | 11.7 | 17.0 | 38.3 | 16.7 |
| trained | 90.0 | 21.7 | 18.9 | 43.3 | 21.7 |
| paired Δ | +3.3, p = 0.63 | **+10.0** [+3.3, +18.3], p = 0.031 | +1.9, p = 1 | +5.0, p = 0.45 | +5.0, p = 0.38 |

- **The gain is mostly multihop.** It nearly doubled; every other type moved by an amount within noise. With 5 question types tested, p = 0.031 would not survive a multiple-comparison correction, so read it as the strongest signal rather than a settled result.
- **Fewer wasted turns.** Trajectories that hit the 6-call limit without answering fell from 51 to 22 of 293, and repeated identical calls fell from 0.08 to 0.02 per question (unpaired CIs [0.03, 0.13] vs [0.00, 0.04]).
- **Slightly less reading:** −3.1% tokens [−6.2, −0.1], −0.1 lookups per question.
- **The fallback hypothesis is not supported.** On `gap` questions the trained model used the raw files *less* (−6.7 points [−13.3, −1.7]); on `stale` questions the change was +5.0 [−5.0, +15.0]. Zero-lookup answers were already 0% for the base model, so there was nothing to reduce.

### Caveats

- One model, one seed per run, one synthetic workspace. Every training run is 200 steps.
- The overfit sanity check reached 0.614 (gate 0.8); the gate was overridden after reading the log, because the two questions it could not fit were ones the base model never solved (see `docs/DECISIONS.md`, 2026-11-27).
- The advantage is not divided by the group std (Dr. GRPO). This was changed after the first overfit check collapsed (`docs/incidents/2026-11-26-overfit-collapse/`). Every reported run uses the same setting.
- The v0-notes run had one step (169) with KL 1,521 and gradient norm 1.1 × 10⁵. Gradient clipping (norm 1.0) bounded the update, and the next step was back to KL 0.004; its KL panel in `figures/train_v0_l0.2.png` is dominated by that spike.

## Setup

**Workspace.** A seeded generator builds a fictional company (people, projects, events, documents). Notes summarize it in four versions: v0 (sparse, old) to v3 (current, but still imperfect: ~90% coverage, a snapshot slightly before the last events, some truncation). Five question types: `lookup` (the notes have it), `multihop`, `aggregate`, `gap` (the notes lack it) and `stale` (the notes are out of date). Company A (seed 0) is for training and eval; company B (seed 1) is eval only.

**Tools.** `search_notes`, `read_note`, `search_files` (with an optional date filter), `read_file`, `answer`. Every tool output counts toward tokens read.

**Training.** Multi-turn GRPO with LoRA:
- G = 8 trajectories per question, 8 questions per step, 200 steps, lr 1e-5;
- k3 KL to the frozen reference (the adapter switched off), PPO clip 0.2;
- a loss mask on the model-sampled tokens only;
- trajectories keep the exact sampled token ids (no re-tokenization);
- log-probs are computed in checkpointed chunks, so long contexts fit in GPU memory.

## Reproducing

Dev setup (Mac / CPU, plumbing only; nothing larger than 0.5B runs locally):

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
.venv/bin/python -m pytest -q
```

Workspace (rebuilt from the seed; generated files are gitignored, the eval sets are committed):

```bash
.venv/bin/python scripts/generate_workspace.py
```

GPU runs: the whole experiment runs on one CUDA GPU with two commands. The full guide is [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

```bash
bash scripts/setup_server.sh
```

```bash
bash scripts/run_all.sh probe
```

```bash
MODEL=<probe choice> bash scripts/run_all.sh
```

The first command is the one-time setup. The second runs the tests, a memory check and the model probe; choose the model from its verdict. The third runs everything else in order: baselines, drift baseline, M4 (timing, gated overfit check, main run) and M5 (experiments 3–6), then the report, the figures and `gpu_results.zip`. It is resumable: after an interruption, run the same command again. The Kaggle notebooks (`notebooks/kaggle_m3/m4/m5.ipynb`) remain as a fallback for T4s, but all runs in one study must use the same GPU type and dtype.

After copying each run's result folder into `results/`:

```bash
.venv/bin/python scripts/make_report.py
```

```bash
.venv/bin/python scripts/make_figures.py
```

`make_report.py` writes `results/report.md` (the RQ tables with CIs and paired tests). `make_figures.py` writes `figures/*.png`. Anything missing shows as "not run". `notebooks/analysis.ipynb` shows the same figures and tables, plus paired base-vs-trained trajectory examples picked by a fixed rule.

## Layout

```
src/learn_to_remember/
  workspace/      generator, notes builder, questions
  env/            tools, BM25, parsing, prompt, episode;  reward.py, oracle.py
  grpo/           core (advantages, loss, chunked log-probs), rollout, train loop
  eval.py         metrics + bootstrap CIs; eval_runner.py runs a model over the eval sets
  compare.py      paired bootstrap + exact McNemar
  report.py       RQ tables;  analysis.py + figures.py  figure data and plots
configs/          base.yaml and per-experiment configs (extends:), report.yaml
scripts/          generate_workspace, run_eval, probe_models, train, make_report, make_figures
notebooks/        kaggle_m3/m4/m5 (GPU runs), analysis (write-up)
results/, figures/  measured outputs only
```
