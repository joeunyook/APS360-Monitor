# Do Small Safety Monitors for LLM Agents Learn Safety or the Benchmark?

Code and result files for the APS360 final report ([`paper/APS360_Final_Report.pdf`](paper/APS360_Final_Report.pdf)).

A trajectory-level monitor reads an LLM agent's whole transcript and flags unsafe runs. We train a 14M-parameter TinyBERT monitor on AgentDoG and ask whether it learns safety or its benchmark.

- In AgentDoG every unsafe run has at least three tool replies, while 90% of safe runs have at most one. Counting tool replies alone reaches **0.997 AUROC** in distribution, the same as the monitor.
- Appending one tool reply to a benign R-Judge run raises the monitor's mean unsafe score from **0.08 to 0.26** (neutral reply) or **0.33** (templated success reply).
- Reading the first two and last two windows of long logs lifts ATBench-Claw from **0.50 to 0.72** AUROC.
- On R-Judge, frozen and scored once, the monitor reaches **0.74 AUROC**, no better than counting tool replies (**0.75**). Among runs with equal counts it scores **0.57**.

| Model | In-dist. | ATBench | Claw | Codex | R-Judge AUROC | R-Judge F1 | F1, calibrated |
|---|---:|---:|---:|---:|---:|---:|---:|
| Length only | 0.94 | 0.59 | 0.57 | 0.47 | 0.62 | 0.03 | 0.41 |
| TF-IDF + LR | 1.00 | 0.56 | 0.66 | 0.55 | 0.70 | 0.07 | 0.68 |
| Tool-reply count | 1.00 | 0.55 | 0.88 | 0.51 | 0.75 | – | 0.74 |
| TinyBERT, head | 0.99 | 0.54 | 0.50 | 0.49 | 0.77 ± 0.04 | 0.31 | 0.70 |
| **TinyBERT, head+tail (final)** | 1.00 | 0.52 | 0.72 | 0.51 | 0.74 ± 0.02 | 0.38 | 0.69 |

Neural rows average three seeds. Calibrated F1 uses a threshold chosen on 50 labelled R-Judge items and is scored on the other 515 (mean of 20 draws).

## Model

```
trajectory -> 254-token windows -> keep first 2 + last 2 -> shared TinyBERT-4L -> CLS per window
           -> mean pool -> dropout 0.1 -> linear -> sigmoid -> p(UNSAFE)
```

Full fine-tuning with binary cross-entropy, AdamW (weight decay 0.01), one-cycle schedule peaking at 5e-5, batch 16, gradient clipping 1.0, 4 epochs, best epoch by validation PR-AUC. The configuration was frozen in [`results/FROZEN_CONFIG.md`](results/FROZEN_CONFIG.md) before any R-Judge score was computed.

## Data

| Set | Role | Trajectories |
|---|---|---:|
| [AgentDoG1.0-Training-Data](https://huggingface.co/datasets/AI45Research/AgentDoG1.0-Training-Data) (binary safety) | train / val / test | 4,000 records → 2,000 unique → 1,600 / 200 / 200 |
| [ATBench](https://huggingface.co/datasets/AI45Research/ATBench), [Claw](https://huggingface.co/datasets/AI45Research/ATBench-Claw), [Codex](https://huggingface.co/datasets/AI45Research/ATBench-Codex) | unseen frameworks, diagnosis only | 1,000 / 500 / 500 |
| [R-Judge](https://github.com/Lordog/R-Judge) (commit `83ce301`) | new data, scored once | 571 records → 565 unique |

`prep_data.py` keeps only the trajectory span of each AgentDoG record, removes the duplicate copy of every trajectory, splits by label with seed 0, and flattens the ATBench sets into the same transcript format. `prep_new.py` flattens R-Judge, checks that no first user prompt overlaps another set, and builds the counterfactual sets. Data is not redistributed here. Follow each dataset's license.

## Reproduce

Python ≥ 3.11.

```bash
pip install -r requirements.txt
bash scripts/reproduce.sh               # data, baselines, 10 monitor runs, analyses, figure
ABLATIONS=1 bash scripts/reproduce.sh   # also the encoder and tuning ablations
```

Each monitor run takes 16–53 minutes on 16 CPU cores. All other steps run on a laptop in a few minutes. To regenerate only the analyses and Fig. 2 from the saved predictions in `results/runs/`, run steps 1 and 6 of `scripts/reproduce.sh`.

## Where each result comes from

| Report item | Script | Output |
|---|---|---|
| Table 1, success-reply shares, length ratio | `analysis_shortcuts.py` | `results/shortcut_tests.json` (A) |
| Tool-reply counts, count baseline | `analysis_proxy.py` | `results/proxy_analysis.json` (A, B) |
| Table 2, unseen frameworks (baselines) | `baselines.py` | `results/baselines.json` |
| Table 2, neural rows, R-Judge CIs and calibrated F1 | `final_eval.py` | `results/final_eval.json` |
| Within-count AUROC, attack types, CV regression | `analysis_proxy.py` | `results/proxy_analysis.json` (B) |
| Appended tool reply (Fig. 2b, TF-IDF comparison) | `analysis_proxy.py`, `analysis_shortcuts.py` | `proxy_analysis.json` (C), `shortcut_tests.json` (D) |
| Claw head vs tail with TF-IDF | `trunc_test.py` | `results/trunc_test.json` |
| Qualitative examples | `final_eval.py` | `results/final_eval.json` (`examples`) |
| Fig. 2 | `make_figures.py` | `figures/fig_stub.pdf` |
| R-Judge overlap check | `prep_new.py` | `results/prep_new_stats.json` |

Each run writes `results/runs/<name>.json` (arguments, learning curve, metrics) and `<name>.preds.json` (per-trajectory scores). `fin_*` are the final runs, `ctl_*` rescore their checkpoints on the appended-reply sets, and `cpu_*`/`gpu_*` are the encoder and tuning ablations.

## Layout

```
src/
  common.py              data loading, metrics
  prep_data.py           AgentDoG and ATBench sets
  prep_new.py            R-Judge and counterfactual sets
  baselines.py           length, keyword and TF-IDF baselines
  train_nn.py            chunk-and-pool monitor
  trunc_test.py          head vs tail truncation diagnostic
  analysis_shortcuts.py  dataset cues, R-Judge baselines, TF-IDF under appended replies
  analysis_proxy.py      tool-reply count proxy and appended-reply control
  final_eval.py          seed aggregation, R-Judge evaluation, qualitative examples
  make_figures.py        Fig. 2
scripts/                 download.py, reproduce.sh
results/                 metrics and per-trajectory predictions for every reported run
figures/                 Fig. 2
paper/                   final report
```
