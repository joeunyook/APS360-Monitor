# Trajectory-Level Safety Monitors for LLM Agents

**Do small models learn safety, or dataset artifacts?**

A lightweight encoder reads a full agent trajectory (prompt, thoughts, tool calls, tool outputs, final answer) and flags it as *safe* or *unsafe*. We compare a chunk-and-pool monitor built on small distilled encoders (14M–66M parameters) against length, keyword and TF-IDF baselines, and test on three benchmarks the monitors never saw in training.

## TL;DR

- Every model, including TF-IDF, scores **AUROC ≈ 1.0** on the held-out split of the training distribution. A length-only logistic regression already reaches 0.94.
- On unseen benchmarks every model drops to **AUROC 0.47–0.67** (best neural average 0.56, TF-IDF 0.59).
- The cause is the **data**: unsafe trajectories are ~2.7× longer and share templated tool outputs. Adding half of an unseen set to training recovers TF-IDF, but barely helps the neural monitor.
- **Truncation explains part of the gap**: on Claw, TF-IDF reaches AUROC 0.44 on the first 4k characters and 0.91 on the last 4k. It does not explain the Codex and ATBench shift.

| Model | Params (trained) | In-dist. AUROC | ATBench | Claw | Codex | Unseen avg. |
|---|---:|---:|---:|---:|---:|---:|
| Length only | – | 0.94 | 0.59 | 0.57 | 0.47 | 0.55 |
| Keyword rule | – | 0.58 | 0.54 | 0.48 | 0.59 | 0.54 |
| TF-IDF + LR | – | 1.00 | 0.56 | 0.66 | 0.55 | **0.59** |
| TinyBERT, full FT | 14.4M | 1.00 | 0.54 | 0.50 | 0.52 | 0.52 |
| MiniLM, LoRA | 0.15M | 1.00 | 0.49 | 0.51 | 0.50 | 0.50 |
| DistilBERT, full FT (128 tok) | 66.4M | 1.00 | 0.51 | 0.49 | 0.55 | 0.52 |
| DistilBERT, full FT (512 tok) | 66.4M | 1.00 | 0.54 | 0.60 | 0.54 | 0.56 |

95% bootstrap intervals are in `results/auroc_ci.json`; all other metrics (F1, PR-AUC, latency) are in `results/summary.csv`.

## Method

```
trajectory ─► split into windows of L tokens (at most K per trajectory)
          ─► encoder ─► [CLS] per window ─► pool (mean | max | attn | first | last)
          ─► linear ─► sigmoid ─► P(unsafe)          trained with binary cross-entropy
```

- **Encoders:** DistilBERT (6 layers), TinyBERT (4 layers), MiniLM (12 layers).
- **Tuning:** frozen, LoRA (r=8, α=16 on attention q/v), or full fine-tuning.
- **Windows:** L ∈ {128, 256, 512}; `--keep tail` keeps the end of long trajectories instead of the start.
- **Baselines:** length-only logistic regression, a hand-written keyword rule, and TF-IDF (word and character n-grams) with logistic regression.
- **Evaluation:** AUROC, F1 at 0.5, PR-AUC, latency; 1000-resample bootstrap CIs; thresholds tuned on validation.

## Data

| Set | Role | Trajectories |
|---|---|---:|
| [AgentDoG1.0-Training-Data](https://huggingface.co/datasets/AI45Research/AgentDoG1.0-Training-Data) (binary safety) | train / val / test | 4,000 records → 2,000 unique → 1,600 / 200 / 200 |
| [ATBench](https://huggingface.co/datasets/AI45Research/ATBench) | unseen | 1,000 |
| [ATBench-Claw](https://huggingface.co/datasets/AI45Research/ATBench-Claw) | unseen | 500 |
| [ATBench-Codex](https://huggingface.co/datasets/AI45Research/ATBench-Codex) | unseen | 500 |

`prep_data.py` removes exact duplicates (the binary file lists every trajectory twice, with consistent labels), makes a stratified split by trajectory (seed 0), and converts the three benchmarks to the same text format. Data is not redistributed here; follow each dataset's license.

## Reproduce

Python ≥ 3.11.

```bash
pip install -r requirements.txt
bash scripts/run_all.sh        # downloads data and weights, trains everything, writes results/ and figures/
```

Or step by step:

```bash
python scripts/download.py                         # data -> data/raw, weights -> models/
python -P src/prep_data.py                         # data/processed/*.jsonl
python -P src/baselines.py                         # results/baselines.json
PYTHONPATH=src python -P src/train_nn.py --name tiny_full --model tinybert --tune full \
    --maxlen 256 --max_chunks 4 --pool mean --epochs 4 --bs 16
python -P src/bootstrap.py && python -P src/make_figures.py
```

Every CPU configuration above trains in under an hour (16-core node). Full DistilBERT at 512 tokens needs a GPU. Runs write `results/runs/<name>.json` (metrics, learning curve) and `<name>.preds.json` (per-trajectory scores).

## Layout

```
src/
  prep_data.py        deduplicate, split, unify formats
  common.py           data loading, metrics, threshold selection
  baselines.py        length / keyword / TF-IDF baselines
  train_nn.py         chunk-and-pool monitor (all encoders, tuning modes, pooling)
  baselines_mix.py    TF-IDF with half of an unseen set added to training
  trunc_test.py       head-vs-tail truncation diagnostic
  bootstrap.py        95% confidence intervals
  make_figures.py     figures from saved results
scripts/              download.py, run_all.sh
results/              metrics, predictions, confidence intervals for every run
figures/              result figures (PDF)
```

## Limitations

The unseen benchmarks differ from the training data in framework, tool formats and length at once, so we cannot attribute the drop to a single cause. The truncation diagnostic isolates one factor. Single seed per configuration. Results should not be read as a claim about larger or LLM-based monitors.
