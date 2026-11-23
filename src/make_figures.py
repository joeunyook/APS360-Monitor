"""Figures from saved results.
Run: PYTHONPATH=src python -P src/make_figures.py   (re-run after new runs finish)"""
import json, glob, pathlib, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from common import *

FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
tr = load("train")
CI = json.load(open(ROOT / "results/auroc_ci.json"))
BASE = json.load(open(ROOT / "results/baselines.json"))
RUNS = {pathlib.Path(f).stem: json.load(open(f)) for f in glob.glob(str(ROOT / "results/runs/*.json")) if not f.endswith(".preds.json")}
OOD = ["ood_atbench", "ood_claw", "ood_codex"]
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
COL = {"test": "#4c566a", "ood_atbench": "#d08770", "ood_claw": "#5e81ac", "ood_codex": "#a3be8c"}

def get(name):
    """-> dict(set -> (auroc, f1)), params, latency"""
    if name in BASE:
        b = BASE[name]; return {s: (b[s]["auroc"], b[s]["f1"]) for s in ["test"] + OOD}, 0, b["test"]["ms_per_traj"]
    r = RUNS[name]; return {s: (r["sets"][s]["auroc"], r["sets"][s]["f1"]) for s in ["test"] + OOD}, r["params_trainable"], r["latency_ms_per_traj"]

def ci_str(name, s):
    a, lo, hi = CI[name][s]; return a, (hi - lo) / 2

def fmt(v, best, hw=None):
    t = f"{v:.2f}" + (f"{{\\scriptsize$\\pm${hw:.2f}}}" if hw is not None else "")
    return f"\\textbf{{{t}}}" if best else t

def pm(p):
    return "--" if p == 0 else (f"{p/1e6:.1f}M" if p >= 1e6 else f"{p/1e3:.0f}K")


# ---------------- Figure: AUROC with CIs (selected models) ----------------
sel = [("Length", "length_only"), ("Keyword", "keyword_rule"), ("TF-IDF", "tfidf_word_lr"), ("TinyBERT", "cpu_tiny_full_256_mean"), ("MiniLM", "cpu_mini_lora_256_mean"), ("DistilBERT-512", "gpu_dbert_full_512_mean")]
sel = [(l, n) for l, n in sel if n in CI]
fig, ax = plt.subplots(figsize=(3.4, 1.9)); w = .2
for i, (s, nm) in enumerate([("test", "in-dist. test"), ("ood_atbench", "ATBench"), ("ood_claw", "Claw"), ("ood_codex", "Codex")]):
    v = np.array([CI[n][s] for _, n in sel]); x = np.arange(len(sel)) + (i - 1.5) * w
    ax.bar(x, v[:, 0], w, color=COL[s], label=nm, yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], error_kw=dict(lw=.5, capsize=0))
ax.axhline(.5, ls=":", c="k", lw=.7); ax.set_xticks(np.arange(len(sel))); ax.set_xticklabels([l for l, _ in sel], fontsize=6)
ax.set_ylabel("AUROC"); ax.set_ylim(.3, 1.05); ax.legend(frameon=False, fontsize=5.5, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.18), columnspacing=.8, handlelength=1)
plt.tight_layout(pad=.3); plt.savefig(FIG / "fig_results.pdf"); plt.close()

# ================= v2 figures drawn at printed size (labels >= 7pt) =================
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.titlesize": 8})
fig, ax = plt.subplots(figsize=(1.85, 1.6)); bins = np.linspace(0, 16000, 25)
for lab, c, nm in [(0, "#5e81ac", "safe"), (1, "#bf616a", "unsafe")]:
    ax.hist([min(len(r["text"]), 15999) for r in tr if r["label"] == lab], bins=bins, alpha=.8, color=c, label=nm)
ax.set_xlabel("length (chars)"); ax.set_ylabel("# train traj."); ax.set_xticks([0, 8000, 16000]); ax.set_xticklabels(["0", "8k", "16k"]); ax.legend(frameon=False, loc="upper right", handlelength=1)
plt.tight_layout(pad=.25); plt.savefig(FIG / "fig_length.pdf"); plt.close()

names = [("TinyBERT", "cpu_tiny_full_256_mean"), ("MiniLM", "cpu_mini_lora_256_mean"), ("DistilBERT", "gpu_dbert_full_512_mean")]
fig, ax = plt.subplots(figsize=(1.85, 1.6)); w = .24; sets = ["test"] + OOD
for i, (lab, n) in enumerate(names):
    if n not in RUNS: continue
    P = json.load(open(ROOT / f"results/runs/{n}.preds.json"))
    ax.bar(np.arange(4) + (i - 1) * w, [np.mean(np.array(list(P[s].values())) >= .5) for s in sets], w, label=lab)
true = [np.mean([r["label"] for r in load(s)]) for s in sets]
ax.plot(np.arange(4), true, "k_", ms=11, mew=1.6, label="true rate")
ax.set_xticks(range(4)); ax.set_xticklabels(["ID", "ATB", "Claw", "Codex"], fontsize=6.5); ax.set_ylabel("flagged unsafe"); ax.set_ylim(0, 1.6); ax.set_yticks([0, .5, 1])
ax.legend(frameon=False, ncol=2, loc="upper center", columnspacing=.6, handlelength=.9, handletextpad=.3, labelspacing=.2)
plt.tight_layout(pad=.25); plt.savefig(FIG / "fig_predrate.pdf"); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(2.75, 1.55))
for lab, n in [("TinyBERT full", "cpu_tiny_full_256_mean"), ("TinyBERT LoRA", "cpu_tiny_lora_256_mean"), ("DistilBERT-512", "gpu_dbert_full_512_mean"), ("DistilBERT-128", "cpu_dbert_full_128_mean")]:
    if n in RUNS:
        c = RUNS[n]["curve"]; e = [x["epoch"] for x in c]; ax[0].plot(e, [x["train_loss"] for x in c], marker="o", ms=2.5, lw=1.2, label=lab); ax[1].plot(e, [x["val_pr_auc"] for x in c], marker="o", ms=2.5, lw=1.2)
ax[0].set_title("train loss"); ax[1].set_title("val PR-AUC")
for a in ax: a.set_xlabel("epoch"); a.set_xticks([1, 2, 3, 4, 5])
ax[0].set_ylim(0, 0.95); ax[0].set_yticks([0, .25, .5]); ax[0].legend(frameon=False, fontsize=6, handlelength=1, labelspacing=.15, loc="upper right", borderaxespad=0.1)
