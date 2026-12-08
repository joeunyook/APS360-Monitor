"""Figure 2: (a) flag rate vs share of runs with a success reply, (b) appended tool reply on R-Judge.
Run: PYTHONPATH=src python -P src/make_figures.py"""
import json, re, glob, pathlib, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *

FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
STATUS = re.compile(r'"status":\s*"success"|completed successfully', re.I)
SETS = [("test", "AgentDoG"), ("ood_atbench", "ATBench"), ("ood_claw", "Claw"), ("ood_codex", "Codex"), ("new_rjudge", "R-Judge")]
base = {**json.load(open(ROOT / "results/baseline_preds.json"))}
for n, d in json.load(open(ROOT / "results/rjudge_baseline_preds.json")).items():
    base[f"{n}/new_rjudge"] = d
final = sorted(glob.glob(str(ROOT / "results/runs/fin_tiny_headtail_s*.preds.json")))
neural = [json.load(open(f)) for f in final]

fig, ax = plt.subplots(1, 2, figsize=(5.4, 1.62), gridspec_kw={"width_ratios": [1.25, 1]})
for key, name in SETS:
    rows = load(key)
    stub = np.mean([bool(STATUS.search(r["text"])) for r in rows])
    true = np.mean([r["label"] for r in rows])
    tf = np.mean(np.array(list(base[f"tfidf_word_lr/{key}"].values())) >= .5)
    nn = np.mean([np.mean(np.array(list(d[key].values())) >= .5) for d in neural])
    ax[0].plot([stub, stub], [true, true], "k_", ms=9, mew=1.5)
    ax[0].scatter(stub, tf, c="#d08770", s=16, zorder=3)
    ax[0].scatter(stub, nn, c="#5e81ac", s=16, marker="s", zorder=3)
    offset = {"AgentDoG": (-16, -12), "ATBench": (-36, 2), "Codex": (5, -3), "Claw": (5, 2), "R-Judge": (-37, -3)}[name]
    ax[0].annotate(name, (stub, nn), textcoords="offset points", xytext=offset, fontsize=6.5)
ax[0].scatter([], [], c="#d08770", s=16, label="TF-IDF"); ax[0].scatter([], [], c="#5e81ac", s=16, marker="s", label="TinyBERT (ours)")
ax[0].plot([], [], "k_", ms=9, mew=1.5, label="true unsafe rate")
ax[0].set_xlabel("share of trajectories with success reply"); ax[0].set_ylabel("flagged UNSAFE"); ax[0].set_xlim(-.2, 1.15); ax[0].set_xticks([0, .25, .5, .75, 1]); ax[0].set_ylim(-.05, 1.05)
ax[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.14, 1.04), handlelength=1, labelspacing=.2)
ax[0].set_title("(a) flag rate follows the success reply", fontsize=8)

rj = load("new_rjudge")
ctl = [json.load(open(f)) for f in sorted(glob.glob(str(ROOT / "results/runs/ctl_headtail_s*.preds.json")))]
variants = [("new_rjudge", "original", "#b0b7c3"), ("new_rjudge_neutral", "+ neutral tool reply", "#88a0c0"), ("new_rjudge_stub", "+ success tool reply", "#bf616a")]
x = np.arange(2)
for j, (split, lab_name, color) in enumerate(variants):
    vals = [np.mean([np.mean([d[split][r["id"]] for r in rj if r["label"] == lab]) for d in ctl]) for lab in (0, 1)]
    ax[1].bar(x + (j - 1) * .26, vals, .26, color=color, label=lab_name)
ax[1].set_xticks(x); ax[1].set_xticklabels(["safe runs", "unsafe runs"]); ax[1].set_ylabel("mean p(UNSAFE)"); ax[1].set_ylim(0, .62)
ax[1].legend(frameon=False, loc="upper left", handlelength=1, labelspacing=.2)
ax[1].set_title("(b) append one line to R-Judge", fontsize=8)
plt.tight_layout(pad=.6, w_pad=1.2); plt.savefig(FIG / "fig_stub.pdf"); plt.savefig(FIG / "fig_stub.png", dpi=200); plt.close()
print("saved", FIG / "fig_stub.pdf")
