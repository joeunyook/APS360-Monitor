"""Bootstrap 95% CIs for AUROC on ID test and OOD sets (all runs with saved predictions)."""
import json, glob, numpy as np, pathlib
from sklearn.metrics import roc_auc_score
from common import *
rng = np.random.default_rng(0); labels = {k: {r["id"]: r["label"] for r in load(k)} for k in ["test"] + SETS[2:]}
def ci(y, p, B=1000):
    y, p = np.array(y), np.array(p); v = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): v.append(roc_auc_score(y[i], p[i]))
    return [float(roc_auc_score(y, p)), *np.percentile(v, [2.5, 97.5]).tolist()]
srcs = {}
for k, v in json.load(open(ROOT / "results/baseline_preds.json")).items(): n, s = k.split("/"); srcs.setdefault(n, {})[s] = v
for f in glob.glob(str(ROOT / "results/runs/*.preds.json")): srcs[pathlib.Path(f).name.replace(".preds.json", "")] = json.load(open(f))
out = {}
for n, d in srcs.items():
    out[n] = {}
    for s in ["test", "ood_atbench", "ood_claw", "ood_codex"]:
        if s in d and "mix" not in n:
            ids = list(d[s]); out[n][s] = ci([labels[s][i] for i in ids], [d[s][i] for i in ids])
json.dump(out, open(ROOT / "results/auroc_ci.json", "w"), indent=1)
for n, d in sorted(out.items()):
    print(f"{n:28s}", " ".join(f"{s[-7:]}={v[0]:.2f}[{v[1]:.2f},{v[2]:.2f}]" for s, v in d.items()))
