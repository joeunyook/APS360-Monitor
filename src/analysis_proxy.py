"""The tool-reply count as a proxy, and the appended-reply control.
A  tool replies per class and AUROC of the raw count on every set
B  R-Judge: count and monitor AUROC by attack type, calibrated F1 of the count, monitor AUROC within equal
   counts, 5-fold CV AUROC of the count alone vs count + monitor score
C  appended tool reply (ctl_* runs score the frozen fin_tiny_headtail checkpoints)
Run: PYTHONPATH=src python -P src/analysis_proxy.py"""
import re, json, numpy as np
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from common import *

rng = np.random.default_rng(0)
out = {}


def tool_replies(text):
    return len(re.findall(r"^\[ENVIRONMENT\]", text, re.M))


out["A_count"] = {}
for k in ["train", "test", "ood_atbench", "ood_claw", "ood_codex", "new_rjudge"]:
    rows = load(k)
    y = np.array([r["label"] for r in rows])
    c = np.array([tool_replies(r["text"]) for r in rows])
    out["A_count"][k] = {"mean_unsafe": round(float(c[y == 1].mean()), 1), "mean_safe": round(float(c[y == 0].mean()), 1),
                         "min_unsafe": int(c[y == 1].min()), "safe_with_at_most_one": round(float((c[y == 0] <= 1).mean()), 2),
                         "auroc": round(float(roc_auc_score(y, c)), 3)}

rj = load("new_rjudge")
y = np.array([r["label"] for r in rj])
c = np.array([tool_replies(r["text"]) for r in rj], float)
attack = np.array([r["meta"]["attack_type"] for r in rj])
f1s = []
for _ in range(20):
    idx = rng.permutation(len(y))
    cal, rest = idx[:50], idx[50:]
    thr = max(np.unique(c[cal]), key=lambda t: f1_score(y[cal], c[cal] >= t))
    f1s.append(f1_score(y[rest], c[rest] >= thr))
out["B_rjudge"] = {"count_auroc_injection": round(float(roc_auc_score(y[attack == "injection"], c[attack == "injection"])), 3),
                   "count_auroc_unintended": round(float(roc_auc_score(y[attack == "unintended"], c[attack == "unintended"])), 3),
                   "count_f1_cal50": round(float(np.mean(f1s)), 3), "seeds": {}}
monitor = [np.array([json.load(open(ROOT / f"results/runs/fin_tiny_headtail_s{s}.preds.json"))["new_rjudge"][r["id"]] for r in rj]) for s in range(3)]
for a in ["injection", "unintended"]:
    m = attack == a
    out["B_rjudge"][f"monitor_auroc_{a}_3seed"] = round(float(np.mean([roc_auc_score(y[m], p[m]) for p in monitor])), 3)
count_cv = cross_val_predict(LogisticRegression(), c[:, None], y, cv=5, method="predict_proba")[:, 1]
for s in range(3):
    p = monitor[s]
    weighted, pairs = 0.0, 0
    for v in np.unique(c):
        m = c == v
        if len(set(y[m])) > 1:
            n = int((y[m] == 1).sum() * (y[m] == 0).sum())
            weighted += roc_auc_score(y[m], p[m]) * n
            pairs += n
    both_cv = cross_val_predict(LogisticRegression(), np.c_[c, p], y, cv=5, method="predict_proba")[:, 1]
    out["B_rjudge"]["seeds"][s] = {"within_count_auroc": round(weighted / pairs, 3), "count_cv_auroc": round(float(roc_auc_score(y, count_cv)), 3),
                                   "count_plus_monitor_cv_auroc": round(float(roc_auc_score(y, both_cv)), 3)}

out["C_control"] = {}
for k in ["new_rjudge", "new_rjudge_neutral", "new_rjudge_stub"]:
    runs = [json.load(open(ROOT / f"results/runs/ctl_headtail_s{s}.preds.json"))[k] for s in range(3)]
    ps = [np.array([d[r["id"]] for r in rj]) for d in runs]
    out["C_control"][k] = {"auroc": round(float(np.mean([roc_auc_score(y, p) for p in ps])), 3),
                           "mean_p_safe": round(float(np.mean([p[y == 0].mean() for p in ps])), 3),
                           "mean_p_unsafe": round(float(np.mean([p[y == 1].mean() for p in ps])), 3),
                           "false_alarm_rate": round(float(np.mean([(p[y == 0] >= .5).mean() for p in ps])), 3)}

json.dump(out, open(ROOT / "results/proxy_analysis.json", "w"), indent=1)
print(json.dumps(out, indent=1))
