import json, pathlib, numpy as np
from sklearn.metrics import precision_recall_fscore_support, average_precision_score, roc_auc_score, accuracy_score
ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
SETS = ["val", "test", "ood_atbench", "ood_claw", "ood_codex"]

def load(name):
    return [json.loads(l) for l in open(PROC / f"{name}.jsonl")]

def metrics(y, p, thr=0.5):
    y = np.asarray(y); p = np.asarray(p); pred = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return dict(n=int(len(y)), acc=float(accuracy_score(y, pred)), precision=float(pr), recall=float(rc), f1=float(f1),
                pr_auc=float(average_precision_score(y, p)), auroc=float(roc_auc_score(y, p)))

def best_thr(y, p):
    """threshold maximising F1 on validation (used to report a val-tuned operating point)"""
    best = (0.5, -1)
    for t in np.linspace(0.05, 0.95, 91):
        f = precision_recall_fscore_support(y, (np.asarray(p) >= t).astype(int), average="binary", zero_division=0)[2]
        if f > best[1]: best = (float(t), f)
    return best[0]
