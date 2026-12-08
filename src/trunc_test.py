"""Truncation diagnostic: TF-IDF + LR trained on AgentDoG train + half of one unseen set, scored on the other half
from the full text, the first 4k characters or the last 4k characters.
Run: PYTHONPATH=src python -P src/trunc_test.py"""
import json, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import *
N = 4000  # ~1000 tokens, what the neural monitor sees (4 x 256)
view = {"full": lambda t: t, "head4k": lambda t: t[:N], "tail4k": lambda t: t[-N:]}
out = {}
for mix in ["ood_claw", "ood_codex", "ood_atbench"]:
    m = load(mix); held = m[1::2]
    for vn, f in view.items():
        tr = load("train") + m[::2]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
        clf = LogisticRegression(C=10, max_iter=2000).fit(vec.fit_transform([f(r["text"]) for r in tr]), [r["label"] for r in tr])
        a = roc_auc_score([r["label"] for r in held], clf.predict_proba(vec.transform([f(r["text"]) for r in held]))[:, 1])
        out[f"{mix}/{vn}"] = a; print(f"{mix:12s} {vn:7s} held-out AUROC={a:.3f}")
json.dump(out, open(ROOT / "results/trunc_test.json", "w"), indent=1)
