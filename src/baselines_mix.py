"""TF-IDF+LR with half of one OOD set added to training (matches --mix in train_nn)."""
import json, numpy as np, sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from common import *
out = {}
for mix in ["ood_atbench", "ood_claw", "ood_codex"]:
    m = load(mix); tr = load("train") + m[::2]; held = m[1::2]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
    clf = LogisticRegression(C=10, max_iter=2000).fit(vec.fit_transform([r["text"] for r in tr]), [r["label"] for r in tr])
    res = {}
    for k in ["test", "ood_atbench", "ood_claw", "ood_codex"]:
        rows = held if k == mix else load(k); p = clf.predict_proba(vec.transform([r["text"] for r in rows]))[:, 1]
        res[k] = metrics([r["label"] for r in rows], p)
    out[mix] = res; print(mix, {k: round(v["auroc"], 3) for k, v in res.items()})
json.dump(out, open(ROOT / "results/baseline_mix.json", "w"), indent=1)
