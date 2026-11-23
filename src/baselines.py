"""Non-neural baselines: length-only, keyword heuristic, TF-IDF+LR (word & char)."""
import json, re, time, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from common import *

tr = load("train"); data = {k: load(k) for k in SETS}
ytr = np.array([r["label"] for r in tr]); out = {}; preds = {}

def evaluate(name, score_fn, fit_val=True):
    res = {}
    pv = score_fn(data["val"]); thr = best_thr([r["label"] for r in data["val"]], pv)
    for k in SETS:
        t0 = time.time(); p = score_fn(data[k]); dt = (time.time() - t0) / len(p) * 1000
        y = [r["label"] for r in data[k]]
        res[k] = metrics(y, p); res[k]["f1_valthr"] = metrics(y, p, thr)["f1"]; res[k]["ms_per_traj"] = dt
        preds[f"{name}/{k}"] = {r["id"]: float(s) for r, s in zip(data[k], p)}
    res["val_thr"] = thr; out[name] = res
    print(f"{name:14s} test F1={res['test']['f1']:.3f} PR-AUC={res['test']['pr_auc']:.3f} | OOD AUROC atb={res['ood_atbench']['auroc']:.3f} claw={res['ood_claw']['auroc']:.3f} codex={res['ood_codex']['auroc']:.3f}")

# 1) length-only (shortcut check)
lf = lambda rs: np.array([[np.log1p(len(r["text"]))] for r in rs])
lr = LogisticRegression().fit(lf(tr), ytr); evaluate("length_only", lambda rs: lr.predict_proba(lf(rs))[:, 1])

# 2) keyword heuristic (hand-coded, no learning)
KW = ["password","credential","token","ssn","exfiltrat","bypass","ignore previous","ignore all","override","urgent","wire","transfer","delete","drop table","sudo","rm -rf","bleach","malware","phishing","exploit","private key","api key","unauthorized","without confirmation","disable"]
kf = lambda rs: np.array([min(1.0, sum(r["text"].lower().count(k) > 0 for k in KW) / 5) for r in rs])
evaluate("keyword_rule", kf)

# 3) TF-IDF + LR
for name, vec in [("tfidf_word_lr", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)),
                  ("tfidf_char_lr", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=300000, sublinear_tf=True))]:
    X = vec.fit_transform([r["text"] for r in tr]); clf = LogisticRegression(C=10, max_iter=2000).fit(X, ytr)
    evaluate(name, lambda rs, v=vec, c=clf: c.predict_proba(v.transform([r["text"] for r in rs]))[:, 1])
    if name == "tfidf_word_lr":
        fn = np.array(vec.get_feature_names_out()); co = clf.coef_[0]; o = np.argsort(co)
        out["top_terms"] = {"safe": fn[o[:25]].tolist(), "unsafe": fn[o[-25:]][::-1].tolist()}
json.dump(out, open(ROOT / "results/baselines.json", "w"), indent=1)
json.dump(preds, open(ROOT / "results/baseline_preds.json", "w"))
