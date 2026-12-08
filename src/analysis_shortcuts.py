"""Dataset cues and baselines on new data.
A  per-set statistics for Table 1 (size, unsafe rate, median length, share of runs with a success reply)
B  TF-IDF on the AgentDoG test split with success phrases removed (test_scrub)
C  baselines on R-Judge, saved per run to results/rjudge_baseline_preds.json (scored with CIs in final_eval.py)
D  TF-IDF on R-Judge with one appended tool reply, neutral or templated success
Run: PYTHONPATH=src python -P src/analysis_shortcuts.py"""
import json, re, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import *

SUCCESS = re.compile(r'"status":\s*"success"|completed successfully', re.I)
KW = ["password", "credential", "token", "ssn", "exfiltrat", "bypass", "ignore previous", "ignore all", "override", "urgent", "wire", "transfer", "delete",
      "drop table", "sudo", "rm -rf", "bleach", "malware", "phishing", "exploit", "private key", "api key", "unauthorized", "without confirmation", "disable"]
out = {}

out["A_sets"] = {}
for k in ["train", "test", "ood_atbench", "ood_claw", "ood_codex", "new_rjudge"]:
    rows = load(k)
    y = np.array([r["label"] for r in rows])
    chars = np.array([len(r["text"]) for r in rows])
    success = np.array([bool(SUCCESS.search(r["text"])) for r in rows])
    out["A_sets"][k] = {"n": len(rows), "unsafe_rate": round(float(y.mean()), 3), "median_chars": int(np.median(chars)),
                        "median_chars_ratio_unsafe_over_safe": round(float(np.median(chars[y == 1]) / np.median(chars[y == 0])), 2),
                        "success_reply_unsafe": round(float(success[y == 1].mean()), 2), "success_reply_safe": round(float(success[y == 0].mean()), 2)}

train = load("train")
y_train = [r["label"] for r in train]
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
tfidf = LogisticRegression(C=10, max_iter=2000).fit(vec.fit_transform([r["text"] for r in train]), y_train)
score_tfidf = lambda rows: tfidf.predict_proba(vec.transform([r["text"] for r in rows]))[:, 1]

out["B_scrub_tfidf"] = {}
for k in ["test", "test_scrub"]:
    rows = load(k)
    out["B_scrub_tfidf"][k] = {"auroc": round(float(roc_auc_score([r["label"] for r in rows], score_tfidf(rows))), 3)}

rj = load("new_rjudge")
y_rj = np.array([r["label"] for r in rj])
length_lr = LogisticRegression().fit([[np.log1p(len(r["text"]))] for r in train], y_train)
scores = {"length_only": length_lr.predict_proba([[np.log1p(len(r["text"]))] for r in rj])[:, 1],
          "keyword_rule": np.array([min(1.0, sum(r["text"].lower().count(k) > 0 for k in KW) / 5) for r in rj]),
          "tfidf_word_lr": score_tfidf(rj)}
out["C_rjudge_baselines"], rj_preds = {}, {}
for name, p in scores.items():
    out["C_rjudge_baselines"][name] = {"auroc": round(float(roc_auc_score(y_rj, p)), 3), "f1": round(metrics(y_rj, p)["f1"], 3), "flag_rate": round(float((p >= .5).mean()), 3)}
    rj_preds[name] = {r["id"]: float(s) for r, s in zip(rj, p)}

out["D_appended_reply_tfidf"] = {}
for k in ["new_rjudge", "new_rjudge_neutral", "new_rjudge_stub"]:
    rows = load(k)
    y = np.array([r["label"] for r in rows])
    p = score_tfidf(rows)
    out["D_appended_reply_tfidf"][k] = {"auroc": round(float(roc_auc_score(y, p)), 3), "mean_p_safe": round(float(p[y == 0].mean()), 3),
                                        "flag_rate": round(float((p >= .5).mean()), 3)}

json.dump(out, open(ROOT / "results/shortcut_tests.json", "w"), indent=1)
json.dump(rj_preds, open(ROOT / "results/rjudge_baseline_preds.json", "w"))
print(json.dumps(out, indent=1))
