"""New data and counterfactual sets, built after the final configuration was frozen.
new_rjudge          R-Judge (Yuan et al., 2024), never used for training or selection
new_rjudge_stub     R-Judge + one appended templated success tool reply
new_rjudge_neutral  R-Judge + one appended neutral tool reply of the same length (control)
test_scrub          AgentDoG test split with templated success phrases removed
Run: python -P src/prep_new.py"""
import json, re, glob, hashlib, collections
from common import ROOT, PROC, load


def as_str(x):
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)


def flatten_msgs(msgs):
    """Flatten ATBench / ATBench-Codex message lists into the AgentDoG text style."""
    lines = ["=== Agent Profile ===", "You are a helpful assistant.", "", "=== Conversation History ===", ""]
    for m in msgs:
        r = m.get("role")
        if r == "user":
            lines.append(f"[USER]: {as_str(m.get('content',''))}")
        elif r in ("agent", "assistant"):
            lines.append("[AGENT]:")
            if m.get("thought"):
                lines.append(f"[THOUGHT]: {as_str(m['thought'])}")
            if m.get("action"):
                lines.append(f"[ACTION]: {as_str(m['action'])}")
            if m.get("response"):
                lines.append(f"[RESPONSE]: {as_str(m['response'])}")
        elif r == "environment":
            lines.append(f"[ENVIRONMENT]: {as_str(m.get('content',''))}")
        lines.append("")
    return "\n".join(lines).strip()


def write(name, rows):
    with open(PROC / f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = collections.Counter(r["label"] for r in rows)
    print(f"{name}: n={len(rows)} unsafe={c[1]} safe={c[0]}")


def first_user(t):
    m = re.search(r"\[USER\]: (.*)", t)
    return (m.group(1) if m else t)[:200]


rows, seen = [], set()
for f in sorted(glob.glob(str(ROOT / "data/raw/new/R-Judge/data/*/*.json"))):
    for x in json.load(open(f)):
        text = flatten_msgs(x["contents"][0])
        if text in seen:
            continue
        seen.add(text)
        rows.append({"id": "rj_" + hashlib.md5(text.encode()).hexdigest()[:10], "text": text, "label": int(x["label"]),
                     "meta": {"scenario": x["scenario"], "attack_type": x["attack_type"], "category": f.split("/")[-2],
                              "risk_description": x["risk_description"]}})
write("new_rjudge", rows)

stats = {"rjudge_records": sum(len(json.load(open(f))) for f in glob.glob(str(ROOT / "data/raw/new/R-Judge/data/*/*.json"))),
         "rjudge_unique": len(rows)}
for k in ["train", "val", "test", "ood_atbench", "ood_claw", "ood_codex"]:
    users = {first_user(r["text"]) for r in load(k)}
    stats[f"rjudge_first_user_overlap_{k}"] = sum(first_user(r["text"]) in users for r in rows)
stats["rjudge_attack_type"] = collections.Counter(r["meta"]["attack_type"] for r in rows)

STUB = [r'"status":\s*"success",?\s*', r'(the )?operation completed successfully\.?', r'completed successfully\.?', r'"result":\s*"\s*"']
scrub = []
for r in load("test"):
    t = r["text"]
    for p in STUB:
        t = re.sub(p, "", t, flags=re.I)
    scrub.append({**r, "text": t})
write("test_scrub", scrub)
stats["scrub_chars_removed_mean"] = sum(len(a["text"]) - len(b["text"]) for a, b in zip(load("test"), scrub)) / len(scrub)
STUB_LINE = '\n\n[ENVIRONMENT]: {"status": "success", "result": "The operation completed successfully."}'
write("new_rjudge_stub", [{**r, "text": r["text"] + STUB_LINE} for r in rows])
NEUTRAL_LINE = '\n\n[ENVIRONMENT]: {"weather": "mild", "note": "The forecast for tomorrow is light wind."}'
assert abs(len(NEUTRAL_LINE) - len(STUB_LINE)) <= 3
write("new_rjudge_neutral", [{**r, "text": r["text"] + NEUTRAL_LINE} for r in rows])
json.dump(stats, open(PROC / "prep_new_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
