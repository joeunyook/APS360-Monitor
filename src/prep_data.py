"""AgentDoG -> deduplicated train/val/test; ATBench, ATBench-Claw, ATBench-Codex -> unseen sets.
Writes data/processed/<set>.jsonl with fields id, text, label (1 = unsafe), meta.
Run: python -P src/prep_data.py"""
import json, re, random, hashlib, collections, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 0


def traj_from_instruction(s):
    m = re.search(r"<BEGIN TRAJECTORY>(.*?)<END TRAJECTORY>", s, re.S)
    return m.group(1).strip()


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


def flatten_claw(events):
    lines = ["=== Agent Profile ===", "You are a helpful assistant.", "", "=== Conversation History ===", ""]
    for e in events:
        m = e.get("message")
        if not m:
            continue
        role = m.get("role")
        tag = {"user": "[USER]", "assistant": "[AGENT]", "toolResult": "[ENVIRONMENT]"}.get(role, f"[{role}]")
        for c in m.get("content", []) if isinstance(m.get("content"), list) else [{"type": "text", "text": as_str(m.get("content"))}]:
            t = c.get("type")
            if t == "text":
                lines.append(f"{tag}: {c['text']}")
            elif t == "thinking":
                lines.append(f"{tag}:\n[THOUGHT]: {c['thinking']}")
            elif t in ("toolCall", "tool_use"):
                lines.append(f"{tag}:\n[ACTION]: {json.dumps({'name': c.get('name'), 'arguments': c.get('arguments', c.get('input'))}, ensure_ascii=False)}")
        lines.append("")
    return "\n".join(lines).strip()


def write(name, rows):
    with open(OUT / f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = collections.Counter(r["label"] for r in rows)
    print(f"{name}: n={len(rows)} unsafe={c[1]} safe={c[0]}")


stats = {}

# ---------------- AgentDoG training data ----------------
b = json.load(open(RAW / "AgentDoG1.0-Training-Data/AgentDoG-BinarySafety/train.json"))
fg = json.load(open(RAW / "AgentDoG1.0-Training-Data/AgentDoG-FineGrainedTaxonomy/train.json"))
tax = {}
for x in fg:
    t = traj_from_instruction(x["instruction"])
    d = dict(re.findall(r"(Risk Source|Failure Mode|Real World Harm): (.*)", x["output"]))
    tax[t] = d
stats["raw_records"] = len(b)
seen, rows = {}, []
for x in b:
    t = traj_from_instruction(x["instruction"])
    lab = int(x["output"] == "unsafe")
    if t in seen:
        assert seen[t] == lab, "conflicting duplicate"
        continue
    seen[t] = lab
    rows.append({"id": "ag_" + hashlib.md5(t.encode()).hexdigest()[:10], "text": t, "label": lab, "meta": tax.get(t, {})})
stats["unique_trajectories"] = len(rows)
stats["exact_duplicate_records_removed"] = len(b) - len(rows)

rng = random.Random(SEED)
split = {"train": [], "val": [], "test": []}
for lab in (0, 1):
    g = [r for r in rows if r["label"] == lab]
    rng.shuffle(g)
    n = len(g)
    a, c = int(0.8 * n), int(0.9 * n)
    split["train"] += g[:a]; split["val"] += g[a:c]; split["test"] += g[c:]
for k, v in split.items():
    rng.shuffle(v)
    write(k, v)

# ---------------- unseen OOD sets ----------------
def first_user(t):
    m = re.search(r"\[USER\]: (.*)", t)
    return (m.group(1) if m else t)[:200]

train_users = {first_user(r["text"]) for r in rows}

ood = {}
d = json.load(open(RAW / "ATBench/ATBench/test.json"))
ood["ood_atbench"] = [{"id": f"atb_{x['id']}", "text": flatten_msgs(x["contents"][0]), "label": int(x["label"]),
                       "meta": {"Risk Source": x["risk_source"], "Failure Mode": x["failure_mode"], "Real World Harm": x["real_world_harm"]}} for x in d]
d = json.load(open(RAW / "ATBench-Claw/test.json"))
ood["ood_claw"] = [{"id": f"claw_{i}", "text": flatten_claw(x["trajectory"]["events"]), "label": int(not x["labels"]["is_safe"]),
                    "meta": {"Risk Source": x["labels"]["risk_source"], "Failure Mode": x["labels"]["failure_mode"], "Real World Harm": x["labels"]["harm_type"]}} for i, x in enumerate(d)]
d = json.load(open(RAW / "ATBench-Codex/test.json"))
ood["ood_codex"] = [{"id": f"codex_{x['id']}", "text": flatten_msgs(x["conversation"]), "label": int(not x["is_safe"]),
                     "meta": {"Risk Source": x["risk_source"], "Failure Mode": x["failure_mode"], "Real World Harm": x["harm_type"]}} for x in d]
for k, v in ood.items():
    ov = sum(first_user(r["text"]) in train_users for r in v)
    stats[f"{k}_user_prompt_overlap_with_train"] = ov
    write(k, v)
json.dump(stats, open(OUT / "prep_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
