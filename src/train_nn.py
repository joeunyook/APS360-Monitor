"""Chunked transformer monitor: encoder -> per-chunk CLS -> pool over chunks -> linear -> P(unsafe).
Works on CPU or GPU. Writes results/runs/<name>.json (+ predictions)."""
import argparse, json, time, os, random, numpy as np, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--model", default="distilbert")
ap.add_argument("--tune", default="lora", choices=["frozen", "lora", "full"])
ap.add_argument("--maxlen", type=int, default=256); ap.add_argument("--max_chunks", type=int, default=8)
ap.add_argument("--pool", default="mean", choices=["mean", "max", "attn", "first", "last"])
ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=None); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_train", type=int, default=0); ap.add_argument("--lora_r", type=int, default=8)
ap.add_argument("--mix", default="", help="ood set whose even-indexed half is added to training; odd half becomes its eval set")
ap.add_argument("--keep", default="head", choices=["head", "tail", "headtail"], help="which part of a long trajectory to keep when chunks are capped")
ap.add_argument("--save", action="store_true", help="save best weights to models/ckpt/<name>.pt")
ap.add_argument("--load", default="", help="skip training and score eval_sets with models/ckpt/<load>.pt")
ap.add_argument("--threads", type=int, default=0); ap.add_argument("--eval_sets", default=",".join(SETS))
a = ap.parse_args()
if a.threads: torch.set_num_threads(a.threads)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
HUB = ROOT / "models"
PATHS = {"distilbert": "distilbert--distilbert-base-uncased", "minilm": "microsoft--MiniLM-L12-H384-uncased", "tinybert": "huawei-noah--TinyBERT_General_4L_312D"}
snap = sorted((HUB / f"models--{PATHS[a.model]}" / "snapshots").glob("*"))[0]
tok = AutoTokenizer.from_pretrained(snap); enc = AutoModel.from_pretrained(snap)
H = enc.config.hidden_size
lr = a.lr or {"frozen": 1e-3, "lora": 5e-4, "full": 5e-5}[a.tune]

if a.tune == "frozen":
    for p in enc.parameters(): p.requires_grad = False
elif a.tune == "lora":
    from peft import LoraConfig, get_peft_model
    tm = ["q_lin", "v_lin"] if a.model == "distilbert" else ["query", "value"]
    enc = get_peft_model(enc, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.1, target_modules=tm))

class Monitor(nn.Module):
    def __init__(s):
        super().__init__(); s.enc = enc; s.att = nn.Linear(H, 1); s.drop = nn.Dropout(0.1); s.head = nn.Linear(H, 1)
    def forward(s, ids, mask, owner, B):
        h = s.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]  # (Nchunks,H) CLS
        outs = []
        for b in range(B):
            c = h[owner == b]
            if a.pool == "mean": z = c.mean(0)
            elif a.pool == "max": z = c.max(0).values
            elif a.pool == "first": z = c[0]
            elif a.pool == "last": z = c[-1]
            else: w = torch.softmax(s.att(c).squeeze(-1), 0); z = (w[:, None] * c).sum(0)
            outs.append(z)
        return s.head(s.drop(torch.stack(outs))).squeeze(-1)
model = Monitor().to(dev)
n_total = sum(p.numel() for p in model.parameters()); n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

L = a.maxlen - 2
def chunk(text):
    ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
    if a.keep == "headtail":  # first half of the chunk budget from the start, rest from the end
        cs = [ids[i:i + L] for i in range(0, max(len(ids), 1), L)]
        if len(cs) > a.max_chunks:
            h = a.max_chunks // 2
            t = ids[-(a.max_chunks - h) * L:]
            cs = cs[:h] + [t[i:i + L] for i in range(0, len(t), L)]
    elif a.keep == "tail":
        ids = ids[::-1]; cs = [c[::-1] for c in [ids[i:i + L] for i in range(0, max(len(ids), 1), L)][: a.max_chunks]][::-1]
    else:
        cs = [ids[i:i + L] for i in range(0, max(len(ids), 1), L)][: a.max_chunks]
    return cs, len(ids)
def batchify(items):
    ids, owner = [], []
    for b, cs in enumerate(items):
        for c in cs: ids.append([tok.cls_token_id] + c + [tok.sep_token_id]); owner.append(b)
    m = max(map(len, ids)); pad = tok.pad_token_id
    I = torch.tensor([x + [pad] * (m - len(x)) for x in ids]); M = (I != pad).long(); M[:, 0] = 1
    return I.to(dev), M.to(dev), torch.tensor(owner).to(dev)

def prep(rows): 
    c = [chunk(r["text"]) for r in rows]; return [x[0] for x in c], [x[1] for x in c]
tr = load("train")
MIXHELD = None
if a.mix:
    _m = load(a.mix); tr = tr + _m[::2]; MIXHELD = _m[1::2]; random.Random(a.seed).shuffle(tr)
if a.max_train: tr = tr[: a.max_train]
trc, trl = prep(tr); ytr = torch.tensor([r["label"] for r in tr], dtype=torch.float)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
steps = a.epochs * ((len(tr) + a.bs - 1) // a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)

@torch.no_grad()
def predict(chunks, bs=16):
    model.eval(); out = []
    for i in range(0, len(chunks), bs):
        I, M, O = batchify(chunks[i:i + bs]); out += torch.sigmoid(model(I, M, O, len(chunks[i:i + bs]))).cpu().tolist()
    return out
val = load("val"); valc, _ = prep(val); yv = [r["label"] for r in val]
curve, best, best_state = [], -1, None
t_start = time.time()
for ep in range(0 if a.load else a.epochs):
    model.train(); perm = np.random.permutation(len(tr)); tl = 0
    for i in range(0, len(perm), a.bs):
        idx = perm[i:i + a.bs]; I, M, O = batchify([trc[j] for j in idx])
        loss = nn.functional.binary_cross_entropy_with_logits(model(I, M, O, len(idx)), ytr[idx].to(dev))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tl += loss.item() * len(idx)
    pv = predict(valc); mv = metrics(yv, pv)
    curve.append(dict(epoch=ep + 1, train_loss=tl / len(tr), val_f1=mv["f1"], val_pr_auc=mv["pr_auc"], elapsed_s=time.time() - t_start))
    print(curve[-1], flush=True)
    if mv["pr_auc"] > best: best = mv["pr_auc"]; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
train_time = time.time() - t_start
if a.load:
    best_state = torch.load(HUB / "ckpt" / f"{a.load}.pt", map_location=dev)
model.load_state_dict(best_state)
if a.save:
    (HUB / "ckpt").mkdir(exist_ok=True); torch.save(best_state, HUB / "ckpt" / f"{a.name}.pt")
res = dict(args=vars(a), device=dev, params_total=n_total, params_trainable=n_train, train_time_s=train_time, curve=curve, sets={}, truncated_frac=float(np.mean([l > L * a.max_chunks for l in trl])))
preds = {}
thr = best_thr(yv, predict(valc))
for k in a.eval_sets.split(","):
    rows = MIXHELD if (a.mix and k == a.mix) else load(k); ch, ln = prep(rows); p = predict(ch); y = [r["label"] for r in rows]
    res["sets"][k] = metrics(y, p); res["sets"][k]["f1_valthr"] = metrics(y, p, thr)["f1"]
    preds[k] = {r["id"]: float(s) for r, s in zip(rows, p)}
    print(k, res["sets"][k], flush=True)
res["val_thr"] = thr
# single-trajectory latency (batch=1), 40 test trajectories
te = load("test")[:40]; tc, _ = prep(te); model.eval(); t0 = time.time()
for c in tc: predict([c], bs=1)
res["latency_ms_per_traj"] = (time.time() - t0) / len(tc) * 1000
json.dump(res, open(ROOT / f"results/runs/{a.name}.json", "w"), indent=1)
json.dump(preds, open(ROOT / f"results/runs/{a.name}.preds.json", "w"))
print("done", a.name, f"{train_time:.0f}s")
