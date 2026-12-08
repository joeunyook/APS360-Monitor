"""Download datasets into data/raw and encoder weights into models/ (needs internet; run once).
Usage: python scripts/download.py"""
import pathlib, subprocess
from huggingface_hub import snapshot_download

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATASETS = ["AgentDoG1.0-Training-Data", "ATBench", "ATBench-Claw", "ATBench-Codex"]
MODELS = ["huawei-noah/TinyBERT_General_4L_312D", "microsoft/MiniLM-L12-H384-uncased", "distilbert/distilbert-base-uncased"]
RJUDGE = ("https://github.com/Lordog/R-Judge.git", "83ce301da3ad50dd8b397e772863f5411c3d3dc2")

for d in DATASETS:
    snapshot_download(f"AI45Research/{d}", repo_type="dataset", local_dir=ROOT / "data/raw" / d)
for m in MODELS:  # cache layout expected by src/train_nn.py: models/models--<org>--<name>/snapshots/<hash>
    snapshot_download(m, cache_dir=ROOT / "models", allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin"])
rj = ROOT / "data/raw/new/R-Judge"
if not rj.exists():
    subprocess.run(["git", "clone", "-q", RJUDGE[0], str(rj)], check=True)
subprocess.run(["git", "-C", str(rj), "checkout", "-q", RJUDGE[1]], check=True)
print("done")
