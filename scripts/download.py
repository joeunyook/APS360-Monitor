"""Download datasets into data/raw and encoder weights into models/ (needs internet; run once).
Usage: python scripts/download.py"""
import pathlib
from huggingface_hub import snapshot_download

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATASETS = ["AgentDoG1.0-Training-Data", "ATBench", "ATBench-Claw", "ATBench-Codex"]
MODELS = ["distilbert/distilbert-base-uncased", "huawei-noah/TinyBERT_General_4L_312D", "microsoft/MiniLM-L12-H384-uncased"]

for d in DATASETS:
    snapshot_download(f"AI45Research/{d}", repo_type="dataset", local_dir=ROOT / "data/raw" / d)
for m in MODELS:  # cache layout expected by src/train_nn.py: models/models--<org>--<name>/snapshots/<hash>
    snapshot_download(m, cache_dir=ROOT / "models", allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin"])
print("done")
