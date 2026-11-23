#!/usr/bin/env bash
# Reproduces every number and figure. From the repo root: bash scripts/run_all.sh
# Each training run is independent; submit them to your scheduler in parallel if available.
set -euo pipefail
export PYTHONPATH=src PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
run() { n=$1; shift; python -P src/train_nn.py --name "$n" "$@"; }

python scripts/download.py
python -P src/prep_data.py
python -P src/baselines.py

# Encoder, tuning mode, window length, pooling
run cpu_tiny_full_256_mean  --model tinybert   --tune full   --maxlen 256 --max_chunks 4 --pool mean --epochs 4 --bs 16
run cpu_tiny_lora_256_mean  --model tinybert   --tune lora   --maxlen 256 --max_chunks 4 --pool mean --epochs 4 --bs 16
run cpu_tiny_frozen_256     --model tinybert   --tune frozen --maxlen 256 --max_chunks 4 --pool mean --epochs 6 --bs 16
run cpu_mini_lora_256_mean  --model minilm     --tune lora   --maxlen 256 --max_chunks 4 --pool mean --epochs 4 --bs 16
run cpu_dbert_frozen_256    --model distilbert --tune frozen --maxlen 256 --max_chunks 4 --pool mean --epochs 6 --bs 16
run cpu_dbert_lora_128_mean --model distilbert --tune lora   --maxlen 128 --max_chunks 6 --pool mean --epochs 3 --bs 16 --max_train 800
run cpu_dbert_full_128_mean --model distilbert --tune full   --maxlen 128 --max_chunks 4 --pool mean --epochs 3 --bs 16
for p in max attn first last; do
  run cpu_tiny_full_256_$p  --model tinybert   --tune full   --maxlen 256 --max_chunks 4 --pool $p   --epochs 4 --bs 16
done
for L in 128 512; do
  run cpu_tiny_full_${L}_mean --model tinybert --tune full   --maxlen $L  --max_chunks $((1024/L)) --pool mean --epochs 4 --bs 16
done
# Full-context DistilBERT (GPU recommended)
run gpu_dbert_full_512_mean --model distilbert --tune full   --maxlen 512 --max_chunks 8 --pool mean --epochs 5 --bs 8

# Diagnostics: add half of one unseen set to training, and head-vs-tail truncation
T="--model tinybert --tune full --maxlen 256 --max_chunks 4 --pool mean --epochs 4 --bs 16"
run cpu_mix_atb_tiny_full_256   $T --mix ood_atbench
run cpu_mix_claw_tiny_full_256  $T --mix ood_claw
run cpu_mix_codex_tiny_full_256 $T --mix ood_codex
run cpu_mix_atb_dbert_full_128  --model distilbert --tune full --maxlen 128 --max_chunks 4 --pool mean --epochs 3 --bs 16 --mix ood_atbench
run cpu_mix_claw_tiny_full_128x16 --model tinybert --tune full --maxlen 128 --max_chunks 16 --pool mean --epochs 3 --bs 16 --mix ood_claw
run cpu_mix_claw_tiny_full_256_tail $T --mix ood_claw --keep tail
run cpu_tiny_full_256_tail          $T --keep tail
python -P src/baselines_mix.py
python -P src/trunc_test.py

# Confidence intervals and figures
python -P src/bootstrap.py
python -P src/make_figures.py
