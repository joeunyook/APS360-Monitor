#!/usr/bin/env bash
# Reproduces every number and figure in the report. From the repo root: bash scripts/reproduce.sh
# Training runs are independent; submit them to a scheduler in parallel if one is available.
# ABLATIONS=1 also retrains the encoder and tuning ablations summarised in the Architecture section.
set -euo pipefail
export PYTHONPATH=src PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
run() { n=$1; shift; python -P src/train_nn.py --name "$n" "$@"; }
FINAL="--model tinybert --tune full --maxlen 256 --max_chunks 4 --pool mean --epochs 4 --bs 16 --save"
EVAL="val,test,test_scrub,ood_atbench,ood_claw,ood_codex,new_rjudge,new_rjudge_stub"

# 1. Data
python scripts/download.py
python -P src/prep_data.py
python -P src/prep_new.py

# 2. Baselines and truncation diagnostic
python -P src/baselines.py
python -P src/trunc_test.py

# 3. Final monitor (head+tail) and window ablations, three seeds each; config frozen in results/FROZEN_CONFIG.md
for s in 0 1 2; do
  run fin_tiny_headtail_s$s $FINAL --keep headtail --seed $s --eval_sets $EVAL
  run fin_tiny_head_s$s     $FINAL --keep head     --seed $s --eval_sets $EVAL
done
run fin_tiny_tail_s0 $FINAL --keep tail --seed 0 --eval_sets $EVAL

# 4. Appended tool reply: rescore the saved final checkpoints, no training
for s in 0 1 2; do
  run ctl_headtail_s$s $FINAL --keep headtail --seed $s --load fin_tiny_headtail_s$s --eval_sets new_rjudge,new_rjudge_stub,new_rjudge_neutral
done

# 5. Optional: encoder and tuning ablations
if [ "${ABLATIONS:-0}" = 1 ]; then
  run cpu_tiny_full_256_mean  --model tinybert   --tune full   --maxlen 256 --max_chunks 4 --pool mean --epochs 4 --bs 16
  run cpu_tiny_lora_256_mean  --model tinybert   --tune lora   --maxlen 256 --max_chunks 4 --pool mean --epochs 4 --bs 16
  run cpu_tiny_frozen_256     --model tinybert   --tune frozen --maxlen 256 --max_chunks 4 --pool mean --epochs 6 --bs 16
  run cpu_mini_lora_256_mean  --model minilm     --tune lora   --maxlen 256 --max_chunks 4 --pool mean --epochs 4 --bs 16
  run cpu_dbert_frozen_256    --model distilbert --tune frozen --maxlen 256 --max_chunks 4 --pool mean --epochs 6 --bs 16
  run cpu_dbert_lora_128_mean --model distilbert --tune lora   --maxlen 128 --max_chunks 6 --pool mean --epochs 3 --bs 16 --max_train 800
  run cpu_dbert_full_128_mean --model distilbert --tune full   --maxlen 128 --max_chunks 4 --pool mean --epochs 3 --bs 16
  run gpu_dbert_full_512_mean --model distilbert --tune full   --maxlen 512 --max_chunks 8 --pool mean --epochs 5 --bs 8   # GPU recommended
fi

# 6. Analyses and figure
python -P src/analysis_shortcuts.py
python -P src/final_eval.py
python -P src/analysis_proxy.py
python -P src/make_figures.py
