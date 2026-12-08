# Final model, frozen 2026-12-07T23:12:40-07:00 before any score on new_rjudge was computed
TinyBERT-4L, full fine-tuning, L=256, K=4 windows, mean pooling, --keep headtail (2 head + 2 tail windows),
AdamW one-cycle peak 5e-5, bs 16, 4 epochs, best epoch by AgentDoG val PR-AUC, threshold 0.5. Seeds 0,1,2.
No hyperparameter changes vs the progress-report TinyBERT config; only the window selection rule changes.
Comparators (same recipe): --keep head (seeds 0,1,2), --keep tail (seed 0). Baselines refit on AgentDoG train only.
new_rjudge is scored once, after all runs finish; it is never used for selection.
