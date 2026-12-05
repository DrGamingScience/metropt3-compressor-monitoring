# Autoencoder model tuning on CUDA

This experiment varies the Autoencoder bottleneck dimension and Adam weight decay. All comparisons use the same calibration rows and the 21,078 valid minutes in `[2020-06-05, 2020-06-22)`. The validation window retains June 12's constant-data segment and all 3,151 timeline minutes of E03, of which 2,861 have scores.

## Method

- The first 112,289 chronological rows of the 140,362-row reference train fit the StandardScaler and optimize the weights. The last 28,073 drive early stopping. The reconstructed reference matched `train_reference_features.csv` exactly.
- Training used float64 on the RTX 5060 Ti with deterministic PyTorch algorithms and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Weights initialize on CPU and then move to CUDA. The seeded minibatch permutation is on CPU. Adam uses learning rate .001, batch size 256, at most 200 epochs and patience 15 with a minimum improvement of 1e-6. The lowest holdout MSE state is restored.
- The seed-42 grid covers latent dimensions 4, 8 and 16 with weight decay 0 and .0001. The verified GPU artifact supplies latent 8, decay 0, seed 42. The two highest seed-42 AP configurations are each evaluated at seeds 7 and 123. Their final exploratory order uses the mean of all three seed AP values. The reported standard deviation uses those three values as the population.
- Scores are mean standardized reconstruction MSE. Calibration and full validation score inputs are aligned against the canonical timeline before evaluation is restricted to the window. Calibration quantiles Q90, Q95, Q97.5, Q99 and Q99.5 use the original `score > threshold` rule and the shared evaluator's episode grouping. AP uses the raw score and is constant across thresholds for each run.

## Results

The baseline reproduced AP 0.7635121. At Q95 it had precision 0.7678, recall 0.7511, F1 0.7594, E03 delay 0 minutes and 26.71 false-alarm episodes per valid day.

The per-seed F1 maxima use the best quantile in hindsight on the same validation window.

| Latent | Decay | Seed | AP | Q at max F1 | Precision | Recall | F1 | E03 delay (min) | False-alarm episodes/valid day | GPU fit (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0 | 42 | 0.917171 | Q97.5 | 0.9432 | 0.9979 | 0.9698 | 6 | 2.80 | 38.0 |
| 4 | 0.0001 | 42 | 0.902348 | Q97.5 | 0.9414 | 1.0000 | 0.9698 | 0 | 3.21 | 29.6 |
| 8 | 0 | 42 | 0.763512 | Q90 | 0.6398 | 0.9990 | 0.7800 | 0 | 66.81 | reused |
| 8 | 0.0001 | 42 | 0.871615 | Q95 | 0.8224 | 1.0000 | 0.9025 | 0 | 26.10 | 114.4 |
| 16 | 0 | 42 | 0.727794 | Q95 | 0.7466 | 0.7169 | 0.7315 | 0 | 28.35 | 51.0 |
| 16 | 0.0001 | 42 | 0.561937 | Q90 | 0.5408 | 0.6942 | 0.6080 | 0 | 72.55 | 27.6 |
| 4 | 0 | 7 | 0.901950 | Q99 | 0.9571 | 0.9972 | 0.9767 | 5 | 1.02 | 33.7 |
| 4 | 0 | 123 | 0.822966 | Q95 | 0.8336 | 1.0000 | 0.9093 | 0 | 14.42 | 60.2 |
| 4 | 0.0001 | 7 | 0.872321 | Q97.5 | 0.9283 | 1.0000 | 0.9628 | 0 | 5.12 | 20.9 |
| 4 | 0.0001 | 123 | 0.895159 | Q99 | 0.9587 | 0.9990 | 0.9784 | 3 | 1.23 | 27.6 |

### Paired-seed AP

The latent-8 baseline was evaluated at seed 42. The paired means and standard deviations cover the two shortlisted latent-4 configurations.

| Rank by mean AP | Latent | Decay | Seed 42 | Seed 7 | Seed 123 | Mean | Population SD |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 0.0001 | 0.902348 | 0.872321 | 0.895159 | 0.889943 | 0.012802 |
| 2 | 4 | 0 | 0.917171 | 0.901950 | 0.822966 | 0.880695 | 0.041291 |

### Threshold stability across paired seeds

Each row holds the calibration quantile fixed across the three seeds. The table reports the mean and population standard deviation for each metric.

| Latent | Decay | Quantile | F1 mean +/- SD | Recall mean +/- SD | False-alarm episodes/valid day mean +/- SD | E03 delays in minutes (42 / 7 / 123) |
|---:|---:|---:|---:|---:|---:|:---|
| 4 | 0.0001 | Q90 | 0.7932 +/- 0.0131 | 1.0000 +/- 0.0000 | 44.52 +/- 8.39 | 0 / 0 / 0 |
| 4 | 0.0001 | Q95 | 0.9213 +/- 0.0061 | 1.0000 +/- 0.0000 | 13.05 +/- 2.29 | 0 / 0 / 0 |
| 4 | 0.0001 | Q97.5 | 0.9662 +/- 0.0029 | 1.0000 +/- 0.0000 | 3.89 +/- 0.87 | 0 / 0 / 0 |
| 4 | 0.0001 | Q99 | 0.8710 +/- 0.0765 | 0.8122 +/- 0.1323 | 1.12 +/- 0.48 | 22 / 0 / 3 |
| 4 | 0.0001 | Q99.5 | 0.5086 +/- 0.3286 | 0.4288 +/- 0.3475 | 0.80 +/- 0.28 | 44 / 53 / 16 |
| 4 | 0 | Q90 | 0.7857 +/- 0.0123 | 1.0000 +/- 0.0000 | 51.83 +/- 6.99 | 0 / 0 / 0 |
| 4 | 0 | Q95 | 0.9191 +/- 0.0069 | 1.0000 +/- 0.0000 | 15.60 +/- 1.31 | 0 / 0 / 0 |
| 4 | 0 | Q97.5 | 0.8924 +/- 0.1086 | 0.8757 +/- 0.1743 | 3.73 +/- 1.04 | 6 / 0 / 7 |
| 4 | 0 | Q99 | 0.6036 +/- 0.4167 | 0.5723 +/- 0.4137 | 1.02 +/- 0.00 | 20 / 5 / 338 |
| 4 | 0 | Q99.5 | 0.4538 +/- 0.3109 | 0.3521 +/- 0.2438 | 0.91 +/- 0.09 | 28 / 28 / 2026 |

Latent 4 with decay .0001 ranked first by mean AP. At the same Q97.5 across seeds, it had mean F1 .9662 and detected E03 immediately with full recall in all three runs. False-alarm episode rates were 3.21, 5.12 and 3.35 per valid day for seeds 42, 7 and 123. This met the illustrative 5-episode budget in two runs and the 10-episode budget in all three.

The highest observed F1 was 0.9784 for latent 4, decay 0.0001, seed 123 at Q99. Its recall was 0.9990, E03 delay was 3 minutes and it generated 1.23 false-alarm episodes per valid day.

### False-alarm episode budgets

Budgets below are illustrative upper limits per 1,440 valid minutes. Each row counts all run-quantile combinations meeting the budget and shows the highest observed F1 among them.

| Budget | Points within budget | Points detecting E03 | Best F1 | Recall | E03 delay (min) | Episodes/valid day | Latent / decay / seed / quantile |
|---:|---:|---:|---:|---:|---:|---:|:---|
| 1 | 13 | 10 | 0.8282 | 0.7288 | 22 | 0.48 | 4 / 0.0001 / 42 / Q99 |
| 5 | 24 | 21 | 0.9784 | 0.9990 | 3 | 1.23 | 4 / 0.0001 / 123 / Q99 |
| 10 | 30 | 27 | 0.9784 | 0.9990 | 3 | 1.23 | 4 / 0.0001 / 123 / Q99 |

The nine fresh fits used a combined 403.1 seconds of training time. Their largest peak CUDA allocation was 125.2 MiB.

These measurements use one validation incident. The paired seeds measure a source of training variability on that same incident. Architecture selection and the F1 and episode-budget comparisons are exploratory. Final test performance is unmeasured.

## Reproduction

From the model worktree under `outputs/tuning_worktrees/model`, use the CUDA PyTorch environment and unused output directories.

```powershell
& '../../../outputs/autoencoder_gpu_20261205/venv/Scripts/python.exe' -m src.model_tuning --data-dir ../../../data/processed --baseline-model ../../../artifacts/autoencoder_gpu_20261205 --artifact-dir artifacts/model_tuning --out-dir outputs/model_tuning/sweep
& '../../../.venv/Scripts/python.exe' -m pytest -q
```

The [result snapshot](experiments/tuning-autoencoder.json) records the executed command, versions, input, code, model and score SHA-256 values, the AP ranking and all 50 operating points. Its `git_commit` identifies the sweep's base commit. The source checksums cover the files used during execution and the corresponding Git blobs. The sweep used the implementation preserved in commit `0a5d34e`. A later inference fix lets callers score a CUDA-resident fit directly. The fixed scorer reproduced every saved CPU score exactly.

Local `artifacts/model_tuning/<run>/` directories hold the CPU-loadable weights, scaler and full optimization and holdout histories. The baseline is a verified copy of its original artifact. Local `outputs/model_tuning/sweep/<run>/` directories hold the score CSVs and detailed evaluation. The runner checks exact score equality on every calibration and full validation row before and after reloading each artifact. The CPU-only PyTorch 2.10.0 build also reproduced all 365,470 exported score values exactly after loading the ten artifacts.
