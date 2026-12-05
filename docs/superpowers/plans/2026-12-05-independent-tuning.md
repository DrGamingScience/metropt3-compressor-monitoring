# Independent Autoencoder tuning experiments

User authorization: implement threshold/alert tuning, reconstruction-score tuning,
and model tuning on separate branches, then report results. Execute independently
from `3f261ca`; retain each branch locally, without merge, push, or GitHub messages.

## Shared requirements

- Dataset source, features, reference train and calibration stay unchanged.
- Evaluate only `[2020-06-05, 2020-06-22)` on the same valid timestamps; preserve
  all E03 minutes. No test scores or metrics. Keep June12 constant data included.
- Reuse the shared evaluator and strict full-input alignment before cropping.
- Baseline: GPU model in `artifacts/autoencoder_gpu_20261205`; Q95 AP .7635121,
  precision .7677742, recall .7511360, F1 .7593640, delay 0m, 26.7122 episodes/day.
- Save machine-readable results, input/model/code hashes, seeds, environment,
  and commands. Compact results/docs committed; large artifacts/logs ignored.
- Score/model experiments keep the existing per-minute alert rule. Alert tuning
  keeps the baseline scores/model. Do not combine improvements in this phase.
- No definitive winner based on one validation event: distinguish exploration,
  configuration selection, and final test. Compare AP on identical timestamps.
- Report best F1, delay, recall, and episode-budget feasibility (1/5/10 per valid
  day), without claiming those budgets are agreed operational requirements.
- Meaningful TDD for new calculations; full suite once per branch; no test
  data used even to rank candidates. Parent coordinates review; no nested agents.

## Task 1: Thresholds and causal alert persistence

Branch `experiment/tune-alerts`, worktree `outputs/tuning_worktrees/alerts`.
Create `src/alert_tuning.py`, `tests/test_alert_tuning.py`,
`docs/tuning-alerts.md`, and compact snapshot under `docs/experiments/`.
Use fixed quantiles .85,.90,.925,.95,.975,.99,.995. Policies (m,k): (1,1),
(2,3),(3,5),(4,5),(5,10). Require k consecutive valid minute-grid observations,
at least m threshold exceedances in the last k, and current score > threshold.
Reset history on invalid/missing minutes and period boundaries. These causal
policies intentionally trade missed short events/latency for fewer alerts.
Evaluate applied alerts with existing evaluator metric logic; AP must remain
the raw continuous-score AP, explicitly labeled. Do not reinterpret binary
alert AP as detector AP. Include unchanged baseline (Q95,1/1) and budget tables.
Tests: no future lookahead, gap/invalid resets, current-below-threshold stops,
warmup k-minute rule, and baseline equivalence to shared evaluator.

## Task 2: Reconstruction error scoring

Branch `experiment/tune-score`, worktree `outputs/tuning_worktrees/scoring`.
Create `src/score_tuning.py`, `tests/test_score_tuning.py`,
`docs/tuning-score.md`, and compact snapshot under `docs/experiments/`.
Keep the baseline fitted network/scaler. Fit residual transforms ONLY on the
20% chronological normal holdout (28073 rows), never calibration or validation.
Candidates: raw mean of seven sensor MSEs (baseline); divide each sensor MSE by
its holdout q95 with denominator floor 1e-12, then mean/top2-mean/max; empirical
upper-tail surprise per sensor using holdout reference, then mean/top2-mean/max.
Tail: (N - searchsorted(sorted_reference,x,side='right') + 1)/(N+1), -log(tail).
Fit/calibrate each candidate independently; quantiles .90,.95,.975,.99,.995.
No labels in fitted transforms. Save reference stats and winning candidate
calibration/validation scores for reproducibility. Report AP, best F1 per
candidate, and episode budgets. Tests: hand-computed transforms/ties/floor,
finite outputs, batch invariance, and baseline mean equals existing score.

## Task 3: Autoencoder model parameters on GPU

Branch `experiment/tune-autoencoder`, worktree `outputs/tuning_worktrees/model`.
Create `src/model_tuning.py`, `tests/test_model_tuning.py`,
`docs/tuning-autoencoder.md`, and compact snapshot under `docs/experiments/`.
Use CUDA RTX5060Ti, float64, deterministic algorithms with CUDA workspace config.
CPU-initialized seeded weights then transfer to CUDA; tensors on CUDA. Same
80/20 reference split, optimization-only StandardScaler, Adam lr .001, batch256,
max200 epochs, patience15,min_delta1e-6, restore best holdout state.
Sweep latent 4/8/16 and weight_decay 0/1e-4 at seed42. Can reuse the verified
baseline latent8/decay0 seed42 artifact. Select two configs by validation AP at
seed42, then run BOTH seeds7 and123 for BOTH configs (ten evaluated runs total).
Rank shortlisted configs by mean AP across seeds, report mean/std and all seeds;
do not select a lucky seed as the winner. Plain mean MSE score and original
alert rule, quantiles .90,.95,.975,.99,.995. Save every model/scaler/training
history; use architecture-aware reload and prove reload scoring equality.
Tests: parameterized dimensions, optimization-only scaling, best-state restore,
save/reload for non-default latent. Small CPU synthetic tests allowed; actual
fits must assert CUDA and record GPU memory allocation and timings.

## Review and report

Each worker writes a report to `outputs/tuning_coordination/task-N-report.md`,
including commits, TDD evidence and full-suite results. Controller reviews each
branch independently, resolves findings, then writes `docs/tuning-summary.md`
on `experiment/tuning-summary` with links to all branches and local outputs.

Preflight: all tasks share read-only baseline inputs and evaluator, never write
the same files. Task3 is the only GPU consumer. Relative output directories
live in each worktree; root inputs/venvs are passed via absolute paths.
