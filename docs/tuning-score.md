# Autoencoder reconstruction-score tuning

The raw mean had the highest average precision (0.7635) and peak F1 (0.7800) across the seven scores explored. The empirical tail mean had the strongest transformed score (AP 0.6935, peak F1 0.7744). All seven scores reached peak F1 at Q90, which produced at least 66 false-alarm episodes per valid day.

## Method

The saved GPU-trained autoencoder and scaler provided 5-minute feature reconstruction in standardized space via the existing CPU reload path. Each sensor's MSE averages the squared residuals of its five features. Transform statistics came from the final 28,073 of 140,362 chronological normal reference rows, from May 7 at 07:38 through May 31 at 23:51. The network used this same holdout for early stopping. Each transformed score used either the sensor MSE divided by its holdout Q95 (with a denominator floor of 1e-12) or the negative log of the smoothed empirical upper-tail probability. The tail count uses holdout MSEs strictly greater than the observed MSE and adds one to both the count and the denominator. Mean, top-two mean, and max were computed across the seven transformed sensor values.

Each candidate's thresholds came from its own 5,005 calibration scores at Q90, Q95, Q97.5, Q99, and Q99.5. The alert rule was score strictly greater than the threshold. The shared evaluator received fully aligned calibration and validation scores before restricting metrics to June 5 inclusive through June 22 exclusive, 2020. The interval contains 21,078 valid minutes, including 1,353 on June 12, and all 3,151 E03 minutes, of which 2,861 are valid. The raw mean reproduced both saved full score series to a maximum absolute difference of 2.22e-16. The test period was excluded from scoring.

## Validation results

| Score | AP | Best Q | Precision | Recall | F1 | E03 delay (min) | False episodes per valid day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw mean | .7635 | 90 | .6398 | .9990 | .7800 | 0 | 66.815 |
| Holdout Q95 ratios, mean | .6690 | 90 | .6123 | .9986 | .7591 | 0 | 79.863 |
| Holdout Q95 ratios, top-two mean | .5748 | 90 | .5855 | .9311 | .7189 | 0 | 92.639 |
| Holdout Q95 ratios, max | .5065 | 90 | .5011 | .6529 | .5670 | 0 | 97.216 |
| Empirical tail, mean | .6935 | 90 | .6318 | 1.0000 | .7744 | 0 | 66.746 |
| Empirical tail, top-two mean | .5512 | 90 | .5917 | .8840 | .7089 | 0 | 81.913 |
| Empirical tail, max | .4633 | 90 | .5067 | .6749 | .5788 | 0 | 97.421 |

At the original Q95 operating point, the raw mean reproduced precision 0.7678, recall 0.7511, F1 0.7594, zero-minute delay, and 26.712 false-alarm episodes per valid day.

| Illustrative budget (false episodes per valid day) | Highest-F1 feasible configuration | F1 | Recall | E03 delay (min) | Observed false episodes per valid day |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Empirical tail mean, Q99 | .0150 | .0077 | 2026 | .956 |
| 5 | Empirical tail mean, Q99 | .0150 | .0077 | 2026 | .956 |
| 10 | Raw mean, Q97.5 | .4934 | .3537 | 0 | 7.720 |

The best transformed configuration within 10 false episodes per valid day was tail mean Q97.5 (F1 0.1843, recall 0.1094, 20-minute delay, 7.105 false episodes per valid day). The Q95-ratio top-two mean and max met the three numerical budgets only at quantiles that missed E03. The snapshot gives every feasible quantile and identifies where feasible quantiles also detected E03.

These operating points describe one validation incident. The peak-F1 configuration determines which score files the experiment exports. Model and threshold selection for a final test remain separate decisions.

## Reproduce

Run from this worktree with `$root` set to the repository checkout containing the original processed data and model artifacts.

~~~powershell
& "$root/.venv/Scripts/python.exe" -m src.score_tuning @(
    '--features', "$root/data/processed/features.csv"
    '--timeline', "$root/data/processed/timeline.csv"
    '--reference-features', "$root/data/processed/train_reference_features.csv"
    '--model-dir', "$root/artifacts/autoencoder_gpu_20261205"
    '--baseline-calibration-scores', "$root/outputs/autoencoder_gpu_20261205/calibration_scores.csv"
    '--baseline-validation-scores', "$root/outputs/autoencoder_gpu_20261205/validation_scores.csv"
    '--out-dir', 'outputs/tune-score'
    '--snapshot', 'docs/experiments/tuning-score.json'
)
~~~

The [snapshot](experiments/tuning-score.json) records all 35 operating points, hashes, seeds, command, and environment. The ignored output directory holds the exact sorted sensor MSEs, sensor Q95 statistics, and the selected candidate's full aligned calibration and validation score files.
