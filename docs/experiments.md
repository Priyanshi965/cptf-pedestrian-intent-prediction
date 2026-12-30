# Experiments

## Corrected pooled evaluation

| Dataset | Model | ROC-AUC | AP | F1 | Recall |
|---|---|---:|---:|---:|---:|
| JAAD | Trajectory | 0.7248 | 0.5312 | 0.4798 | 0.7292 |
| JAAD | Pose | 0.6934 | 0.4154 | 0.5351 | 0.7906 |
| JAAD | Fusion | 0.7044 | 0.4511 | 0.5191 | 0.6390 |
| PIE | Trajectory | 0.7202 | 0.1457 | 0.1566 | 0.7587 |
| PIE | Pose | 0.7288 | 0.1926 | 0.1602 | 0.7620 |
| PIE | Fusion | 0.7335 | 0.2107 | 0.1473 | 0.7702 |

Full counts and metrics are in [JAAD](../results/jaad/pooled_metrics.json) and [PIE](../results/pie/pooled_metrics.json). Figures and these aggregates were recalculated from the saved out-of-fold prediction CSVs during this audit. The original predictions remain local.

![PIE confusion matrices](../assets/figures/pie_confusion.png)

![JAAD confusion matrices](../assets/figures/jaad_confusion.png)

## Paired comparisons

The saved track-cluster bootstrap analysis uses 2,000 paired resamples. Fusion minus trajectory pooled ROC-AUC is about -0.0204 on JAAD (95% interval -0.0815 to 0.0406) and +0.0133 on PIE (-0.0262 to 0.0561). Both intervals include zero. These intervals condition on fitted out-of-fold predictions and omit model retraining uncertainty. Shared videos may introduce additional dependence.

## Errors and limitations

On JAAD fusion corrected 398 trajectory false positives and 58 false negatives, while introducing 128 false positives and 108 false negatives. On PIE it corrected 1,099 false positives and 69 false negatives while introducing 1,558 false positives and 62 false negatives. Counts refer to overlapping windows, not independent people.

Pose keypoint coverage on eligible extracted timelines was approximately 0.639 for JAAD YOLO and 0.834 for PIE RTMPose. Dataset, estimator and selection differences confound that comparison. A separate PIE single-split pose-backend comparison is exploratory and uses a different training configuration.

Positive prevalence was 28.9% on JAAD and 5.4% on PIE. AP therefore needs to be interpreted alongside prevalence. Track grouping permits video sharing across test folds, including 28 of 78 JAAD videos and 8 of 9 PIE videos. See [limitations](limitations.md).


![Paired error transitions](../assets/figures/paired_errors.png)

The aggregate [error strata](../results/analysis/error_analysis.csv), [fold metrics](../results/analysis/fold_metrics.csv) and [bootstrap intervals](../results/analysis/statistical_results.csv) retain counts and denominators. Missing values denote unavailable or undefined metrics. Pose coverage is a track-level aggregate.
