# CPTF repository audit and review

## Original assessment

The repository contained a modular ADAS video pipeline, dataset adapters, LSTM training and evaluation code, historical results and a long README. The historical README presented older AUC values as current and used broad real-time and production language. The corrected local experiments already existed when this portfolio review began. Their source predictions were preserved.


## Changes

- Replaced the README with a concise research overview, corrected comparison, architecture and links to detailed documentation.
- Added methodology, dataset, architecture, experiment, limitation, consistency and GitHub presentation notes.
- Recalculated pooled metrics and generated ROC, precision–recall, confusion and paired-error figures from saved predictions.
- Added a reproducible paired track-bootstrap script and curated aggregate result tables. No models were retrained during this review.
- Added software tests, pytest configuration and missing metric/plot dependencies.
- Made dataset and experiment output paths configurable and added a guard against replacing completed corrected results. Existing numerical model settings remain unchanged.
- Kept historical outputs and local research evidence. Ignore rules exclude local data, caches, archives and one-off local workflow scripts from ordinary staging.

## Structure

```text
adas_pipeline/         Existing perception and training package
run_extraction.py      Corrected feature extraction
run_validated.py       Corrected grouped evaluation
scripts/               Metric and figure recalculation
results/jaad/          Corrected JAAD aggregates
results/pie/           Corrected PIE aggregates
results/analysis/      Aggregate error, fold and bootstrap tables
assets/figures/        Figures generated from saved predictions
docs/                  Methods, audit, limitations and review
tests/                 Software component tests
validation_tests/      Causality and alignment tests
```

Historical result files remain in place. Large corrected caches, raw predictions and prior reports stay local.

## Research consistency

The request supplied manuscript AUC and AP values. Recalculation from saved predictions matches those values to four decimal places. Direct comparison with the manuscript is unverified because CPTF.pdf was not available in the attachments. See [the consistency audit](experiment_audit.md).

The earlier README reported fusion AUC 0.781 on JAAD and 0.797 on PIE. The corrected values are 0.7044 and 0.7335. Different preprocessing and evaluation procedures prevent a direct attribution of the difference to a single change.

The corrected results support a limited conclusion. Fusion ranked better on PIE and worse on JAAD by pooled AUC. Both paired track-bootstrap difference intervals include zero. On PIE the fusion F1 was 0.1473 versus 0.1566 for trajectory at the selected thresholds. Ranking gains do not guarantee better thresholded decisions.

## Evidence and remaining gaps

Pooled metrics and paired bootstrap intervals were independently recalculated from saved predictions. Saved validation records support threshold consistency and reconstructed test-fold membership. The original validation probabilities and explicit train/validation memberships were not saved, limiting independent verification of threshold selection.

The JAAD and PIE pose estimators differ. Shared videos cross track folds. The selected subsets are not full-dataset benchmarks. No direct manuscript inspection or fresh training was performed. Exact model-weight hashes and full environment lockfiles remain to be captured.

An annotated Indian-road detector evaluation on 1,055 images reported precision 0.7579 and recall 0.3840 for the documented person/rider box protocol. It does not validate crossing intent. The unlabelled dashcam run produced 45 predicted episodes across 3,633 sampled frames. Actual crossing events were unavailable. End-to-end latency remains unverified.

## Checks

- Python 3.13.5, pytest 9.0.2 — 20 tests passed.
- Compilation of package, scripts and tests passed. Video, extraction and validation CLI help commands also succeeded.
- Saved prediction validation passed for all six combinations, including reconstructed test folds, fold metrics and model threshold metadata.
- Figure generation checked unique windows, matching labels and folds, and consistent within-fold thresholds.
- The paired bootstrap ran with seed 42 and 2,000 resamples. Intervals matched the saved analysis.
- Full extraction, model training, live video and UI execution were not rerun.

## Running

Install dependencies and run tests with `python -m pip install -r requirements-dev.txt` and `python -m pytest -v`. Follow [reproducibility](reproducibility.md) for dataset paths and fresh output directories. Legacy commands remain available and have separate behavior.

## Résumé bullets

Use these only after confirming your individual contribution.

- Developed or maintained a causal pose–trajectory feature pipeline for pedestrian crossing prediction.
- Evaluated three feature configurations on track-grouped JAAD and PIE folds, reporting mixed fusion results and paired uncertainty.
- Built or maintained reproducible metric recalculation, diagnostic figures and software checks for temporal leakage.

## LinkedIn description

CPTF is a research framework for studying whether estimated body posture complements pedestrian motion in crossing prediction. The project compares trajectory, pose and fusion on grouped JAAD and PIE evaluations and documents limitations in video generalisation and threshold selection.

## Interview preparation


## GitHub settings


## Review notes
