# Research consistency audit

The manuscript PDF was unavailable in the supplied attachments. The manuscript column below records only values supplied in the request. Direct text, figure and citation checks remain open.

| Claim | Manuscript reported | Historical README | Code evidence | Saved output and audit status |
|---|---|---|---|---|
| JAAD trajectory / fusion AUC | 0.7248 / 0.7044 | Older, higher figures | Corrected runner uses grouped folds | Recalculated 0.7248 / 0.7044 |
| PIE trajectory / fusion AUC | 0.7202 / 0.7335 | Older figures | Corrected runner uses grouped folds | Recalculated 0.7202 / 0.7335 |
| PIE trajectory / fusion AP | 0.1457 / 0.2107 | Not current | AP from held-out scores | Recalculated 0.1457 / 0.2107 |
| Eight trajectory and ten pose features | Not independently read | Historical descriptions | Canonical feature slices | Code verified |
| Five-fold evaluation | Not independently read | Historical experiments differ | Stratified track grouping and inner validation | Fold records supported by saved predictions |
| Unseen-video generalisation | Not supplied | Broad claims require qualification | Track grouping allows shared videos | Not established |
| Real-time ADAS | Not supplied | Historical real-time language | Separate inference pipeline | End-to-end latency unverified |
| Indian-road testing | Not supplied | Historical demonstrations | Video path has detector and tracker | Qualitative only; no crossing ground truth |

## Evidence categories

- Reproduced here — pooled metrics and curves calculated from saved raw predictions using `scripts/generate_figures.py`. The script checks duplicate windows, label and fold alignment, and constant thresholds within folds.
- Saved evidence — fold logs, prediction files and prior bootstrap analyses in the local corrected results directory. These were not retrained during this audit.
- Request-only — the manuscript numbers quoted above. The manuscript itself was unavailable.
- Historical — original tracked results and prior README claims. Preserved for provenance and superseded for the corrected comparison.
- Unverified — manuscript wording, full end-to-end training reproducibility and performance on unseen videos.

## Leakage and provenance

Corrected feature extraction uses backward differences and disables whole-track direction mirroring. Observation and target intervals are disjoint. Track-level partitioning prevents direct reuse of a track across folds, but video overlap remains. Ground-truth auxiliary labels are available in legacy code and must remain disabled for the corrected models. Cache filenames do not cryptographically establish model-weight provenance. Older caches must not be mixed with corrected caches.

The audit checks the saved prediction records for consistency. It cannot reconstruct training-only normalization or prove threshold selection from prediction CSVs alone. Saved training code selects thresholds on validation data.


## Claim inventory

| Topic | Evidence | Status |
|---|---|---|
| Dataset selection | Extraction selects 150 JAAD IDs and PIE sets 01, 02, 05 | Code verified |
| Usable clips | 78 JAAD and 9 PIE videos contribute evaluated windows | Saved data |
| Dataset sizes | JAAD 1,919 windows / 138 tracks; PIE 11,251 / 217 | Saved data |
| Frame rates | Fixed stride 3; nominal 30 fps varies across JAAD clips | Timing is approximate |
| Sampling | Window stride 2, observation 16, horizon 15 | Code verified |
| Features | 8 kinematic and 10 pose channels; auxiliary labels disabled | Code verified |
| Pose | JAAD YOLO-pose; PIE RTMPose | Saved run configuration |
| Architecture | Two-layer LSTM with linear head | Code verified |
| Cross-validation | Five stratified track folds, inner validation | Code and reconstructed test folds |
| Single split | Separate 70/15/15-style configuration with hidden size 64 | Saved exploratory run |
| Class imbalance | Positive windows 28.9% JAAD and 5.4% PIE | Recalculated |
| Thresholds | Validation calibration; saved thresholds agree with model metadata | Consistent, validation scores unavailable |
| Precision, recall, F1 | Fold thresholds applied to held-out probabilities | Recalculated |
| Average precision | PIE trajectory 0.1457 and fusion 0.2107 | Recalculated |
| Indian roads | IDD box precision 0.7579 and recall 0.3840; unlabelled video has no crossing ground truth | Saved detection and qualitative evidence |
| Leakage prevention | Backward differences, disjoint observation and target, track grouping | Code verified with limitations |
| Manuscript text and figures | PDF unavailable | Unverified |

The separate PIE single-split pose comparisons reported fusion AUC of 0.7434 with YOLO-pose and 0.7184 with RTMPose. These are exploratory results under a different training configuration. They do not establish an estimator ranking across the grouped experiments.

The old README's JAAD fusion AUC of 0.781 and PIE fusion AUC of 0.797 belong to historical experiments. The changes involve preprocessing and evaluation, so the difference cannot be assigned to one cause. The corrected comparison supersedes those headlines.
