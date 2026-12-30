# Limitations

- JAAD and the selected PIE sets represent limited locations, viewpoints and pedestrian behavior. The selected subsets do not establish geographic generalisation.
- Track-disjoint folds can share videos, camera conditions and scene context. A video-disjoint evaluation is needed.
- Class imbalance differs substantially between datasets. Precision and average precision depend on prevalence.
- Overlapping windows are correlated. Track-cluster bootstrap intervals account for within-track dependence but may understate shared-video dependence.
- Annotation boxes simplify the research task. Small or occluded pedestrians may be missed or poorly localized in video inference.
- Pose keypoints can be missing or noisy. Zero-filled features can conflate absence with a genuine neutral value. Estimator differences are confounded with dataset differences.
- Track fragmentation can shorten observations and reduce eligible windows. Detector, tracker and pose errors propagate into intent estimates.
- Thresholds trade false alarms against missed crossings. Safety decisions require calibrated operating points and system-level validation.
- The dashcam demonstration lacks crossing ground truth. Predicted episodes are not verified crossings. The separate annotated Indian-road detector evaluation measures boxes, not crossing intent.
- No end-to-end real-time or production-readiness claim is established. The saved model-only timing excludes feature extraction and perception.
