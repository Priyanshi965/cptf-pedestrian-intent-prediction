# Implementation review

## Module map

| Area | Files | Review notes |
|---|---|---|
| Configuration | config.py | Defaults cover frame sampling, pose and model settings. Dataset roots can be overridden. |
| Orchestration | main.py, pipeline_runner.py | Staged video execution and checkpoint reuse. Checkpoint provenance is not validated. |
| Ingestion | modules/input_handler.py, frame_extractor.py | Video validation and sampled frame extraction. |
| Cleaning | modules/frame_cleaner.py | Frame quality filtering and image enhancement. |
| Perception | modules/detector.py, tracker.py, pose_estimator.py | Detector and tracker errors affect downstream intent. Annotated benchmark boxes bypass detection. |
| Behavior | modules/behavior_analyzer.py, tagger.py | Heuristic behavior and safety tagging are separate from learned crossing scores. |
| Features | modules/body_language.py, intent_features.py | Pose masking, backward differences and window construction. |
| Inference | modules/intent_predictor.py | NumPy LSTM and stored feature normalization. |
| Data | datasets/jaad_loader.py, pie_loader.py | Shared track records and dataset-specific label mapping. |
| Extraction | datasets/feature_builder.py, build_jaad_features.py, build_pie_features.py | Shared causal cache builder and dataset adapters. |
| Training | train_intent.py, run_validated.py | Legacy training and corrected grouped comparisons. |
| Evaluation | evaluate.py, compare_models.py | Historical workflows. Their outputs should not be mixed with corrected CV. |
| Export | exporter.py, app/xml_exporter.py | Structured pipeline output. |
| Interface | run_ui.py, app/server.py, app/stage_preview.py, preview.py, visualizer.py | Local UI and visualization helpers. |
| Research tools | run_extraction.py, scripts/ | Corrected extraction and saved-prediction analysis. |

## Issues and handling

- Whole-track direction mirroring could expose future information. Prior corrected changes disable it and use causal differences.
- Legacy auxiliary look/action labels can leak ground truth. Corrected configurations select only trajectory and pose channels.
- Cache keys include feature settings and annotation content but do not hash model weights or source image contents. Use fresh cache directories when changing either.
- Different revisions can leave multiple matching caches. The runner rejects duplicate tracks. Use a fresh output directory.
- Legacy checkpoint resume can reuse stale outputs. Check inputs and configuration before resuming.
- Original result directories contain superseded experiments. They remain unchanged for provenance.
- Historical scripts use local paths and may overwrite outputs. They are retained locally and excluded from ordinary staging.
- The package uses existing absolute-style imports and a local datasets package. CLI scripts add adas_pipeline to the import path. Renaming the package would require compatibility work.
- Full dependency locking, explicit split manifests and detector-to-intent evaluation remain future work.

No algorithm, training hyperparameter or dataset split was changed during this portfolio review. Earlier corrected changes remain in the working tree.
