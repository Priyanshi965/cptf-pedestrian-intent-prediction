# Architecture

## Research path

`datasets/jaad_loader.py` and `datasets/pie_loader.py` convert annotations to shared track records. The dataset builders and `feature_builder.py` align sampled frame IDs, bounding boxes, pose outputs and labels. Pose estimation uses YOLO-pose or RTMPose. No pose is needed for the trajectory baseline.

`modules/intent_features.py` computes causal box differences and constructs observation and future-label windows. `modules/body_language.py` converts COCO keypoints into ten features. `run_validated.py` groups windows by track, fits a two-layer LSTM and exports NumPy weights. `modules/intent_predictor.py` loads the exported weights and normalization statistics.

## Video path

```mermaid
flowchart TD
  V[Input video] --> E[Frame extraction]
  E --> C[Cleaning]
  C --> D[Detection]
  D --> T[Tracking]
  T --> P[Pose estimation]
  P --> B[Behavior analysis]
  B --> I[Intent prediction]
  I --> G[Tagging and export]
```

The runner persists intermediate stage checkpoints. Checkpoint reuse does not independently verify input or configuration provenance. Start a separate run when changing inputs. The legacy `--fresh` option clears checkpoints.

## Fusion

```mermaid
flowchart LR
  K[16 × 8 kinematics] --> F[Select and concatenate]
  P[16 × 10 pose features] --> F
  F --> N[Training-set standardisation]
  N --> L[Two-layer LSTM]
  L --> H[Linear output]
  H --> S[Sigmoid score]
```

The fusion input has 18 channels. Ablations select 8 or 10. These are feature ablations with separately trained models, not a shared-weight masking experiment. The exported predictor uses the stored feature columns, mean, standard deviation and threshold.


![Pipeline, timing and fusion schematic](../assets/figures/architecture.png)

Regenerate the schematic with `python scripts/draw_architecture.py --output NEW_DIRECTORY`.
