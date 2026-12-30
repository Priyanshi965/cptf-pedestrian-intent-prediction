# CPTF — Cleaning-First Pose–Trajectory Fusion

A research framework for pedestrian crossing intention prediction in ADAS. CPTF tests whether estimated body posture adds predictive information beyond bounding-box motion before a pedestrian starts crossing.

## Findings

Pooled out-of-fold ROC-AUC from saved corrected track-grouped experiments

| Dataset | Trajectory | Pose | Fusion |
|---|---:|---:|---:|
| JAAD | 0.7248 | 0.6934 | 0.7044 |
| PIE | 0.7202 | 0.7288 | 0.7335 |

Fusion improved pooled ROC-AUC on PIE and reduced it on JAAD. Paired track-bootstrap intervals for the fusion-minus-trajectory difference include zero on both datasets. Tracks can share videos across folds, so these results do not establish generalisation to unseen videos.

![JAAD ROC and precision–recall curves](assets/figures/jaad_curves.png)
![PIE ROC and precision–recall curves](assets/figures/pie_curves.png)

## Architecture

```mermaid
flowchart LR
  A[Video and annotations] --> B[Frame cleaning and track alignment]
  B --> C[Bounding-box kinematics]
  B --> D[Pose estimation and posture features]
  C --> E[Feature selection and normalisation]
  D --> E
  E --> F[Two-layer LSTM]
  F --> G[Crossing probability]
```

The research evaluation uses annotated pedestrian boxes. The separate video pipeline includes detection and tracking, which introduce additional failure modes. See [architecture](docs/architecture.md) and [methodology](docs/methodology.md).

## Getting started

Use Python 3.13.5 for the environment tested in this audit. Dependency availability can vary by platform. Install in a virtual environment.

```bash
python -m venv .venv
# Activate .venv for your shell
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

JAAD and PIE are obtained separately under their respective terms. See [dataset preparation](docs/datasets.md) and [reproducibility](docs/reproducibility.md) for paths and commands. The validated runner requires newly extracted causal caches. The live video entry point is separate.

```bash
python adas_pipeline/main.py --help
python adas_pipeline/main.py --mode video --input path/to/video.mp4
```

The video command may download pretrained detector or pose weights and writes local pipeline output. See configuration before running it.

## Explore

- [Experimental methodology and results](docs/experiments.md)
- [Research consistency audit](docs/experiment_audit.md)
- [Confusion matrices and failure analysis](docs/experiments.md#errors-and-limitations)
- [Limitations and practical implications](docs/limitations.md)
- [Repository audit and review](docs/final_report.md)

## Repository

| Location | Purpose |
|---|---|
| `adas_pipeline/` | Data processing, perception, feature extraction and inference |
| `run_extraction.py`, `run_validated.py` | Corrected research workflow |
| `scripts/` | Recalculation and figure generation |
| `tests/`, `validation_tests/` | Lightweight software checks |
| `results/jaad/`, `results/pie/` | Recalculated aggregate metrics |
| `assets/figures/` | Figures from saved out-of-fold predictions |
| `docs/` | Methods, evidence and limitations |

Historical `results/` and `results_pie/` outputs remain for provenance. Use the dataset-specific aggregate files above for the corrected comparison.

## Next steps

Evaluate on held-out videos, quantify detector-to-intent error propagation and measure end-to-end latency under documented conditions. The video demonstration does not establish deployment readiness.

## Acknowledgements and references

This work builds on JAAD, PIE, PyTorch, Ultralytics and RTMPose. Dataset and model licences apply independently. See [references and dataset notes](docs/datasets.md). Contributors retain their existing Git attribution.

## Licence

See [LICENSE](LICENSE).

