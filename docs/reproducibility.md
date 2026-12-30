# Reproducibility

## Environment

The audit ran on Python 3.13.5. Install with `python -m pip install -r requirements-dev.txt`. The requirements specify minimum versions and are not a locked environment. Record `python -m pip freeze` for exact replication. Torch, OpenCV, Ultralytics, RTMLib and ONNX Runtime availability depends on platform.

## Software checks

```bash
python -m pytest -v
python -m compileall -q adas_pipeline run_extraction.py run_validated.py scripts
```

Synthetic fixtures test software behavior only. Full training requires separately obtained datasets and pretrained weights.

## Corrected experiment

Use a fresh results directory. Example PowerShell environment variables follow.

```powershell
$env:CPTF_DATA_ROOT = "D:/datasets"
$env:CPTF_RTMPOSE_ONNX = "D:/models/rtmpose.onnx"
$env:CPTF_RESULTS_DIR = "runs/reproduction_01"
python run_extraction.py --dataset jaad --backend none
python run_extraction.py --dataset jaad --backend yolo
python run_extraction.py --dataset pie --backend none
python run_extraction.py --dataset pie --backend rtmpose
python run_validated.py --dataset jaad --backend none --mode cv
python run_validated.py --dataset jaad --backend yolo --mode cv
python run_validated.py --dataset pie --backend none --mode cv
python run_validated.py --dataset pie --backend rtmpose --mode cv
```

The runner refuses to replace completed summaries in the selected directory. An interrupted run can still leave partial model or log files. Inspect those files before resuming or select another directory. Extraction caches may be reused in the same directory. Do not mix caches from different weights or source data. The base layout is described in [datasets](datasets.md).

## Recalculate from saved predictions

```bash
python scripts/generate_figures.py --predictions runs/reproduction_01/raw_predictions --output runs/reproduction_01/figures
```

This recalculates pooled metrics and writes figures. It does not fit models. Output files in the selected figure directory can be replaced by rerunning the command. Use a new directory to preserve prior outputs.

## Legacy commands

The original `adas_pipeline/train_intent.py`, `compare_models.py` and `main.py` remain available. They are separate workflows and should not be used to reproduce the corrected cross-validation table. The video CLI may download weights and writes checkpoints and output under the package directory.


## Uncertainty and error plots

```bash
python scripts/bootstrap_metrics.py --predictions runs/reproduction_01/raw_predictions --output runs/reproduction_01/bootstrap.csv
python scripts/plot_error_transitions.py --predictions runs/reproduction_01/raw_predictions --output runs/reproduction_01/figures
```

The bootstrap uses paired track clusters, 2,000 draws and seed 42. It holds fitted models and thresholds fixed. The saved stratified error tables additionally require feature caches and original annotations for occlusion.

## Validate saved evidence

```bash
python scripts/validate_predictions.py --results runs/reproduction_01
```

This checks window uniqueness, cross-model alignment, reconstructed test folds, saved fold metrics and model threshold metadata. It reports differences from the quoted reference AUC values. Validation probabilities were not saved, so this cannot independently reselect the thresholds.
