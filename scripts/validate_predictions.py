"""Validate corrected prediction files against saved fold summaries and model thresholds."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from generate_figures import FILES, calculate, read_predictions


def validate(root):
    report = []
    expected = {"jaad": [.7248, .6934, .7044], "pie": [.7202, .7288, .7335]}
    for dataset, names in FILES.items():
        baseline = None
        for name, target in zip(names, expected[dataset]):
            records = read_predictions(root / "raw_predictions" / (name + ".csv"))
            identity = {k: v[:2] for k, v in records.items()}
            if baseline is not None and identity != baseline:
                raise ValueError(f"Unaligned model: {name}")
            baseline = identity
            summary = json.loads((root / "summaries" / (name + ".json")).read_text(encoding="utf8"))
            track_labels = {}
            for (video, track, _), (fold, label, _, _) in records.items():
                key = (video, track)
                if key not in track_labels:
                    track_labels[key] = [fold, label]
                else:
                    if track_labels[key][0] != fold:
                        raise ValueError(f"Track crosses test folds: {key}")
                    track_labels[key][1] = max(track_labels[key][1], label)
            # The runner orders tracks by video and pedestrian ID before splitting.
            keys = sorted(track_labels)
            strata = [track_labels[k][1] for k in keys]
            expected_fold = {}
            for fold, (_, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(keys, strata), 1):
                for i in test:
                    expected_fold[keys[i]] = fold
            if any(track_labels[k][0] != expected_fold[k] for k in keys):
                raise ValueError(f"Reconstructed test fold mismatch: {name}")
            for fold_info in summary["folds"]:
                fold = fold_info["fold"]
                part = {k: v for k, v in records.items() if v[0] == fold}
                if not part:
                    raise ValueError(f"Empty fold: {name} {fold}")
                if any(abs(v[3] - fold_info["threshold"]) > 1e-7 for v in part.values()):
                    raise ValueError(f"Threshold mismatch: {name} {fold}")
                with np.load(root / "models" / f"{name}_fold{fold}.npz", allow_pickle=False) as model:
                    if abs(float(model["threshold"]) - fold_info["threshold"]) > 1e-7:
                        raise ValueError(f"Model threshold mismatch: {name} {fold}")
                metrics = calculate(part)
                for metric in ("TP", "TN", "FP", "FN", "roc_auc", "average_precision", "f1",
                               "precision", "recall", "balanced_accuracy"):
                    if abs(metrics[metric] - fold_info[metric]) > 1e-9:
                        raise ValueError(f"Metric mismatch: {name} {fold} {metric}")
            auc = calculate(records)["roc_auc"]
            report.append(dict(experiment=name, windows=len(records), tracks=len(keys),
                               pooled_auc=auc, reference_auc=target, difference=auc - target))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(validate(args.results), indent=2))


if __name__ == "__main__":
    main()
