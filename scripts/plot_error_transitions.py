"""Plot corrected versus introduced errors from aligned held-out windows."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generate_figures import FILES, read_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    for ax, (ds, names) in zip(axes, FILES.items()):
        trajectory = read_predictions(args.predictions / (names[0] + ".csv"))
        fusion = read_predictions(args.predictions / (names[2] + ".csv"))
        if set(trajectory) != set(fusion) or any(trajectory[k][:2] != fusion[k][:2] for k in trajectory):
            raise ValueError("Unaligned predictions")
        corrected = [0, 0]
        introduced = [0, 0]
        for key, (_, y, p, t) in trajectory.items():
            _, _, q, u = fusion[key]
            a, b = int(p >= t), int(q >= u)
            corrected[y] += int(a != y and b == y)
            introduced[y] += int(a == y and b != y)
        x = np.arange(2)
        for offset, values, color, label in [(-.18, corrected, "#237c66", "Corrected"),
                                             (.18, introduced, "#c17425", "Introduced")]:
            bars = ax.bar(x + offset, values, width=.36, color=color, label=label)
            ax.bar_label(bars, padding=2, fontsize=8)
        ax.set(title=ds.upper(), xticks=x, xticklabels=["Negative target", "Positive target"],
               ylabel="Overlapping windows")
        ax.margins(y=.18)
        ax.legend(fontsize=8)
    fig.suptitle("Fusion error changes relative to trajectory")
    fig.savefig(args.output / "paired_errors.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
