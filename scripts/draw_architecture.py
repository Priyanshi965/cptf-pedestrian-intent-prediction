"""Draw implementation diagrams. These schematics contain no experimental data."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def box(ax, x, y, w, h, text, color="#e7f0f7"):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015",
                           facecolor=color, edgecolor="#2864a0", linewidth=1.2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#44566b"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), constrained_layout=True)
    for ax in axes:
        ax.set(xlim=(0, 10), ylim=(0, 2.5))
        ax.axis("off")
    ax = axes[0]
    ax.set_title("Research feature pipeline", loc="left", color="#174b70")
    for x, text in [(0.2, "Annotations\nand frames"), (2.7, "Track and\nframe alignment"),
                    (5.2, "Motion and\npose features"), (7.7, "Windowed\nLSTM score")]:
        box(ax, x, .8, 2, .8, text)
    for x in (2.2, 4.7, 7.2):
        arrow(ax, x, 1.2, x + .5, 1.2)
    ax = axes[1]
    ax.set_title("Observation and target timing", loc="left", color="#174b70")
    box(ax, .3, .8, 4.6, .8, "16 observed timeline steps")
    box(ax, 5.1, .8, 4.6, .8, "15 future label steps", "#e5f3eb")
    ax.text(5, .35, "Prediction at boundary", ha="center", fontsize=9)
    ax = axes[2]
    ax.set_title("Feature fusion", loc="left", color="#174b70")
    box(ax, .2, 1.3, 2.3, .7, "8 motion features")
    box(ax, .2, .3, 2.3, .7, "10 pose features", "#e5f3eb")
    box(ax, 3.5, .8, 2.4, .8, "Concatenate and\nstandardize")
    box(ax, 7, .8, 2.7, .8, "Two-layer LSTM\n+ linear output")
    arrow(ax, 2.5, 1.65, 3.5, 1.35)
    arrow(ax, 2.5, .65, 3.5, 1.05)
    arrow(ax, 5.9, 1.2, 7, 1.2)
    fig.savefig(args.output / "architecture.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
