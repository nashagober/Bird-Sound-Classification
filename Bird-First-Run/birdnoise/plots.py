"""Draw the three study graphs from the CSV files in a revised run."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np

from .constants import NAMES, SNRS
from .datasets import read_csv
from .models import MODEL_LABELS, MODEL_NAMES

ABBR = ("WT", "NC", "TT", "RW", "AC", "CS")

COLOR = {"layered": "#075D69", "ovr": "#AF5724", "ovo": "#674B9A", "cnn": "#1C65A3"}
MARKER = {"layered": "o", "ovr": "s", "ovo": "^", "cnn": "D"}
INK, SUBTLE, GRID = "#172A34", "#3E525D", "#D8E2E5"

STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": SUBTLE,
    "ytick.color": SUBTLE, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.65, "savefig.facecolor": "white",
}


def save(fig, path):
    fig.savefig(path, dpi=260, pad_inches=0.06, bbox_inches="tight")
    plt.close(fig)


def confusion_plot(path, models):
    clean = {
        (row["model"], row["truth"], row["prediction"]): int(row["clips"])
        for row in read_csv(path / "confusion_matrices.csv")
        if row["experiment"] == "clean" and row["level"] == "species"
    }
    columns = min(len(models), 2)
    rows = (len(models) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(3.325 * columns, 2.05 * rows),
                             layout="constrained")
    palette = LinearSegmentedColormap.from_list("clean_matrix", ("#F5FAFA", "#91C1BC", "#075665"))
    for axis, model in zip(axes.flat, models):
        counts = np.array([[clean[model, true, guess] for guess in NAMES] for true in NAMES])
        ratio = counts / counts.sum(axis=1, keepdims=True)
        axis.imshow(ratio, cmap=palette, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        for i, row in enumerate(ratio):
            for j, value in enumerate(row):
                axis.text(j, i, str(round(value * 100)), va="center", ha="center",
                          color="white" if value >= .57 else INK, fontsize=7.8)
        axis.set_xticks(range(6), ABBR, fontsize=7.8)
        axis.set_yticks(range(6), ABBR, fontsize=7.8)
        axis.tick_params(length=0, pad=2)
        axis.set_title(MODEL_LABELS[model], fontsize=9.3, fontweight="bold", pad=5)
        axis.spines[:].set_visible(False)
    for axis in axes.flat[len(models):]:
        axis.set_visible(False)
    fig.supxlabel("Predicted species", fontsize=8.6)
    fig.supylabel("Recording label", fontsize=8.6)
    save(fig, path / "clean_confusions.png")


def curve(axis, x, values, model):
    f1 = [float(row["macro_f1"]) for row in values]
    low = [float(row["macro_f1_low"]) for row in values]
    high = [float(row["macro_f1_high"]) for row in values]
    axis.fill_between(x, low, high, color=COLOR[model], alpha=0.105, linewidth=0)
    axis.plot(x, f1, label=MODEL_LABELS[model], color=COLOR[model], marker=MARKER[model],
              linewidth=1.5, markersize=4.0, zorder=3)


def style_axis(axis, limits, ticks, values):
    # Expand the paper's scales when a run has a wider range of scores.
    low = min(float(row["macro_f1_low"]) for row in values)
    high = max(float(row["macro_f1_high"]) for row in values)
    if low < limits[0] or high > limits[1]:
        limits = max(0, np.floor(low * 10) / 10 - .01), min(1, np.ceil(high * 10) / 10 + .01)
        ticks = np.linspace(0, 1, 11)
        ticks = ticks[(ticks >= limits[0]) & (ticks <= limits[1])]
    axis.set_ylim(*limits)
    axis.set_yticks(ticks)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.grid(axis="y")
    axis.tick_params(length=0)
    axis.spines[["bottom", "left"]].set_visible(False)


def figure_legend(fig, axis):
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(handles), loc="outside upper center",
               columnspacing=1.85, frameon=False, fontsize=8)


def noise_plot(path, metrics, clean):
    noise = {(row["training"], row["model"], row["test_snr"]): row
             for row in metrics if row["experiment"] == "noise"}
    if not noise:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.62), layout="constrained", sharey=True)
    conditions = [str(level) for level in SNRS]
    values = [*clean.values(), *noise.values()]
    for axis, train, title in zip(axes, ("clean", "mixed"), ("Clean-only training", "Mixed-SNR training"), strict=True):
        for model in clean:
            start = clean[model] if train == "clean" else noise[train, model, "clean"]
            rows = [start, *(noise[train, model, level] for level in conditions)]
            curve(axis, range(len(rows)), rows, model)
        style_axis(axis, (.48, .91), np.arange(.5, .91, .1), values)
        axis.set_title(title, fontsize=9.5, fontweight="bold", loc="left")
        axis.set_xticks(range(len(conditions) + 1), ["Clean", *conditions])
        axis.set_xlabel("Test SNR (dB)")
    axes[0].set_ylabel("Macro F1")
    figure_legend(fig, axes[0])
    save(fig, path / "noise_robustness.png")


def learning_plot(path, metrics, models):
    results = {(row["model"], int(row["recordings_per_species"])): row
               for row in metrics if row["experiment"] == "learning"}
    if not results:
        return
    sizes = sorted({size for _, size in results})
    fig, axis = plt.subplots(figsize=(6.7, 2.53), layout="constrained")
    for model in models:
        curve(axis, sizes, [results[model, size] for size in sizes], model)
    style_axis(axis, (.64, .901), np.arange(.65, .91, .05), results.values())
    axis.set_xticks(sizes)
    axis.set_xlabel("Training recordings per species")
    axis.set_ylabel("Macro F1")
    figure_legend(fig, axis)
    save(fig, path / "learning_curves.png")


def plot_results(path):
    metrics = read_csv(path / "metrics.csv")
    clean = {model: row for model in MODEL_NAMES for row in metrics
             if row["experiment"] == "clean" and row["model"] == model}
    if not clean:
        raise ValueError("No clean model scores in metrics.csv")
    with plt.rc_context(STYLE):
        confusion_plot(path, clean)
        noise_plot(path, metrics, clean)
        learning_plot(path, metrics, clean)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Folder containing the completed experiment")
    plot_results(parser.parse_args().run)
