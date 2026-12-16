# -*- coding: utf-8 -*-
"""Recompute manuscript Figure 5 from the archived per-level test results."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CD_PATH = ROOT / "results" / "figure5_cd1_per_level.csv"
DEFAULT_VOLUME_PATH = ROOT / "results" / "figure5_vfield_per_level.csv"
DEFAULT_OUTPUT_PATH = ROOT / "figures" / "figure5_coverage_tiers.png"
METHODS = [
    "Cyl-NN",
    "IDW",
    "Periodic spline",
    "PCN",
    "PoinTr",
    "AdaPoinTr (full-region)",
    "AdaPoinTr (masked)",
    "ID-1024",
]
LEVELS = [0, 1, 2]
RETENTION = {0: 70, 1: 50, 2: 30}
COLORS = ["#1f4e6e", "#2a9d8f", "#e9c46a"]


def load_plot_data(cd_path=DEFAULT_CD_PATH, volume_path=DEFAULT_VOLUME_PATH):
    """Load and validate the eight-method, three-level Figure 5 data."""
    cd = pd.read_csv(cd_path)
    volume = pd.read_csv(volume_path)
    if list(cd.columns) != ["method", "level", "cd1_m"]:
        raise ValueError("CD CSV must contain: method, level, cd1_m")
    if list(volume.columns) != ["method", "level", "vfield_mae_pct"]:
        raise ValueError("Volume CSV must contain: method, level, vfield_mae_pct")
    data = cd.merge(volume, on=["method", "level"], how="outer", validate="one_to_one", indicator=True)
    if not (data["_merge"] == "both").all():
        raise ValueError("CD and volume CSV keys do not match")
    data = data.drop(columns="_merge")
    expected = {(method, level) for method in METHODS for level in LEVELS}
    actual = set(data[["method", "level"]].itertuples(index=False, name=None))
    if len(data) != 24 or actual != expected or data.duplicated(["method", "level"]).any():
        raise ValueError("Figure 5 data must contain each of eight methods at levels 0, 1, 2")
    if not np.isfinite(data[["cd1_m", "vfield_mae_pct"]].to_numpy(dtype=float)).all():
        raise ValueError("Figure 5 values must be finite")
    if (data[["cd1_m", "vfield_mae_pct"]] <= 0).any().any():
        raise ValueError("Figure 5 values must be positive")
    data["method"] = pd.Categorical(data["method"], METHODS, ordered=True)
    data = data.sort_values(["method", "level"]).reset_index(drop=True)
    data["method"] = data["method"].astype(str)
    return data


def generate_figure(data, output_path=DEFAULT_OUTPUT_PATH, dpi=600):
    """Render the two Figure 5 panels without changing the supplied values."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(METHODS), dtype=float)
    width = 0.23
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.72), dpi=dpi)
    for j, level in enumerate(LEVELS):
        rows = data[data["level"] == level].set_index("method").loc[METHODS]
        offset = (j - 1) * width
        axes[0].bar(
            x + offset, rows["cd1_m"], width=width, color=COLORS[j],
            label=f"L{level}: {RETENTION[level]}% retention",
        )
        axes[1].bar(x + offset, rows["vfield_mae_pct"], width=width, color=COLORS[j])

    axes[0].set_title("(a) Geometric error by retention level", fontsize=11, fontweight="bold")
    axes[1].set_title("(b) Volume error by retention level", fontsize=11, fontweight="bold")
    axes[0].set_ylabel(r"CD$_1$ (m)", fontsize=10)
    axes[1].set_ylabel(r"Mean absolute $V_{field}$ error (%)", fontsize=10)
    axes[0].set_ylim(0, 2.2)
    axes[0].set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.8, 22)
    axes[1].set_yticks([1, 10])
    axes[1].set_yticklabels([r"$10^0$", r"$10^1$"])
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(METHODS, rotation=35, ha="right", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", color="#dddddd", alpha=0.55, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.28, top=0.77, wspace=0.20)
    fig.savefig(output_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cd-data", type=Path, default=DEFAULT_CD_PATH)
    parser.add_argument("--volume-data", type=Path, default=DEFAULT_VOLUME_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    data = load_plot_data(args.cd_data, args.volume_data)
    output = generate_figure(data, args.output, args.dpi)
    print("FIGURE5_DATA_CHECK=PASS (8 methods x 3 levels = 24 rows)")
    print("IDW_SOURCE=B3; PERIODIC_SPLINE_SOURCE=B2; ID8192_INCLUDED=False")
    print(output)
    print("FIGURE5_RECOMPUTE_PASS")


if __name__ == "__main__":
    main()
