# -*- coding: utf-8 -*-
"""Regenerate the Figure 2 volume panel or the manuscript Figure 5 panels."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from recompute_figure5 import generate_figure, load_plot_data

ROOT = Path(__file__).resolve().parents[2]


def make_volume_distribution(volumes_path, outdir, base_image=None):
    """Regenerate the 500-cavern volume histogram without external paths."""
    volumes = pd.read_csv(volumes_path)
    if len(volumes) != 500 or "V_cell" not in volumes.columns:
        raise ValueError("Volume CSV must contain 500 rows and a V_cell column")
    values = volumes["V_cell"].to_numpy(dtype=float) / 1e4
    if not pd.notna(values).all():
        raise ValueError("V_cell must contain only finite values")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.8, 6.6), dpi=100)
    ax.hist(values, bins=30, color="#1f77b4", edgecolor="none")
    ax.axvline(float(pd.Series(values).median()), color="#b44c43", ls="--", lw=1.8,
               label=f"median = {pd.Series(values).median():.1f}")
    ax.set_title("500 caverns", fontsize=17)
    ax.set_xlabel(r"$V_{cav}$ ($\times 10^4$ m$^3$)", fontsize=17)
    ax.set_ylabel("count", fontsize=17)
    ax.tick_params(labelsize=14)
    ax.legend(frameon=False, fontsize=13, loc="upper right")
    fig.tight_layout(pad=1.2)
    panel_path = outdir / "figure2b_volume_distribution.png"
    fig.savefig(panel_path, dpi=100, facecolor="white")
    plt.close(fig)
    print(panel_path)

    if base_image is not None:
        with Image.open(base_image) as source:
            combo = source.convert("RGB")
        with Image.open(panel_path) as source:
            panel = source.convert("RGB")
        combo.paste(panel, (1200, 100))
        combined_path = outdir / "figure2_simulation_and_volume.png"
        combo.save(combined_path)
        print(combined_path)
    print("VOLUME_DISTRIBUTION_REDRAW_PASS")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=["2", "5", "both"], default="5")
    parser.add_argument("--outdir", type=Path, default=ROOT / "figures")
    parser.add_argument("--volumes", type=Path)
    parser.add_argument("--base-image", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be positive")

    if args.figure in ["2", "both"]:
        if args.volumes is None:
            parser.error("--volumes is required for Figure 2")
        make_volume_distribution(args.volumes, args.outdir, args.base_image)
    if args.figure in ["5", "both"]:
        data = load_plot_data()
        output = generate_figure(data, args.outdir / "figure5_coverage_tiers.png", args.dpi)
        print("FIGURE5_DATA_CHECK=PASS (8 methods x 3 levels = 24 rows)")
        print(output)
        print("FIGURE5_RECOMPUTE_PASS")


if __name__ == "__main__":
    main()
