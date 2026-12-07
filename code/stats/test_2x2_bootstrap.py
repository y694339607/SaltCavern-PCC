# -*- coding: utf-8 -*-
"""Final 2x2 dual-reference / support bootstrap (test split).

Reproduces ``results/test_2x2_summary_bootstrap.csv`` from the per-sample archive
``results/test_2x2_per_sample.csv``.

Protocol (the one used for the current manuscript's Table 4 / Table 5 default row):
  * unit: cavity (each cavity's three retention tiers are averaged first);
  * 50 cavities, 10 000 resamples, 95 % percentile interval;
  * one ``numpy.random.default_rng(20261114)`` stream, consumed in the order
    A -> B -> C -> D (this order matters and is part of the final implementation);
  * difference = masked configuration - ID-1024, in percentage points.

Cells
  A  V_field, full support
  B  complete-cloud reference (V_ref), full support
  C  V_field, common support
  D  complete-cloud reference (V_ref), common support   <- paper main endpoint

Outputs
  results/test_2x2_bootstrap_check.csv
  prints the paper-rounded values and exits non-zero if any rounded value differs
  from the current manuscript.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results" / "test_2x2_per_sample.csv"
OUTPUT = ROOT / "results" / "test_2x2_bootstrap_check.csv"

BOOT = 10_000
SEED = 20261114
N_CAV = 50

# cell, reference, support, masked column, ID-1024 column,
# expected rounded delta, CI low, CI high, expected positive/negative cavities
CELLS = [
    ("A_Vfield_full", "V_field", "full",
     "A_bm_Vfield_full", "A_id_Vfield_full",
     -0.170, -0.521, 0.189, 20, 30),
    ("B_ref_full", "V_ref", "full",
     "B_bm_ref_full", "B_id_ref_full",
     0.420, -0.019, 0.855, 27, 23),
    ("C_Vfield_common", "V_field", "common",
     "C_bm_Vfield_common", "C_id_Vfield_common",
     0.267, 0.063, 0.471, 30, 20),
    ("D_ref_common", "V_ref", "common",
     "D_bm_ref_common", "D_id_ref_common",
     1.115, 0.889, 1.366, 50, 0),
]


def sync_nine_config(d_row):
    """Align the two G1 rows of nine_config_summary.csv with the final 2x2 run.

    G2/G3 keep the nine-config bootstrap (seed 20261103); their rounded values are
    unchanged and still match the manuscript's Table 5. Only the default row
    (500x72/max and its p95 twin) uses the final 2x2 bootstrap (seed 20261114).
    """
    path = ROOT / "results" / "nine_config_summary.csv"
    df = pd.read_csv(path, encoding="utf-8-sig")
    for cfg in ("G1_500x72_max", "G1_500x72_p95"):
        m = df["cfg"] == cfg
        if not m.any():
            raise SystemExit("nine_config_summary.csv: missing row %s" % cfg)
        df.loc[m, "E_id_common"] = float(d_row["e_id_mean"])
        df.loc[m, "E_bm_common"] = float(d_row["e_bm_mean"])
        df.loc[m, "diff_common"] = float(d_row["delta_mean_pp"])
        df.loc[m, "ci_lo"] = float(d_row["ci_lo"])
        df.loc[m, "ci_hi"] = float(d_row["ci_hi"])
        df.loc[m, "diff_median"] = float(d_row["delta_median_pp"])
        df.loc[m, "cav_n"] = int(d_row["n_cavities"])
        df.loc[m, "cav_pos"] = int(d_row["n_pos"])
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print("updated nine_config_summary.csv: G1_500x72_max, G1_500x72_p95")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync-nine-config", action="store_true",
                    help="also align the two G1 rows of results/nine_config_summary.csv")
    args = ap.parse_args()
    if not INPUT.exists():
        raise SystemExit("missing input archive: %s" % INPUT)
    df = pd.read_csv(INPUT, encoding="utf-8-sig")
    required = {"cav", "level"} | {c for c in df.columns if c[:2] in {"A_", "B_", "C_", "D_"}}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit("input archive is missing columns: %s" % sorted(missing))
    if len(df) != 150 or df["cav"].nunique() != N_CAV:
        raise SystemExit("expected 150 rows and 50 cavities, got %d rows / %d cavities"
                         % (len(df), df["cav"].nunique()))

    rng = np.random.default_rng(SEED)  # one stream for all four cells
    rows = []
    for cell, reference, support, bm_col, id_col, e_delta, e_lo, e_hi, e_pos, e_neg in CELLS:
        df["_diff"] = df[bm_col].astype(float) - df[id_col].astype(float)
        cav = df.groupby("cav", sort=True)["_diff"].mean().to_numpy(dtype=float)
        n = len(cav)
        if n != N_CAV:
            raise SystemExit("%s: expected %d cavities, got %d" % (cell, N_CAV, n))
        idx = rng.integers(0, n, size=(BOOT, n))
        boots = cav[idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        n_pos = int((cav > 0).sum())
        n_neg = int((cav < 0).sum())
        rows.append(dict(
            cell=cell,
            reference=reference,
            support=support,
            e_id_mean=float(df[id_col].astype(float).mean()),
            e_bm_mean=float(df[bm_col].astype(float).mean()),
            delta_mean_pp=float(cav.mean()),
            delta_median_pp=float(np.median(cav)),
            ci_lo=float(lo),
            ci_hi=float(hi),
            n_pos=n_pos,
            n_neg=n_neg,
            n_zero=n - n_pos - n_neg,
            n_cavities=n,
            bootstrap_n=BOOT,
            seed=SEED,
            rounded_delta="%+.3f" % cav.mean(),
            rounded_ci_lo="%+.3f" % lo,
            rounded_ci_hi="%+.3f" % hi,
        ))
        if abs(round(float(cav.mean()), 3) - e_delta) > 1e-9:
            raise SystemExit("%s: rounded delta %s != manuscript %+.3f"
                             % (cell, "%+.3f" % cav.mean(), e_delta))
        if abs(round(float(lo), 3) - e_lo) > 1e-9 or abs(round(float(hi), 3) - e_hi) > 1e-9:
            raise SystemExit("%s: rounded CI [%+.3f, %+.3f] != manuscript [%+.3f, %+.3f]"
                             % (cell, lo, hi, e_lo, e_hi))
        if (n_pos, n_neg) != (e_pos, e_neg):
            raise SystemExit("%s: cavity signs %d/%d != manuscript %d/%d"
                             % (cell, n_pos, n_neg, e_pos, e_neg))

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print(out[["cell", "delta_mean_pp", "ci_lo", "ci_hi", "n_pos", "n_neg",
               "rounded_delta", "rounded_ci_lo", "rounded_ci_hi"]].to_string(index=False))
    if args.sync_nine_config:
        sync_nine_config(out[out["cell"] == "D_ref_common"].iloc[0])
    print("2x2 BOOTSTRAP PASS (seed=%d, resamples=%d, cavities=%d)" % (SEED, BOOT, N_CAV))


if __name__ == "__main__":
    main()
