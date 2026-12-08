# -*- coding: utf-8 -*-
"""Check that the repository results match the manuscript's table numbers.

The checks use the following table numbering:
  Table 3  overall test results (8 rows: 7 methods + ID-1024)
  Table 4  dual reference x support 2x2
  Table 5  nine grid-operator combinations
  Table 6  three validation endpoints

Exit code 0 only when every check passes.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.manuscript_display import evaluate_display

GROUPS = {"dataset": [], "table 3": [], "table 4": [], "table 5": [],
          "table 6": [], "sampling": []}
FAILURES = []
TABLE5_ROW_RESULTS = []


def check(group, name, cond, detail=""):
    ok = bool(cond)
    GROUPS[group].append(ok)
    if not ok:
        FAILURES.append("%s: %s%s" % (group, name, (" — " + detail) if detail else ""))
    return ok


def r3(x):
    return "%+.3f" % float(x)


def check_display(group, name, value, paper, signed=False, check_id=None):
    """Check a value against its manuscript display string."""
    result = evaluate_display(check_id or name, value, paper, signed=signed)
    return check(group, name, result.ok, result.detail)


def main():
    # ---------------------------------------------------------------- dataset
    s = pd.read_csv(ROOT / "data" / "splits" / "samples.csv", encoding="utf-8-sig")
    check("dataset", "1500 samples", len(s) == 1500, "got %d" % len(s))
    check("dataset", "500 cavities", s["name"].nunique() == 500,
          "got %d" % s["name"].nunique())
    counts = s["split"].value_counts().to_dict()
    check("dataset", "split 1200/150/150",
          counts == {"train": 1200, "val": 150, "test": 150}, str(counts))
    levels = s.groupby("name")["level"].nunique()
    check("dataset", "three tiers per cavity", bool(levels.eq(3).all()),
          "min=%d max=%d" % (levels.min(), levels.max()))
    check("dataset", "one split per cavity",
          bool((s.groupby("name")["split"].nunique() == 1).all()))

    # ---------------------------------------------------------------- table 3
    t3 = pd.read_csv(RES / "table4_per_sample.csv", encoding="utf-8-sig")
    methods = sorted(t3["method"].unique())
    check("table 3", "seven method tags", len(methods) == 7, str(methods))
    per_method = t3.groupby("method").size()
    check("table 3", "150 test rows per method", bool(per_method.eq(150).all()),
          per_method.to_dict())
    paper_vfield = {"B1": 1.643, "BM": 1.587, "E2": 1.765, "PCN": 2.292,
                    "B3": 4.695, "PoinTr": 7.821, "B2": 8.668}
    vf = (t3.groupby("method")["err_field_abs"].mean() * 100)
    for m, expected in paper_vfield.items():
        check_display("table 3", "V_field %s" % m, vf[m], "%.3f" % expected)
    paper_vref = {"B1": 0.635, "BM": 1.889, "E2": 2.322, "PCN": 2.844,
                  "B3": 6.081, "PoinTr": 8.814, "B2": 9.836}
    vr = (t3.groupby("method")["err_ref_abs"].mean() * 100)
    for m, expected in paper_vref.items():
        check_display("table 3", "V_ref %s" % m, vr[m], "%.3f" % expected)
    check("table 3", "no missing volume errors",
          bool(t3[["err_field_abs", "err_ref_abs"]].notna().all().all()))

    boot = pd.read_csv(RES / "test_2x2_summary_bootstrap.csv", encoding="utf-8-sig")
    boot = boot.set_index("cell")
    id_vfield = float(boot.loc["A_Vfield_full", "e_id_mean"])
    id_vref = float(boot.loc["B_ref_full", "e_id_mean"])
    check_display("table 3", "ID-1024 V_field", id_vfield, "1.757",
                  check_id="table3_id1024_vfield")
    check_display("table 3", "ID-1024 V_ref", id_vref, "1.469")
    base = pd.read_csv(RES / "test_id1024_masked_common_per_sample.csv", encoding="utf-8-sig")
    check("table 3", "ID-1024 baseline 150 rows / 50 cavities",
          len(base) == 150 and base["cav"].nunique() == 50,
          "%d rows / %d cavities" % (len(base), base["cav"].nunique()))
    check("table 3", "eight method configurations (7 + ID-1024)",
          len(methods) == 7 and len(base) == 150)

    # ---------------------------------------------------------------- table 4
    expected_cells = {
        "A_Vfield_full": ("-0.170", "-0.521", "+0.189", 20, 30),
        "B_ref_full": ("+0.420", "-0.019", "+0.855", 27, 23),
        "C_Vfield_common": ("+0.267", "+0.063", "+0.471", 30, 20),
        "D_ref_common": ("+1.115", "+0.889", "+1.366", 50, 0),
    }
    check("table 4", "four 2x2 cells", len(boot) == 4, str(list(boot.index)))
    for cell, (d, lo, hi, pos, neg) in expected_cells.items():
        row = boot.loc[cell]
        check("table 4", "%s delta" % cell, r3(row["delta_mean_pp"]) == d,
              "%s vs %s" % (r3(row["delta_mean_pp"]), d))
        check("table 4", "%s CI low" % cell, r3(row["ci_lo"]) == lo,
              "%s vs %s" % (r3(row["ci_lo"]), lo))
        check("table 4", "%s CI high" % cell, r3(row["ci_hi"]) == hi,
              "%s vs %s" % (r3(row["ci_hi"]), hi))
        check("table 4", "%s signs" % cell,
              int(row["n_pos"]) == pos and int(row["n_neg"]) == neg,
              "%d/%d vs %d/%d" % (row["n_pos"], row["n_neg"], pos, neg))

    # ---------------------------------------------------------------- table 5
    nine = pd.read_csv(RES / "nine_config_summary.csv", encoding="utf-8-sig")
    check("table 5", "nine configurations", len(nine) == 9, "got %d" % len(nine))

    # Every row displayed in manuscript Table 5, in manuscript order. The p95
    # rows remain in the source CSV but are not additional displayed rows.
    displayed_rows = [
        ("G1_500x72_max", "155.6", "0.170", "1.285", "+1.115",
         "+0.889", "+1.366", 50, 50),
        ("G1_500x72_mean", "155.6", "0.158", "1.165", "+1.007",
         "+0.829", "+1.194", 50, 50),
        ("G2_250x36_max", "105.8", "0.453", "2.412", "+1.960",
         "+1.521", "+2.431", 48, 50),
        ("G2_250x36_mean", "105.8", "0.234", "1.132", "+0.899",
         "+0.723", "+1.082", 48, 50),
        ("G3_1000x144_max", "203.7", "0.192", "1.343", "+1.150",
         "+0.918", "+1.430", 50, 50),
        ("G3_1000x144_mean", "203.7", "0.191", "1.355", "+1.164",
         "+0.930", "+1.441", 50, 50),
    ]
    for (cfg, n_common, e_id, e_bm, diff, ci_lo, ci_hi,
         cav_pos, cav_n) in displayed_rows:
        rows = nine[nine["cfg"] == cfg]
        if len(rows) != 1:
            check("table 5", "%s displayed row" % cfg, False,
                  "matching rows=%d" % len(rows))
            TABLE5_ROW_RESULTS.append(False)
            continue
        row = rows.iloc[0]
        failures_before = len(FAILURES)
        check("table 5", "%s N_common" % cfg,
              ("%.1f" % float(row["N_common"])) == n_common,
              "got %.6f expected %s" % (row["N_common"], n_common))
        check_display("table 5", "%s E_id_common" % cfg,
                      row["E_id_common"], e_id)
        check_display("table 5", "%s E_bm_common" % cfg,
                      row["E_bm_common"], e_bm,
                      check_id=("table5_g3_1000x144_max_masked"
                                if cfg == "G3_1000x144_max" else None))
        check_display("table 5", "%s diff_common" % cfg,
                      row["diff_common"], diff, signed=True)
        check_display("table 5", "%s ci_lo" % cfg, row["ci_lo"], ci_lo, signed=True)
        check_display("table 5", "%s ci_hi" % cfg, row["ci_hi"], ci_hi, signed=True)
        check("table 5", "%s same-direction" % cfg,
              int(row["cav_pos"]) == cav_pos and int(row["cav_n"]) == cav_n,
              "got %d/%d expected %d/%d"
              % (row["cav_pos"], row["cav_n"], cav_pos, cav_n))
        TABLE5_ROW_RESULTS.append(len(FAILURES) == failures_before)

    for grid in ["500x72", "250x36", "1000x144"]:
        mx = nine[(nine["grid"] == grid) & (nine["op"] == "max")]
        p95 = nine[(nine["grid"] == grid) & (nine["op"] == "p95")]
        if len(mx) != 1 or len(p95) != 1:
            check("table 5", "p95/max rows %s" % grid, False,
                  "max=%d p95=%d" % (len(mx), len(p95)))
            continue
        gap = abs(float(mx["diff_common"].iloc[0]) - float(p95["diff_common"].iloc[0]))
        check("table 5", "p95 equals max %s" % grid, gap < 0.001, "gap=%.6f" % gap)

    # ---------------------------------------------------------------- table 6
    val = pd.read_csv(RES / "three_run_endpoint.csv", encoding="utf-8-sig")
    check("table 6", "three validation runs", len(val) == 3, "got %d" % len(val))
    expected_val = [("+0.952", "+0.738", "+1.193"),
                    ("+1.282", "+1.040", "+1.544"),
                    ("+1.345", "+1.010", "+1.727")]
    for i, (d, lo, hi) in enumerate(expected_val):
        row = val.iloc[i]
        check("table 6", "run %d endpoint" % (i + 1),
              r3(row["主终点差值(pp)"]) == d, r3(row["主终点差值(pp)"]))
        check("table 6", "run %d CI" % (i + 1),
              r3(row["腔级95%CI下"]) == lo and r3(row["腔级95%CI上"]) == hi,
              "[%s, %s]" % (r3(row["腔级95%CI下"]), r3(row["腔级95%CI上"])))
        check("table 6", "run %d signs" % (i + 1),
              int(row["同向腔数(+)"]) == 50, str(row["同向腔数(+)"]))

    # --------------------------------------------------- main endpoint integrity
    per = pd.read_csv(RES / "test_2x2_per_sample.csv", encoding="utf-8-sig")
    check("table 4", "D cell 150 rows / 50 cavities",
          len(per) == 150 and per["cav"].nunique() == 50,
          "%d rows / %d cavities" % (len(per), per["cav"].nunique()))
    d = per["D_bm_ref_common"].astype(float) - per["D_id_ref_common"].astype(float)
    check("table 4", "D cell no missing values", bool(np.isfinite(d).all()))
    cav = d.groupby(per["cav"]).mean()
    check("table 4", "50/50 cavity differences positive",
          int((cav > 0).sum()) == 50, "%d/50" % int((cav > 0).sum()))

    # ---------------------------------------------------------------- sampling
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_sampling_reproducibility.py")],
        cwd=str(ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace", env=env)
    check("sampling", "deterministic reconstruction", proc.returncode == 0,
          (proc.stdout or proc.stderr).strip().splitlines()[-1]
          if (proc.stdout or proc.stderr).strip() else "no output")

    # ---------------------------------------------------------------- report
    for group in ["dataset", "table 3", "table 4", "table 5", "table 6", "sampling"]:
        ok = all(GROUPS[group]) and bool(GROUPS[group])
        label = "sampling reproducibility" if group == "sampling" else group + " checks"
        print("%s: %s" % (label, "passed" if ok else "FAILED"))
    print("table 5 displayed rows: %d/%d"
          % (sum(TABLE5_ROW_RESULTS), len(displayed_rows)))
    if FAILURES:
        print("\nfailures:")
        for f in FAILURES:
            print("  - " + f)
    print("sync checks failed: %d" % len(FAILURES))
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
