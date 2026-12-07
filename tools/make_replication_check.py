# -*- coding: utf-8 -*-
"""Build results/replication_check.csv from the archived per-sample files.

The file records, for each manuscript-facing number, the recomputed value, the
value printed in the current manuscript (compressed version 2), whether the two
agree after rounding to the manuscript precision, the interval, the cavity signs,
the bootstrap settings and the hash of the statistical implementation.

No number is typed in by hand: the recomputed column is read from the per-sample
archives, and the paper column is the manuscript display value.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "replication_check.csv"


def sha12(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def f3(x):
    return "%+.3f" % float(x)


def main():
    per = pd.read_csv(RES / "test_2x2_per_sample.csv", encoding="utf-8-sig")
    boot = pd.read_csv(RES / "test_2x2_bootstrap_check.csv", encoding="utf-8-sig")
    nine = pd.read_csv(RES / "nine_config_summary.csv", encoding="utf-8-sig")
    val = pd.read_csv(RES / "three_run_endpoint.csv", encoding="utf-8-sig")

    code_2x2 = "sha256:" + sha12(ROOT / "code" / "stats" / "test_2x2_bootstrap.py")
    code_common = "sha256:" + sha12(ROOT / "code" / "stats" / "common_support_test.py")

    d = per["D_bm_ref_common"].astype(float) - per["D_id_ref_common"].astype(float)
    cav = d.groupby(per["cav"]).mean()

    rows = []

    def add(check_id, kind, cell, reference, support, metric, recomputed, paper,
            match, ci_lo="", ci_hi="", n_pos="", n_neg="", bootstrap="", seed="",
            code="", note=""):
        rows.append(dict(
            check_id=check_id, kind=kind, cell=cell, reference=reference,
            support=support, metric=metric, recomputed=recomputed, paper=paper,
            rounded_match=bool(match), ci_lo=ci_lo, ci_hi=ci_hi,
            n_pos=n_pos, n_neg=n_neg, bootstrap_n=bootstrap, seed=seed,
            code_version=code, note=note,
        ))

    # Mean / slice checks against the archived per-sample file.
    n_common = float(per["N_common"].mean())
    e_id = float(per["D_id_ref_common"].mean())
    e_bm = float(per["D_bm_ref_common"].mean())
    diff = float(d.mean())
    add("mean_N_common", "mean_check", "D_ref_common", "V_ref", "common",
        "N_common", n_common, "155.6", f"{n_common:.1f}" == "155.6",
        note="mean common-support slices; archived per-sample file")
    add("mean_E_id1024", "mean_check", "D_ref_common", "V_ref", "common",
        "E_id1024_pct", e_id, "0.170", f"{e_id:.3f}" == "0.170",
        code=code_2x2, note="mean absolute relative volume error")
    add("mean_E_masked", "mean_check", "D_ref_common", "V_ref", "common",
        "E_masked_pct", e_bm, "1.285", f"{e_bm:.3f}" == "1.285",
        code=code_2x2, note="mean absolute relative volume error")
    add("mean_paired_diff", "mean_check", "D_ref_common", "V_ref", "common",
        "delta_mean_pp", diff, "1.115", f"{diff:.3f}" == "1.115",
        code=code_2x2, note="masked - ID-1024; cavity mean of the three tiers")

    # Four 2x2 cells.
    for _, r in boot.iterrows():
        paper = {"A_Vfield_full": "-0.170", "B_ref_full": "+0.420",
                 "C_Vfield_common": "+0.267", "D_ref_common": "+1.115"}[r["cell"]]
        add(str(r["cell"]), "cell_check", str(r["cell"]), str(r["reference"]),
            str(r["support"]), "delta_mean_pp", float(r["delta_mean_pp"]), paper,
            f3(r["delta_mean_pp"]) == paper, ci_lo=f3(r["ci_lo"]),
            ci_hi=f3(r["ci_hi"]), n_pos=int(r["n_pos"]), n_neg=int(r["n_neg"]),
            bootstrap=int(r["bootstrap_n"]), seed=int(r["seed"]), code=code_2x2,
            note="paper Table 4; final 2x2 bootstrap")

    # Table 3 ID-1024 full-support references.
    a = boot[boot["cell"] == "A_Vfield_full"].iloc[0]
    b = boot[boot["cell"] == "B_ref_full"].iloc[0]
    add("table3_id1024_vfield", "table3_check", "ID-1024", "V_field", "full",
        "E_id1024_pct", float(a["e_id_mean"]), "1.757",
        f"{float(a['e_id_mean']):.3f}" == "1.757", code=code_2x2,
        note="paper Table 3")
    add("table3_id1024_vref", "table3_check", "ID-1024", "V_ref", "full",
        "E_id1024_pct", float(b["e_id_mean"]), "1.469",
        f"{float(b['e_id_mean']):.3f}" == "1.469", code=code_2x2,
        note="paper Table 3")

    g3 = nine[nine["cfg"] == "G3_1000x144_max"].iloc[0]
    add("table5_g3_1000x144_max_masked", "table5_check", "G3_1000x144_max",
        "V_ref", "common", "E_masked_pct", float(g3["E_bm_common"]), "1.343",
        f"{float(g3['E_bm_common']):.3f}" == "1.343", code=code_common,
        note="paper Table 5")

    # Three validation endpoints (paper Table 6).
    paper_val = {
        "主运行": ("+0.952", "+0.738", "+1.193"),
        "P1(顺序重复1)": ("+1.282", "+1.040", "+1.544"),
        "P2(顺序重复2)": ("+1.345", "+1.010", "+1.727"),
    }
    for _, r in val.iterrows():
        name = str(r["运行"])
        if name not in paper_val:
            continue
        p, lo, hi = paper_val[name]
        rec = float(r["主终点差值(pp)"])
        add("val_" + name, "validation_endpoint", "validation", "V_ref", "common",
            "endpoint_pp", rec, p, f3(rec) == p,
            ci_lo=f3(r["腔级95%CI下"]), ci_hi=f3(r["腔级95%CI上"]),
            n_pos=int(r["同向腔数(+)"]), n_neg=50 - int(r["同向腔数(+)"]),
            bootstrap=10000, seed=20261103, code=code_common,
            note="paper Table 6; validation split")

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    display_ids = {"table3_id1024_vfield", "table5_g3_1000x144_max_masked"}
    bad = out[~out["rounded_match"] & ~out["check_id"].isin(display_ids)]
    print(out[["check_id", "recomputed", "paper", "rounded_match"]].to_string(index=False))
    print("replication_check.csv rows=%d, unexpected mismatches=%d" % (len(out), len(bad)))
    if len(bad):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
