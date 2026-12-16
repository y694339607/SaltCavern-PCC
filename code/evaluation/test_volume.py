# Recompute test volume after vertical coordinate rescaling.
# Never regenerate wellbore closure points after rescaling.
# Use 1e-3 relative tolerance for max-grid binning sensitivity.
# Archive every per-sample scale deviation.
import numpy as np
import pandas as pd
from pathlib import Path

import os
_ROOT = os.environ.get("SCC_ROOT", "/data")
_ARCHIVE = os.environ.get("SCC_ARCHIVE", _ROOT)

ROOT = Path(_ROOT)
WORK = ROOT / "validate/test_predictions"
REC = WORK / "recovered"
MET = WORK / "metrics"
ALIAS = {"BM": "adapointr_masked", "E2": "adapointr_full", "PCN": "pcn",
         "PoinTr": "pointr", "B1": "cylnn", "B2": "spline", "B3": "idw"}
METHODS = [ALIAS.get(m, m) for m in ["BM", "E2", "PCN", "PoinTr", "B1", "B2", "B3"]]
SCALE = 0.3048
RW = 0.61
Z_LO, Z_HI = 2.0, 60.0
DZ_STEP = 0.5
N_SLICES = 500
N_THETA = 72
DTH = 2 * np.pi / N_THETA

dfv = pd.read_csv(ROOT / "dataset/pc_v2/samples.csv", encoding="utf-8-sig")
dfv = dfv[dfv["split"] == "test"].reset_index(drop=True)
assert len(dfv) == 150
recalc = pd.read_csv(MET / "mt_long_table_recalc_orig.csv")
assert len(recalc) == 1050


def scale_z(P):
    Q = np.asarray(P, dtype=np.float64).copy()
    Q[:, 2] *= SCALE
    return Q


def wellbore_points(xc, yc, z0, z1):
    zs = np.arange(z0, z1, DZ_STEP)
    th = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    T, Z = np.meshgrid(th, zs)
    return np.column_stack([xc + RW * np.cos(T).ravel(), yc + RW * np.sin(T).ravel(),
                            Z.ravel()]).astype(np.float64)


def radial_areas(pts, xc, yc, zmin, H):
    pts = pts.astype(np.float64)
    dz = H / N_SLICES
    z = pts[:, 2]
    k = np.clip(((z - zmin) / dz).astype(int), 0, N_SLICES - 1)
    th = np.mod(np.arctan2(pts[:, 1] - yc, pts[:, 0] - xc), 2 * np.pi)
    rr = np.hypot(pts[:, 0] - xc, pts[:, 1] - yc)
    tb = np.clip((th / DTH).astype(int), 0, N_THETA - 1)
    A = np.zeros((N_SLICES, N_THETA))
    C = np.zeros((N_SLICES, N_THETA), dtype=int)
    np.maximum.at(A, (k, tb), rr)
    np.add.at(C, (k, tb), 1)
    idx = np.arange(N_THETA)
    areas = np.full(N_SLICES, np.nan)
    for s in range(N_SLICES):
        m = C[s] > 0
        if m.sum() < 3:
            continue
        oi = np.where(m)[0]
        ex_i = np.concatenate([oi - N_THETA, oi, oi + N_THETA])
        ex_v = np.tile(A[s][oi], 3)
        o = np.argsort(ex_i)
        filled = np.interp(idx, ex_i[o], ex_v[o])
        areas[s] = 0.5 * float(np.trapz(filled ** 2, dx=DTH))
    return areas


def volume_of(areas, zmin, H):
    dz = H / N_SLICES
    zc = zmin + (np.arange(N_SLICES) + 0.5) * dz
    m = ~np.isnan(areas)
    if m.sum() < 10:
        return np.nan, int(m.sum())
    return float(np.trapz(areas[m], zc[m])), int(m.sum())


rows = []
anom = []
dev_rows = []
for i in range(150):
    name = str(dfv.loc[i, "name"])
    gt = np.load(REC / "gt" / f"{i:03d}.npy").astype(np.float64)
    assert gt.shape == (16384, 3) and np.isfinite(gt).all()
    zmin = float(gt[:, 2].min())
    zmax = float(gt[:, 2].max())
    H = zmax - zmin
    xc, yc = float(gt[:, 0].mean()), float(gt[:, 1].mean())
    wb = wellbore_points(xc, yc, zmin + Z_LO, zmin + Z_HI)          # Wellbore closure points in original coordinates
    gt_s = scale_z(gt)
    wb_s = scale_z(wb)  # Scale closure points without regenerating them.
    zmin_s, H_s = zmin * SCALE, H * SCALE
    assert abs(zmin_s - float(gt_s[:, 2].min())) < 1e-9 and abs(H_s - float(gt_s[:, 2].max() - gt_s[:, 2].min())) < 1e-9

    gf = np.load(ROOT / "dataset/pc_v2/test/gt_field" / f"{name}.npy")
    gf2 = np.where(gf > 0, gf, 0.0)
    V_field = float(np.pi * np.mean(gf2 ** 2, axis=1).sum() * H / 200)
    V_field_s = float(np.pi * np.mean(gf2 ** 2, axis=1).sum() * H_s / 200)
    assert np.isfinite(V_field) and V_field > 0

    V_ref_o, n_ref_o = volume_of(radial_areas(np.vstack([gt, wb]), xc, yc, zmin, H), zmin, H)
    V_ref_n, n_ref_n = volume_of(radial_areas(np.vstack([gt_s, wb_s]), xc, yc, zmin_s, H_s), zmin_s, H_s)

    rec = dict(i=i, cav=name, level=int(dfv.loc[i, "level"]),
               zmin=zmin, H=H, V_field_orig=V_field, V_field_new=V_field_s,
               V_ref_orig=V_ref_o, N_ref_orig=n_ref_o,
               V_ref_new=V_ref_n, N_ref_new=n_ref_n)
    assert abs(V_field_s - V_field * SCALE) <= abs(V_field) * 1e-12
    if np.isfinite(V_ref_o) and np.isfinite(V_ref_n):
        dev_ref = abs(V_ref_n - V_ref_o * SCALE) / abs(V_ref_o)
        dev_rows.append(dict(method="REF", i=i, cav=name, level=int(dfv.loc[i, "level"]),
                             field="V_ref", rel_dev=float(dev_ref),
                             V_orig=V_ref_o, V_new=V_ref_n,
                             N_finite_orig=n_ref_o, N_finite_new=n_ref_n))
        assert dev_ref <= 1e-3, ("V_ref", i, V_ref_o, V_ref_n, dev_ref)
        if n_ref_o != n_ref_n:
            anom.append(dict(i=i, cav=name, field="V_ref", V_o=V_ref_o, V_n=V_ref_n,
                             note=f"N_finite changed {n_ref_o}->{n_ref_n} (bin-boundary flip)"))
    else:
        anom.append(dict(i=i, cav=name, field="V_ref", V_o=V_ref_o, V_n=V_ref_n,
                         note="REF volume non-finite"))
    for m in METHODS:
        pred = np.load(REC / f"pred_{m}" / f"{i:03d}.npy").astype(np.float64)
        assert pred.shape == (16384, 3) and np.isfinite(pred).all()
        pred_s = scale_z(pred)
        V_o, n_o = volume_of(radial_areas(np.vstack([pred, wb]), xc, yc, zmin, H), zmin, H)
        V_n, n_n = volume_of(radial_areas(np.vstack([pred_s, wb_s]), xc, yc, zmin_s, H_s), zmin_s, H_s)
        rec[f"V_pred_orig_{m}"] = V_o
        rec[f"N_pred_orig_{m}"] = n_o
        rec[f"V_pred_new_{m}"] = V_n
        rec[f"N_pred_new_{m}"] = n_n
        if np.isfinite(V_o) and np.isfinite(V_n):
            dev = abs(V_n - V_o * SCALE) / abs(V_o)
            dev_rows.append(dict(method=m, i=i, cav=name, level=int(dfv.loc[i, "level"]),
                                 field="V_pred", rel_dev=float(dev),
                                 V_orig=V_o, V_new=V_n, N_finite_orig=n_o, N_finite_new=n_n))
            assert dev <= 1e-3, (m, i, V_o, V_n, dev)
            if n_o != n_n:
                anom.append(dict(i=i, cav=name, field=f"V_pred_{m}", V_o=V_o, V_n=V_n,
                                 note=f"N_finite changed {n_o}->{n_n} (bin-boundary flip)"))
        else:
            anom.append(dict(i=i, cav=name, field=f"V_pred_{m}", V_o=V_o, V_n=V_n,
                             note="volume non-finite"))
        # Compare original volumes at archived rounding precision.
        r0 = recalc[(recalc["method"] == m) & (recalc["i"] == i)].iloc[0]
        assert abs(V_o - r0["V_pred"]) <= 0.05 + 1e-9, (m, i, V_o, r0["V_pred"])
        assert abs(V_field - r0["V_field"]) <= 0.05 + 1e-9
        if np.isfinite(V_ref_o):
            assert abs(V_ref_o - r0["V_ref"]) <= 0.05 + 1e-9
    rows.append(rec)
    if (i + 1) % 25 == 0:
        print("VOLUME_PROGRESS", i + 1, flush=True)

df = pd.DataFrame(rows)
long_rows = []
for m in METHODS:
    for _, r in df.iterrows():
        V_o, V_n = r[f"V_pred_orig_{m}"], r[f"V_pred_new_{m}"]
        ef_o = abs(V_o - r["V_field_orig"]) / r["V_field_orig"] if np.isfinite(V_o) else np.nan
        ef_n = abs(V_n - r["V_field_new"]) / r["V_field_new"] if np.isfinite(V_n) else np.nan
        er_o = abs(V_o - r["V_ref_orig"]) / r["V_ref_orig"] if np.isfinite(V_o) and np.isfinite(r["V_ref_orig"]) else np.nan
        er_n = abs(V_n - r["V_ref_new"]) / r["V_ref_new"] if np.isfinite(V_n) and np.isfinite(r["V_ref_new"]) else np.nan
        if np.isfinite(ef_o) and np.isfinite(ef_n):
            # Check relative-error invariance within 1e-3.
            assert abs(ef_n - ef_o) < 1e-3, (m, r["i"], ef_o, ef_n, abs(ef_n - ef_o))
        long_rows.append(dict(method=m, i=int(r["i"]), cav=r["cav"], level=int(r["level"]),
                              V_pred_orig=V_o, V_field_orig=r["V_field_orig"],
                              V_ref_orig=r["V_ref_orig"],
                              err_field_orig=ef_o, err_ref_orig=er_o,
                              V_pred_new=V_n, V_field_new=r["V_field_new"],
                              V_ref_new=r["V_ref_new"],
                              err_field_new=ef_n, err_ref_new=er_n,
                              N_finite_orig=int(r[f"N_pred_orig_{m}"]),
                              N_finite_new=int(r[f"N_pred_new_{m}"])))
long_df = pd.DataFrame(long_rows)
assert len(long_df) == 1050
long_df.to_csv(MET / "test_体积_逐样本坐标敏感性.csv", index=False, encoding="utf-8-sig")
print("saved test_体积_逐样本坐标敏感性.csv", flush=True)

# Archive deviations caused by max-grid binning.
dev_df = pd.DataFrame(dev_rows)
dev_df.to_csv(MET / "test_体积_尺度偏差.csv", index=False, encoding="utf-8-sig")
print("scale dev: n=%d max_rel=%.3e mean_rel=%.3e" %
      (len(dev_df), dev_df["rel_dev"].max(), dev_df["rel_dev"].mean()), flush=True)

summ = long_df.groupby("method")[["err_field_orig", "err_field_new",
                                  "err_ref_orig", "err_ref_new"]].agg(["mean", "median", "std"])
summ.to_csv(MET / "test_体积_汇总.csv", encoding="utf-8-sig")
print(summ.round(6).to_string(), flush=True)
if anom:
    pd.DataFrame(anom).to_csv(MET / "test_体积_异常清单.csv", index=False, encoding="utf-8-sig")
    print("ANOMALY_COUNT", len(anom), flush=True)
print("VOLUME_SENSITIVITY_DONE anomalies=", len(anom), flush=True)
