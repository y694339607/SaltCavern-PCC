"""Synthesize calibrated sonar missingness with deterministic sampling."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

import os
_ROOT = os.environ.get("SCC_ROOT", "/data")
_ARCHIVE = os.environ.get("SCC_ARCHIVE", _ROOT)

MASTER_SEED = 20260921
GRID_ROWS, GRID_COLS = 201, 360
N_FIELD = GRID_ROWS * GRID_COLS
R_MIN_M = 1e-3
FT2M = 0.3048
UNSTABLE_R_FT = 300.0
GARBAGE_R_FT = 1e-3
DEG = np.pi / 180.0
DTH_DEG = 360.0 / GRID_COLS

ANG_STEP_DEG = 0.36
RADIAL_NOISE_M = 0.3
PROTRUSION_EPS_REL = 0.05
PROTRUSION_EPS_ABS_M = 0.30
RECESS_EPS_REL = 0.05
RECESS_EPS_ABS_M = 0.30
SED_R_THRESH_M = 0.02
SHADOW_SMOOTH_W = 5
SHADOW_LOCAL_K = 2
SHADOW_ABOVE_ROWS = 10
SHADOW_DEPTH_ROWS = 10
P_LOSS_MAX = 0.60
SPACING_GRID_M = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0)

LEVEL_TARGET_COVERAGE = {0: 0.70, 1: 0.50, 2: 0.30}
COVERAGE_TOL = 0.02
N_COMPLETE = 16384
N_PARTIAL = 8192

TAG_GEN = 0
TAG_CAL = 1  # Keep calibration draws isolated from generation.


def make_rng(master, tags):
    """Derive a random stream from its purpose tag."""
    sq = np.random.SeedSequence(master, spawn_key=list(tags))
    return np.random.Generator(np.random.Philox(sq))

def parse_num(name):
    m = __import__('re').search(r'(\d+)', str(name))
    return int(m.group(1)) if m else None


def load_height_grid(toml_path):
    """Return floor-to-top heights from TOML geometry."""
    import tomllib
    with open(toml_path, 'rb') as f:
        d = tomllib.load(f)
    fd = float(d['floor-depth'])
    H = float(d['cavern-height'])
    dz = H / (GRID_ROWS - 1)
    return fd + np.arange(GRID_ROWS) * dz

def load_field_perturbed(npy_path):
    """Read a perturbed radius field in metres."""
    a = np.load(npy_path, mmap_mode='r')
    assert a.shape == (GRID_ROWS, GRID_COLS) and a.dtype == np.float32, \
        f'扰动场规格不符: {a.shape} {a.dtype}'
    r = np.asarray(a, dtype=np.float64)
    assert np.isfinite(r).all() and r.min() > 0, '扰动场含非有限或非正值'
    return np.maximum(r, R_MIN_M)

def _read_profile_rft_ft(csv_path):
    """Read final radii in feet and remove residue."""
    import csv
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        rows = [row for row in csv.reader(f) if row]
    r_ft = np.array([float(row[-1]) for row in rows[1:]])
    assert r_ft.shape == (GRID_ROWS,), f'剖面行数 {r_ft.shape} ≠ {GRID_ROWS}'
    assert np.isfinite(r_ft).all(), f'{csv_path.name} 含非有限值'
    r_ft = r_ft.copy()
    r_ft[np.abs(r_ft) < GARBAGE_R_FT] = 0.0
    return r_ft

def resolve_profile_path(out_dir, name):
    """Select a healthy or rescued source profile."""
    p_std = out_dir / f'{name}.radius.csv'
    p_ts = out_dir / f'{name}_ts001.radius.csv'
    if p_std.exists():
        r_ft = _read_profile_rft_ft(p_std)
        if r_ft.max() < UNSTABLE_R_FT:
            return p_std
    if p_ts.exists():
        _read_profile_rft_ft(p_ts)
        return p_ts
    raise FileNotFoundError(f'腔 {name} 无健康剖面（标准名与救回版均不可用）')

def load_field_control(csv_path):
    """Convert control radii to an axisymmetric metre grid."""
    r_ft = _read_profile_rft_ft(csv_path)
    assert r_ft.max() < UNSTABLE_R_FT, \
        f'{csv_path.name} max r = {r_ft.max():.1f} ft ≥ {UNSTABLE_R_FT:.0f} ft（ERR-A-12 不稳定）'
    r_m = np.maximum(r_ft * FT2M, R_MIN_M)
    return np.broadcast_to(r_m[:, None], (GRID_ROWS, GRID_COLS)).copy()

def load_split_table(base):
    """Return authoritative cavity names and groups."""
    import csv
    with open(base / 'perturb' / 'split_400_100.csv', newline='', encoding='utf-8-sig') as f:
        rows = [row for row in csv.reader(f) if row]
    header = [h.strip().lower() for h in rows[0]]
    ci, cg = header.index('name'), header.index('group')
    return {parse_num(r[ci]): (r[ci].strip(), r[cg].strip()) for r in rows[1:]}

def canonical_name(base, name):
    """Normalize identifiers to authoritative cavity names."""
    table = load_split_table(base)
    num = parse_num(name)
    if num not in table:
        raise KeyError(f'腔号 {num} 不在划分表中（有效编号 0–{max(table)}）')
    return table[num]

def load_field(base, name):
    """Load a perturbed field or control profile."""
    base = Path(base)
    num = parse_num(name)
    pert = base / 'perturb' / f'pert_{num:03d}.npy'
    if pert.exists():
        return load_field_perturbed(pert), 'perturbed'
    return load_field_control(resolve_profile_path(base / 'out', name)), 'control'


def mode1_row_mask(h, spacing):
    """Locate inter-layer survey rows by height."""
    if spacing <= 0:
        return np.ones(GRID_ROWS, dtype=bool)
    h0 = h.min()
    dh = np.empty(GRID_ROWS)
    dh[:-1] = np.diff(h)
    dh[-1] = dh[-2]
    k = np.round((h - h0) / spacing)
    return np.abs(h - (h0 + k * spacing)) < 0.5 * dh

def mode2_col_mask(step_deg=ANG_STEP_DEG):
    """Map acquisition angles to source-grid columns."""
    n = max(1, int(round(360.0 / step_deg)))
    cols = np.unique(np.floor(np.arange(n) * step_deg / DTH_DEG).astype(int) % GRID_COLS)
    m = np.zeros(GRID_COLS, dtype=bool)
    m[cols] = True
    return m

def _box_smooth_rows(a, w):
    """Smooth rows using edge extension."""
    pad = w // 2
    ap = np.concatenate([np.tile(a[:1], (pad, 1)), a,
                         np.tile(a[-1:], (pad, 1))], axis=0)
    c = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), ap]), axis=0)
    return (c[w:] - c[:-w]) / w

def mode3_shadow_mask(r, p_rel=PROTRUSION_EPS_REL, p_abs=PROTRUSION_EPS_ABS_M,
                      r_rel=RECESS_EPS_REL, r_abs=RECESS_EPS_ABS_M):
    """Return sediment and protrusion shadows as boolean masks."""
    sed = r <= SED_R_THRESH_M
    rf = np.flipud(r)  # Index zero is the shallowest row after reversal.
    rd = _box_smooth_rows(rf, SHADOW_SMOOTH_W)
    # Exclude first-row boundary protrusions.
    # Windowed maxima prevent spurious deep shadows.
    above_max = np.full((GRID_ROWS, GRID_COLS), -np.inf)
    for k in range(1, SHADOW_ABOVE_ROWS + 1):
        above_max[k:] = np.maximum(above_max[k:], rd[:GRID_ROWS - k])
    # Require a strict local minimum.
    nb_min = np.full_like(rd, np.inf)
    for k in range(1, SHADOW_LOCAL_K + 1):
        nb_min[k:] = np.minimum(nb_min[k:], rd[:-k])
        nb_min[:-k] = np.minimum(nb_min[:-k], rd[k:])
    is_local_min = rd < nb_min
    is_protrusion = (rd < above_max * (1.0 - p_rel) - p_abs) & is_local_min
    is_protrusion[0] = False
    is_protrusion &= ~np.flipud(sed)
    big = np.where(is_protrusion, rd, np.inf)
    pmin_win = np.full((GRID_ROWS, GRID_COLS), np.inf)
    for k in range(1, SHADOW_DEPTH_ROWS + 1):
        pmin_win[k:] = np.minimum(pmin_win[k:], big[:-k])
    shadow_flip = rf > pmin_win * (1.0 + r_rel) + r_abs
    return sed | np.flipud(shadow_flip)

def mode5_layer_loss(row_mask, p_loss, rng, row_weight=None):
    """Drop calibrated survey layers without replacement."""
    idx = np.where(row_mask)[0]
    lost = np.zeros(GRID_ROWS, dtype=bool)
    if len(idx) == 0:
        return lost
    order = rng.permutation(len(idx))
    if row_weight is None:
        k = min(int(round(p_loss * len(idx))), len(idx))
    else:
        w = np.maximum(np.asarray(row_weight, dtype=np.float64)[idx][order], 0.0)
        need = p_loss * w.sum()
        k = min(int(np.searchsorted(np.cumsum(w), need)) + 1, len(idx))
    lost[idx[order[:k]]] = True
    return lost


def calibrate(r, h, level, cav):
    """Calibrate layer spacing and dropout to target coverage."""
    target = LEVEL_TARGET_COVERAGE[level]
    rng = make_rng(MASTER_SEED, [cav, level, TAG_CAL])  # noqa: F841 reserved
    cols = mode2_col_mask()
    shadow = mode3_shadow_mask(r)
    feasible = []
    for s in SPACING_GRID_M:
        rows = mode1_row_mask(h, s)
        bk = (np.outer(rows, cols) & ~shadow).sum() / N_FIELD
        if bk >= target + COVERAGE_TOL / 4:
            p_loss = float(np.clip(1.0 - target / bk, 0.0, P_LOSS_MAX))
            feasible.append((p_loss, abs(s - 2.0), s, bk))
    if not feasible:
        # Preserve physically limited coverage when occlusion dominates.
        rows = mode1_row_mask(h, 0.0)
        bk = (np.outer(rows, cols) & ~shadow).sum() / N_FIELD
        return {'spacing': 0.0, 'p_loss': 0.0, 'base_keep': float(bk),
                'shadow_limited': True}
    feasible.sort(key=lambda t: (t[0], t[1]))
    p_loss, _, s, bk = feasible[0]
    return {'spacing': float(s), 'p_loss': p_loss, 'base_keep': float(bk)}

def synth_masks(r, h, level, cav):
    """Synthesize observation masks and realized coverage."""
    params = calibrate(r, h, level, cav)
    rng = make_rng(MASTER_SEED, [cav, level, TAG_GEN])
    rows = mode1_row_mask(h, params['spacing'])
    cols = mode2_col_mask()
    shadow = mode3_shadow_mask(r)
    row_obs = np.count_nonzero(cols) - np.count_nonzero(shadow, axis=1)
    lost = mode5_layer_loss(rows, params['p_loss'], rng, row_weight=np.maximum(row_obs, 0))
    observed = np.outer(rows, cols) & ~shadow & ~np.outer(lost, np.ones(GRID_COLS, dtype=bool))
    return observed, params

def coverage_steps(r, h, params):
    """Return cumulative coverage by missingness mode."""
    rows = mode1_row_mask(h, params['spacing'])
    cols = mode2_col_mask()
    shadow = mode3_shadow_mask(r)
    c1 = np.outer(rows, cols)
    c2 = c1 & ~shadow
    out = {'mode1_层间空洞': c1.sum() / N_FIELD,
           'mode3_遮挡后': c2.sum() / N_FIELD}
    return out


def _bilinear_periodic(r, fr, fj):
    """Interpolate with periodic columns and clipped rows."""
    fr = np.clip(fr, 0.0, GRID_ROWS - 1 - 1e-9)
    i0 = np.floor(fr).astype(int)
    frf = fr - i0
    fj = np.mod(fj, GRID_COLS)
    j0 = np.floor(fj).astype(int)
    fjf = fj - j0
    i1 = i0 + 1
    j1 = (j0 + 1) % GRID_COLS
    return (r[i0, j0] * (1 - frf) * (1 - fjf) + r[i1, j0] * frf * (1 - fjf)
            + r[i0, j1] * (1 - frf) * fjf + r[i1, j1] * frf * fjf)

def sample_points(r, h, cell_mask, n_points, rng, add_noise=False, noise_sigma=0.0):
    """Sample observed cells with area weighting and jitter."""
    w = np.where(cell_mask, r, 0.0).ravel()
    total = w.sum()
    assert total > 0 and n_points <= int((w > 0).sum()), '可观测格数不足，无法抽取所需点数'
    idx = rng.choice(N_FIELD, size=n_points, replace=False, p=w / total)
    ii, jj = np.unravel_index(idx, (GRID_ROWS, GRID_COLS))
    n = n_points
    dh = np.empty(GRID_ROWS)
    dh[:-1] = np.diff(h)
    dh[-1] = dh[-2]
    dz = float(np.mean(dh))
    h_jit = h[ii] + (rng.random(n) - 0.5) * dh[ii]
    th_jit = (jj + rng.random(n)) * DTH_DEG
    fr = (h_jit - h[0]) / dz
    fj = th_jit / DTH_DEG
    rr = _bilinear_periodic(r, fr, fj)
    if add_noise:
        rr = np.maximum(rr + rng.normal(0.0, noise_sigma, n), R_MIN_M)  # Add noise only to observed radial coordinates.
    th = th_jit * DEG
    pts = np.empty((n, 3), dtype=np.float32)
    pts[:, 0] = rr * np.cos(th)
    pts[:, 1] = rr * np.sin(th)
    pts[:, 2] = h_jit
    return pts


def volume_analytic(r, h):
    """Integrate axisymmetric cross-sectional areas."""
    dh = np.gradient(h)
    return float(np.sum(np.pi * np.mean(r ** 2, axis=1) * dh))

def volume_from_points(pts, h):
    """Estimate cloud volume from height-binned radii."""
    dz = float(np.mean(np.diff(h)))
    rows = np.clip(np.round((pts[:, 2] - h[0]) / dz).astype(int), 0, GRID_ROWS - 1)
    rr = np.hypot(pts[:, 0], pts[:, 1]).astype(np.float64)
    cnt = np.bincount(rows, minlength=GRID_ROWS).astype(np.float64)
    r2 = np.bincount(rows, weights=rr ** 2, minlength=GRID_ROWS)
    r2m = np.divide(r2, cnt, out=np.zeros_like(r2), where=cnt > 0)
    return float(np.sum(np.pi * r2m * np.gradient(h)))


def _plot_mask_profile(r, h, shadow, out_png, title):
    """Plot radial profiles and shadow maps."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    prof = r.mean(axis=1)
    th = np.arange(GRID_COLS + 1) * DTH_DEG
    g = np.gradient(h)
    hh = np.concatenate([h - 0.5 * g, [h[-1] + 0.5 * g[-1]]])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8), sharey=True,
                                   gridspec_kw={'width_ratios': [1, 1.6]})
    ax1.plot(prof, h, lw=1.2)
    ax1.set_xlabel('mean r over θ (m)')
    ax1.set_ylabel('h (m)')
    ax1.set_title('profile')
    mesh = ax2.pcolormesh(th, hh, shadow.astype(int), cmap='Reds', vmin=0, vmax=1)
    ax2.set_xlabel('θ (deg)')
    ax2.set_xlim(0, 360)
    ax2.set_title('shadow map (dark = shadowed cells)')
    fig.colorbar(mesh, ax=ax2, label='shadow flag', shrink=0.6)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)

def _plot_points_overlay(pts_p, pts_c, out_png, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(pts_p[:, 0], pts_p[:, 1], pts_p[:, 2], s=1, c='tab:blue',
               alpha=0.5, label=f'partial {len(pts_p)}')
    ax.scatter(pts_c[:, 0], pts_c[:, 1], pts_c[:, 2], s=1, c='tab:orange',
               alpha=0.3, label=f'complete {len(pts_c)}')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_zlabel('h (m)')
    ax.set_title(title)
    ax.legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)

def run_smoke(base, name, outdir):
    """Run deterministic smoke checks across coverage tiers."""
    base = Path(base)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    name, group = canonical_name(base, name)
    num = parse_num(name)
    r, kind = load_field(base, name)
    h = load_height_grid(base / 'tomls' / f'{name}.toml')
    print(f'[smoke] 腔 {name}（划分表分组 {group}；数据源 {kind}），'
          f'Δz = {np.mean(np.diff(h)):.3f} m，r ∈ [{r.min():.2f}, {r.max():.2f}] m')

    cov_det = None
    for level in sorted(LEVEL_TARGET_COVERAGE):
        observed, params = synth_masks(r, h, level, num)
        cov = observed.sum() / N_FIELD
        target = LEVEL_TARGET_COVERAGE[level]
        steps = coverage_steps(r, h, params)
        rng_p = make_rng(MASTER_SEED, [num, level, TAG_GEN])
        pts_c = sample_points(r, h, np.ones((GRID_ROWS, GRID_COLS), bool),
                              N_COMPLETE, rng_p)
        pts_p = sample_points(r, h, observed, N_PARTIAL, rng_p,
                              add_noise=True, noise_sigma=RADIAL_NOISE_M)
        V_ref = volume_analytic(r, h)
        V_pc = volume_from_points(pts_c, h)
        rel = abs(V_pc - V_ref) / V_ref
        # Recomputed masks must match bit for bit.
        observed2, _ = synth_masks(r, h, level, num)
        det = hashlib.md5(observed.tobytes()).hexdigest() == \
            hashlib.md5(observed2.tobytes()).hexdigest()
        cov_det = det if cov_det is None else (cov_det and det)
        print(f'  档位 {level}（目标覆盖 {target:.0%}）：'
              f'层间距 {params["spacing"]:.1f} m，p_loss {params["p_loss"]:.3f}，'
              f'基底 {params["base_keep"]:.3f}')
        print(f'    逐模式累计覆盖率：' +
              '，'.join(f'{k} {v:.3f}' for k, v in steps.items()) +
              f'，合成后实测 {cov:.3f}（偏差 {cov - target:+.3f}）')
        print(f'    点数：partial {len(pts_p)}，complete {len(pts_c)}；'
              f'体积 解析 {V_ref:.1f} m³ / 点云 {V_pc:.1f} m³，相对偏差 {rel:.3%}')
        print(f'    确定性复核：{"一致" if det else "不一致（FAIL）"}')
        if params.get('shadow_limited'):
            print(f'    警告：遮挡受限（基底 {params["base_keep"]:.3f} < 目标 {target:.2f}），'
                  f'覆盖率由物理遮挡决定；该腔应记录为 shadow_limited 并复核实测遮挡比例')
        eff_target = min(target, params['base_keep'])
        assert abs(cov - eff_target) <= COVERAGE_TOL + 0.01, \
            f'档位 {level} 覆盖率偏差超容限'
        assert rel < 0.02, f'体积相对偏差 {rel:.3%} ≥ 2%'
        _plot_mask_profile(r, h, mode3_shadow_mask(r),
                           outdir / f'{name}_L{level}_mask_profile.png',
                           f'{name} L{level} shadow profile (MS--01 check)')
        _plot_points_overlay(pts_p, pts_c,
                             outdir / f'{name}_L{level}_points.png',
                             f'{name} L{level} partial vs complete')
    print(f'[smoke] 完成，图件输出至 {outdir.resolve()}')
    return 0 if cov_det else 1

def main():
    ap = argparse.ArgumentParser(description=' 残缺合成器 smoke（单腔三档）')
    ap.add_argument('--base', default='.', help='week1/d34_batch 目录')
    ap.add_argument('--cav', required=True, help='腔名（如 cav_242 或 pert_001）')
    ap.add_argument('--outdir', default='validate/dataset_check/smoke')
    args = ap.parse_args()
    raise SystemExit(run_smoke(args.base, args.cav, args.outdir))

if __name__ == '__main__':
    main()