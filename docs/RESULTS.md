# Main results of the manuscript · 论文主要结果

> All values are in the physical metric frame. Differences are
> “masked configuration − ID-1024”; intervals are cavity-level cluster bootstrap
> (10 000 resamples, 95 % percentile). The main 2×2 endpoint uses seed **20261114**;
> the nine-configuration G2/G3 rows and the three validation endpoints use seed
> **20261103**. See `results/replication_check.csv` for the machine-readable check.
> 数值均为物理米制；差值为“掩码配置 − ID-1024”；区间为腔级聚类 bootstrap（10000 次，
> 95% 百分位）。主 2×2 终点使用种子 **20261114**；九配置 G2/G3 行与三次验证集终点使用
> 种子 **20261103**。逐项核对见 `results/replication_check.csv`。

## Table 3 · 表 3 — Overall results (test split, one protocol run) · 总体结果（测试集，单次协议运行）

| Method · 方法 | CD₁ (m) | V_field (%) | V_ref (%) | N_slice · 平均可积分切片数 |
|---|---:|---:|---:|---:|
| Cyl-NN · 柱面最近邻 | 0.92 ± 0.17 | 1.643 | 0.635 | 494.6 |
| AdaPoinTr masked · 掩码配置 | 0.97 ± 0.20 | 1.587 | 1.889 | 402.2 |
| AdaPoinTr full-region · 全区域监督 | 1.00 ± 0.20 | 1.765 | 2.322 | 402.6 |
| PCN | 1.62 ± 0.44 | 2.292 | 2.844 | 459.3 |
| IDW · 反距离加权 | 1.27 ± 0.32 | 4.695 | 6.081 | 494.6 |
| PoinTr | 1.61 ± 0.42 | 7.821 | 8.814 | 300.2 |
| Periodic spline · 周期样条 | 1.60 ± 0.59 | 8.668 | 9.836 | 494.6 |
| ID-1024 (no completion) · 不补全基线 | 1.97 ± 0.37 | 1.757 | **1.469** | 157.1 |

The ID-1024 \(V_{ref}\) is **1.469 %**, computed by the same closure-and-integration
pipeline as every other row; it is not a missing value. Earlier repository tables showed
“—”, which is superseded by the current manuscript.
· ID-1024 的 \(V_{ref}\) 为 **1.469%**，由与其他行相同的闭合—积分流程计算，不是缺失值；
仓库旧表的“—”已被当前论文取代。

The seven method rows are archived in `results/table4_per_sample.csv` (the filename is
legacy; it corresponds to **current Table 3**, not to the current Table 4). The ID-1024
full-support references come from the final 2×2 archive
(`results/test_2x2_summary_bootstrap.csv`).
· 七种方法逐样本结果在 `results/table4_per_sample.csv`（文件名为旧名，对应当前**表 3**，
不是当前表 4）；ID-1024 全支撑参考值取自最终 2×2 归档
（`results/test_2x2_summary_bootstrap.csv`）。

## Table 4 · 表 4 — Dual reference × support (test, default 500×72/max) · 双参考、双支撑 2×2 比较

| Reference · 参考定义 | Support · 支撑集合 | ID-1024 (%) | Masked (%) · 掩码配置 | Difference [95% CI] · 差值 | Positive/negative · 正/负腔体数 |
|---|---|---:|---:|---|---:|
| \(V_{field}\) | Full · 全支撑 | 1.757 | 1.587 | −0.170 [−0.521, +0.189] | 20/30 |
| \(V_{field}\) | Common · 共同支撑 | 1.247 | 1.515 | +0.267 [+0.063, +0.471] | 30/20 |
| Complete-cloud reference · 完整点云参考 | Full · 全支撑 | 1.469 | 1.889 | +0.420 [−0.019, +0.855] | 27/23 |
| Complete-cloud reference · 完整点云参考 | Common · 共同支撑 | 0.170 | 1.285 | **+1.115 [+0.889, +1.366]** | 50/0 |

The last row is the manuscript’s main endpoint. The 2×2 archive is
`results/test_2x2_per_sample.csv`; the summary is
`results/test_2x2_summary_bootstrap.csv`, reproduced by
`code/stats/test_2x2_bootstrap.py` with seed 20261114.
· 末行为论文主终点；逐样本归档 `results/test_2x2_per_sample.csv`，汇总
`results/test_2x2_summary_bootstrap.csv`，由 `code/stats/test_2x2_bootstrap.py`
（种子 20261114）复现。

By tier (common support, descriptive) · 分档（共同支撑，描述性）：L0 +0.984,
L1 +1.081, L2 +1.281 pp. Stratified by the baseline’s valid azimuth-cell count ·
按基线有效方位格数分层：≤6 cells +1.135 (49/50 cavities positive · 腔为正);
≥30 cells +0.780 (40 cavities positive).

## Table 5 · 表 5 — Main endpoint over nine grid–operator combinations (test, common support) · 九种网格—算子组合

| Grid · 网格 | Operator · 算子 | N_common | ID-1024 (%) | Masked (%) · 掩码 | Difference [95% CI] · 差值 | Same-direction · 同向腔 |
|---|---|---:|---:|---:|---|---:|
| 500×72 | max | 155.6 | 0.170 | 1.285 | **+1.115 [+0.889, +1.366]** | 50/50 |
| 500×72 | mean | 155.6 | 0.158 | 1.165 | +1.007 [+0.829, +1.194] | 50/50 |
| 250×36 | max | 105.8 | 0.453 | 2.412 | +1.960 [+1.521, +2.431] | 48/50 |
| 250×36 | mean | 105.8 | 0.234 | 1.132 | +0.899 [+0.723, +1.082] | 48/50 |
| 1000×144 | max | 203.7 | 0.192 | 1.343 | +1.150 [+0.918, +1.430] | 50/50 |
| 1000×144 | mean | 203.7 | 0.191 | 1.355 | +1.164 [+0.930, +1.441] | 50/50 |

Note · 注：the three p95 configurations coincide with the max configuration of the same
grid (difference < 10⁻³ pp) and are merged here; all nine combinations enter the
“direction unchanged” check. The 500×72/max and p95 rows use the final 2×2 bootstrap
(seed 20261114); the other rows use the nine-configuration run (seed 20261103). Both
round to the manuscript’s three-decimal display.
· 三种 p95 配置与同网格 max 配置数值一致（差 < 10⁻³ 个百分点），合并列示；九种组合全部
参与“方向不变”判断。500×72/max 与 p95 行使用最终 2×2 bootstrap（种子 20261114），其余行
使用九配置运行（种子 20261103）；两者均与论文三位小数显示一致。
Full-support range over the same configurations · 全支撑口径同批配置：masked
1.587–2.542 %, ID-1024 1.757–2.799 %.

## Table 6 · 表 6 — Main endpoint across three validation runs · 三次验证集主要终点

| Run · 运行 | Masked \(V_{field}\) (%) · 掩码 | Endpoint (pp) · 主终点 | Cavity-level 95% CI · 腔级区间 | Same-direction · 同向腔 | N_common |
|---|---:|---:|---|---:|---:|
| Main run · 主运行 | 1.459 | +0.952 | [+0.738, +1.193] | 50/50 | 151.0 |
| Order repeat 1 · 顺序重复 1 | 1.679 | +1.282 | [+1.040, +1.544] | 50/50 | 151.0 |
| Order repeat 2 · 顺序重复 2 | 1.917 | +1.345 | [+1.010, +1.727] | 50/50 | 150.9 |

The corresponding main-run value on the test split is **+1.115 [+0.889, +1.366]**.
· 主运行测试集对应值 **+1.115 [+0.889, +1.366]**。

---

## Additional validation results (not merged into Table 3) · 附加验证集结果（不并入表 3）

These are kept for repository completeness; the current manuscript’s Table 3 is
test-only. · 保留供仓库核对；当前论文表 3 只列测试集。

| Method · 方法 | Val CD₁ (m) | Val \(V_{field}\) (%) | Val \(V_{ref}\) (%) | N_slice (val/test) |
|---|---:|---:|---:|---:|
| Cyl-NN | 0.90 ± 0.20 | 1.660 | 0.754 | 493.2/494.6 |
| AdaPoinTr masked | 0.90 ± 0.21 | 1.459 | 1.628 | 406.6/402.2 |
| AdaPoinTr full-region | 0.95 ± 0.22 | 1.468 | 2.123 | 405.3/402.6 |
| PCN | 1.52 ± 0.37 | 2.538 | 3.210 | 453.7/459.3 |
| IDW | 1.19 ± 0.32 | 4.260 | 5.618 | 493.2/494.6 |
| PoinTr | 1.50 ± 0.41 | 8.853 | 9.852 | 294.3/300.2 |
| Periodic spline | 1.77 ± 2.92 | 198.399* | 202.430* | 493.2/494.6 |
| ID-1024 | 1.87 ± 0.34 | 1.843 | — | 152.3/157.1 |

\* The validation mean of the periodic spline is dominated by extreme failures; medians
are 4.723 %/5.969 %. · 周期样条验证集均值受极端失效样本主导，中位数 4.723%/5.969%。

---

## Additional analyses, not in the current manuscript · 附加分析（未纳入当前论文）

The following analyses are retained in the repository but are **not part of the current
manuscript**. They must not be cited as current manuscript tables or figures.
· 以下分析保留在仓库中，但**不属于当前论文**；不得作为当前论文的表格或图件引用。

### Old Table 7 · 原表 7 — Fixed-initialization data-order repeats (validation, masked − full)

| Run · 运行 | Metric · 指标 | Masked · 掩码 | Full · 全区域 | Difference [95% CI] · 差值 |
|---|---|---:|---:|---|
| Order repeat 1 | \(V_{field}\) (%) | 1.679 | 3.329 | −1.649 [−2.292, −1.078] |
| Order repeat 1 | \(V_{ref}\) (%) | 2.183 | 4.590 | −2.406 [−3.022, −1.882] |
| Order repeat 1 | CD₁ (m) | 1.069 | 1.124 | −0.055 [−0.066, −0.044] |
| Order repeat 2 | \(V_{field}\) (%) | 1.917 | 1.571 | +0.347 [+0.008, +0.744] |
| Order repeat 2 | \(V_{ref}\) (%) | 1.823 | 1.672 | +0.151 [−0.135, +0.464] |
| Order repeat 2 | CD₁ (m) | 0.998 | 0.982 | +0.015 [+0.005, +0.025] |

### Negative controls (validation, control − masked, \(V_{field}\))

| Control · 对照 | Semantics · 语义 | Control \(V_{field}\) (%) | Paired difference [95% CI] · 配对差 | Same-direction · 同向腔 |
|---|---|---|---:|---|---:|
| Control 1 | mask band shifted · 掩码带错位 | 2.543 | +1.084 [+0.607, +1.577] | 35/15 |
| Control 2 | same number of points removed at random · 随机同量剔除 | 2.359 | +0.900 [+0.141, +1.879] | 26/24 |
| Control 3 | prediction side only · 仅预测侧剔除 | 2.372 | +0.913 [+0.365, +1.527] | 32/18 |

Masked configuration 1.459 %; all three means are positive. · 掩码配置 1.459%；三项均值均为正。

### Initialization stratum (validation)

| Configuration · 配置 | \(V_{field}\) (%) | \(V_{ref}\) (%) | CD₁ (m) |
|---|---:|---:|---:|
| Masked · 掩码 | 6.745 | 7.808 | 2.164 |
| Full-region · 全区域 | 21.020 | 22.690 | 2.238 |

Four of the five arbitrary-initialization repeats degrade both configurations
geometrically (CD₁ 13–19 m); only the run above converged, and the internal normalized
CD₂ did not warn. Its masked \(V_{field}\) is 4.6× worse than the main run (1.459 %).
· 五组任意初始化重复中四组两种配置同时几何退化（CD₁ 13–19 m），仅上表一组收敛；内部
归一化 CD₂ 未预警。该组掩码 \(V_{field}\) 较主运行（1.459%）劣化 4.6 倍。

### Exploratory results (validation)

- Masked \(V_{field}\) by tier · 掩码 \(V_{field}\) 分档：L0 1.303 % / L1 1.514 % / L2 1.945 %.
- Local surface · 局部表面：masked vs Cyl-NN normal-deviation median 7.78° vs 21.23°,
  p90 13.46° vs 64.44°; spread p95 1.51 vs 1.35 m; sparse-region coverage 3.9 pp lower.
- Multi-valued cells · 多值几何子集：masked vs Cyl-NN per-cell CD −0.041 m
  [−0.095, +0.011] (crosses zero · 跨零); continuous-gap band +0.191 m [0.074, 0.245];
  observed cells +0.154 m [0.125, 0.180] (radial quantity, invariant under the vertical
  map · 径向量，不随垂向缩放变化).
- Over-estimation share (L2, test) · 高估比例：masked signed error mean +0.231 %
  [−0.444, +0.936], 46 % of samples over-estimate, 16 pp higher than ID-1024 (p = 0.108).
