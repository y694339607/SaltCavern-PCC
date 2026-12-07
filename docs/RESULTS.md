# Main results of the manuscript · 论文主要结果

> All values are in the physical metric frame. Differences are
> “masked configuration − ID-1024”; intervals are cavity-level cluster bootstrap
> (10 000 resamples, 95 % percentile). The main 2×2 endpoint uses seed **20261114**;
> the nine-configuration G2/G3 rows and the three validation endpoints use seed
> **20261103**. See `results/replication_check.csv` for the machine-readable check.
> 数值均为物理米制；差值为“掩码配置 − ID-1024”；区间为腔级聚类 bootstrap（10000 次，
> 95% 百分位）。主 2×2 终点使用种子 **20261114**；九配置 G2/G3 行与三次验证集终点使用
> 种子 **20261103**。逐项核对见 `results/replication_check.csv`。

## Table 3 · 表 3 — Overall results · 总体结果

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

## Table 4 · 表 4 — Dual reference × support (test, default 500×72/max) · 双参考、双支撑 2×2 比较

| Reference · 参考定义 | Support · 支撑集合 | ID-1024 (%) | Masked (%) · 掩码配置 | Difference [95% CI] · 差值 | Positive/negative · 正/负腔体数 |
|---|---|---:|---:|---|---:|
| \(V_{field}\) | Full · 全支撑 | 1.757 | 1.587 | −0.170 [−0.521, +0.189] | 20/30 |
| \(V_{field}\) | Common · 共同支撑 | 1.247 | 1.515 | +0.267 [+0.063, +0.471] | 30/20 |
| Complete-cloud reference · 完整点云参考 | Full · 全支撑 | 1.469 | 1.889 | +0.420 [−0.019, +0.855] | 27/23 |
| Complete-cloud reference · 完整点云参考 | Common · 共同支撑 | 0.170 | 1.285 | **+1.115 [+0.889, +1.366]** | 50/0 |

## Table 5 · 表 5 — Main endpoint over nine grid–operator combinations (test, common support) · 九种网格—算子组合

| Grid · 网格 | Operator · 算子 | N_common | ID-1024 (%) | Masked (%) · 掩码 | Difference [95% CI] · 差值 | Same-direction · 同向腔 |
|---|---|---:|---:|---:|---|---:|
| 500×72 | max | 155.6 | 0.170 | 1.285 | **+1.115 [+0.889, +1.366]** | 50/50 |
| 500×72 | mean | 155.6 | 0.158 | 1.165 | +1.007 [+0.829, +1.194] | 50/50 |
| 250×36 | max | 105.8 | 0.453 | 2.412 | +1.960 [+1.521, +2.431] | 48/50 |
| 250×36 | mean | 105.8 | 0.234 | 1.132 | +0.899 [+0.723, +1.082] | 48/50 |
| 1000×144 | max | 203.7 | 0.192 | 1.343 | +1.150 [+0.918, +1.430] | 50/50 |
| 1000×144 | mean | 203.7 | 0.191 | 1.355 | +1.164 [+0.930, +1.441] | 50/50 |

## Table 6 · 表 6 — Main endpoint across three validation runs · 三次验证集主要终点

| Run · 运行 | Masked \(V_{field}\) (%) · 掩码 | Endpoint (pp) · 主终点 | Cavity-level 95% CI · 腔级区间 | Same-direction · 同向腔 | N_common |
|---|---:|---:|---|---:|---:|
| Main run · 主运行 | 1.459 | +0.952 | [+0.738, +1.193] | 50/50 | 151.0 |
| Order repeat 1 · 顺序重复 1 | 1.679 | +1.282 | [+1.040, +1.544] | 50/50 | 151.0 |
| Order repeat 2 · 顺序重复 2 | 1.917 | +1.345 | [+1.010, +1.727] | 50/50 | 150.9 |

