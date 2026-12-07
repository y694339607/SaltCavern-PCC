# results/ · 逐样本结果

> Bilingual document: English first, Chinese below. · 中英双语：上为英文，下为中文。
>
> `table4_per_sample.csv` is a **legacy filename**: it corresponds to **current Table 3**,
> not to the current Table 4. Filenames are kept unchanged to avoid breaking existing code
> paths.
> **当前论文表号**：表 3—表 6。`table4_per_sample.csv` 为**旧文件名**，对应当前**表 3**，
> 不是当前表 4。为避免破坏既有代码路径，不批量重命名 CSV。

## English

Per-sample and summary results.

| File | Content | Current manuscript |
|---|---|---|
| `table4_per_sample.csv` | 7 method tags × 150 test samples: CD₁, V_pred, V_field, V_ref, both error columns | **Table 3** (legacy filename) |
| `test_2x2_per_sample.csv` | final 2×2 per-sample archive (A/B/C/D cells), 150 test samples | **Table 4** |
| `test_2x2_summary_bootstrap.csv` | final 2×2 summary: means, 95 % CIs, cavity signs | **Table 4** |
| `test_2x2_bootstrap_check.csv` | regenerated 2×2 summary by `code/stats/test_2x2_bootstrap.py` | check for Table 4 |
| `test_id1024_masked_common_per_sample.csv` | older common-support per-sample file (D cell) | Table 3/4 baseline; superseded by the final 2×2 archive for Table 4 |
| `nine_config_summary.csv` / `nine_config_per_sample.csv` | nine grid–operator combinations | **Table 5** |
| `three_run_endpoint.csv` | cavity-level endpoint of the three validation runs | **Table 6** |
| `val_main_per_sample.csv`, `val_order1_per_sample.csv`, `val_order2_per_sample.csv` | masked configuration across the three validation runs | **Table 6** |
| `replication_check.csv` | manuscript value vs recomputed value, CI, signs, bootstrap settings, code hash | Tables 3–6 |
| `repeats_per_sample.csv` | both configurations × two data-order repeats (600 rows) | additional (old Table 7) |
| `negative_control_summary.csv` / `negative_control_init_per_sample.csv` | three negative controls | additional |
| `init_summary.csv` / `init_repeats_per_sample.csv` | initialization stratum (900 rows) | additional |
| `density_strata_test.csv` / `density_strata_val_repeats.csv` | endpoint stratified by the ID-1024 valid azimuth-cell count | additional |
| `slice_azimuth_counts.csv` | valid azimuth cells per slice (150 000 rows) | additional input |
| `multivalue_per_sample.csv` | radial multi-value geometry per sample (1350 rows) | additional |
| `sample_geometry_test.csv` | centroid, z range and observed z span per test sample | volume recomputation |
| `id_baseline_per_sample.csv` | ID-1024 baseline on the 150 validation samples | additional validation |

Column headers are kept in Chinese to match the released working files. All geometric
quantities are in the recorded frame (`z_m = 0.3048 z` applied to obtain metric units).
`sample_geometry_test.csv` provides the per-sample closure inputs; together with
`predictions/` the volumes can be recomputed without the complete dataset.

The final 2×2 summary uses `np.random.default_rng(20261114)`, one stream consumed in the
order A → B → C → D, 10 000 resamples of 50 cavities. The nine-configuration G2/G3 rows
and the three validation endpoints use seed 20261103.

---

## 中文

逐样本与汇总结果。

| 文件 | 内容 | 当前论文位置 |
|---|---|---|
| `table4_per_sample.csv` | 7 种方法 × 150 个测试样本：CD₁、V_pred、V_field、V_ref 与两个误差列 | **表 3**（旧文件名） |
| `test_2x2_per_sample.csv` | 最终 2×2 逐样本归档（A/B/C/D 四格），150 个测试样本 | **表 4** |
| `test_2x2_summary_bootstrap.csv` | 最终 2×2 汇总：均值、95% 区间、腔体符号 | **表 4** |
| `test_2x2_bootstrap_check.csv` | 由 `code/stats/test_2x2_bootstrap.py` 重新生成的 2×2 汇总 | 表 4 核对 |
| `test_id1024_masked_common_per_sample.csv` | 较早的共同支撑逐样本文件（D 格） | 表 3/表 4 基线；表 4 以最终 2×2 归档为准 |
| `nine_config_summary.csv` / `nine_config_per_sample.csv` | 九种网格—算子组合 | **表 5** |
| `three_run_endpoint.csv` | 三次验证集运行的腔级终点 | **表 6** |
| `val_main_per_sample.csv`、`val_order1_per_sample.csv`、`val_order2_per_sample.csv` | 掩码配置在三次验证集运行中的结果 | **表 6** |
| `replication_check.csv` | 论文值 vs 重算值、区间、符号、bootstrap 设置与代码哈希 | 表 3—表 6 |
| `repeats_per_sample.csv` | 两个配置 × 两次数据顺序重复（600 行） | 附加（原表 7） |
| `negative_control_summary.csv` / `negative_control_init_per_sample.csv` | 三项阴性对照 | 附加 |
| `init_summary.csv` / `init_repeats_per_sample.csv` | 初始化维度（900 行） | 附加 |
| `density_strata_test.csv` / `density_strata_val_repeats.csv` | 按 ID-1024 有效方位格数分层的终点 | 附加 |
| `slice_azimuth_counts.csv` | 逐切片有效方位格数（150 000 行） | 附加输入 |
| `multivalue_per_sample.csv` | 逐样本径向多值几何（1350 行） | 附加 |
| `sample_geometry_test.csv` | 每个测试样本的质心、z 范围与观测 z 跨度 | 体积重算 |
| `id_baseline_per_sample.csv` | ID-1024 基线在 150 个验证样本上的结果 | 附加验证集 |

列名保留中文，以便与发布的工作文件一致。全部几何量处于记录坐标（乘 `z_m = 0.3048 z`
后即为米制）。`sample_geometry_test.csv` 提供逐样本的闭格架输入；配合 `predictions/`
即可在不访问完整数据集的情况下重算体积。

最终 2×2 汇总使用 `np.random.default_rng(20261114)`，按 A → B → C → D 顺序消费同一随机流，
50 腔有放回重采样 10000 次。九配置 G2/G3 行与三次验证集终点使用种子 20261103。
