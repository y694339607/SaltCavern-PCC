# SaltCavern-PCC

**盐穴声呐点云补全：配对基准与几何-库容分离评价协议**

论文《盐穴声呐点云补全：配对基准与几何-库容分离评价协议》的配套代码仓库。

---

## 项目概述

盐穴声呐测腔在垂向上逐层离散采样，缺失呈逐层、柱面化且与几何相关，而非随机删点。库容由闭合曲面积分决定，几何指标本身不回答库容是否可用。

本仓库提供：

1. **配对仿真基准**：以开源造腔仿真软件 [Sansmic](https://github.com/sandialabs/sansmic) 生成 500 个腔体（400 个施加统计扰动、100 个轴对称对照），按四类声呐观测机制与一项角分辨率表示上限合成 70%/50%/30% 三档观测，共 **1500 对样本**（残缺存储 8192 点 / 模型输入 1024 点 / 真值与深度模型输出 16384 点）；数据按腔体隔离划分为训练/验证/测试 = 400/50/50 腔。
2. **几何—库容解耦评价协议**：独立仿真半径场体积 V_field 与同流程完整点云参考体积 V_ref 双参考、可积分切片计数 N_slice、三方可积分切片共同支撑 N_common、与模型输入同源的不补全基线（ID-1024）。
3. **论文分析与附加分析**：当前表 5—表 6 覆盖九种网格—算子组合与三次验证集运行；初始化维度、密度分层、三项阴性对照、局部表面与径向多值分析属于**未纳入当前论文的附加分析**（`code/stats/`）。
4. **可复现交付**：固定划分清单、逐样本指标与积分、统计代码。

## 主要结果（物理米制）

当前论文**表 3**（测试集，一次协议运行）：

| 方法 | CD1 (m) | V_field (%) | V_ref (%) | N_slice |
|---|---|---|---|---|
| 柱面最近邻插值（Cyl-NN） | 0.92 ± 0.17 | 1.643 | 0.635 | 494.6 |
| AdaPoinTr 掩码配置 | 0.97 ± 0.20 | 1.587 | 1.889 | 402.2 |
| AdaPoinTr 全区域配置 | 1.00 ± 0.20 | 1.765 | 2.322 | 402.6 |
| PCN | 1.62 ± 0.44 | 2.292 | 2.844 | 459.3 |
| 反距离加权（IDW） | 1.27 ± 0.32 | 4.695 | 6.081 | 494.6 |
| PoinTr | 1.61 ± 0.42 | 7.821 | 8.814 | 300.2 |
| 周期样条 | 1.60 ± 0.59 | 8.668 | 9.836 | 494.6 |
| ID-1024（不补全） | 1.97 ± 0.37 | 1.757 | **1.469** | 157.1 |

表 3 的体积列依据为 `results/table4_per_sample.csv`（旧文件名）与最终 2×2 归档；CD₁ 由
`code/evaluation/test_cd1.py` 生成。当前表 4—表 6 见
[`docs/RESULTS.md`](docs/RESULTS.md)。验证集结果保留在该文件的“附加验证集结果”中，不并入
表 3。

## 仓库结构

```
SaltCavern-PCC/
├── configs/            # 训练配置（BM / E2 / PoinTr 各配置、固定初始化重复）
├── code/
│   ├── datagen/        # Sansmic 批量构建、剖面健康检查、缺失合成器、数据集组装与校验
│   ├── models/         # 训练入口与自有组件（数据集/损失/校验器），运行于 AdaPoinTr 骨干之上
│   ├── baselines/      # 规则化基线（Cyl-NN / 周期样条 / IDW）、PCN、不补全 identity 基线
│   ├── evaluation/     # CD1、体积管线（单/双参考、N_slice、共同支撑）、局部表面与逐格指标
│   ├── stats/          # 配对 bootstrap / Wilcoxon、主终点与稳定性分析
│   └── figures/        # 论文图件重绘脚本
├── third_party/        # PoinTr 兼容补丁与说明（PoinTr 库本体不入库）
├── docs/               # 数据集卡片、结果表、复现对照表
├── data/  checkpoints/  predictions/   # 发布资产占位（见“数据与模型获取”）
└── results/                            # 逐样本结果
```

## 数据与模型获取

- **代码**托管于本仓库（MIT 许可证；数据、发布的权重与第三方条款见 `LICENSES.md`）。
- **数据集、导出预测与四个主实验检查点**为 GitHub Release `data-v1.0` 的资产，不入 git：`dataset_pc_v2.zip`、`predictions_v1.0.tar.gz`、`masked_main_e179.pt`、`full_region_main_e169.pt`、`pcn_main_e250.pt`、`pointr_main_e250.pt`，校验值见 `SHA256SUMS_data-v1.0.txt`，可用 `sha256sum -c` 核验。划分清单与逐样本指标留在仓库（`data/splits/`、`results/`）。
- 基准以记录坐标发布（径向已换算为米，垂向保留英尺数值），附沿垂向的仿射映射 z_m = 0.3048 z；体积类结论与该映射无关，距离类结论仅在映射后口径成立（论文 §3.1）。
- 测试数据与划分清单一并发布，以保证完整可复现。
- **1024 点输入采样**：1024 点采样索引不单独发布；ID-1024 输入可由固定主种子、腔体编号与
  保留率档位，通过公开采样代码确定性重建；样本与腔体、档位和随机种子的对应关系见
  `data/splits/samples.csv`。

  ```text
  SeedSequence(20260921, spawn_key=[num, level, 2])
  → Philox
  → permutation(8192)[:1024]
  ```

## 数据位置

解压 `dataset_pc_v2.zip` 至 `$SCC_ROOT/dataset/pc_v2/`：

```
$SCC_ROOT/dataset/pc_v2/
├── samples.csv
├── splits/{train,val,test}.txt
├── train/{partial,complete,gt_field}/
├── val/{partial,complete,gt_field}/
└── test/{partial,complete,gt_field}/
```

train/val/test 分别为 1200/150/150 对样本；`$SCC_ROOT/validate/` 由评价脚本生成，不随包发布。

## 快速开始

```bash
# 1. 环境
pip install torch numpy scipy pyyaml

# 2. AdaPoinTr 骨干（不入库）：
#    克隆 https://github.com/yuxumin/PoinTr（Apache-2.0），按 third_party/README.md 操作；
#    适配已并入 code/models/train_pilot.py（训练入口两处解包点）

# 3. 数据：解压 dataset_pc_v2.zip 至 $SCC_ROOT/dataset/pc_v2/{train,val,test}

# 4. 训练（单轮全量约 1.5 GPU 小时，RTX 4090）
python code/models/train_pilot.py --config configs/adapointr_masked.yaml

# 5. 评价：导出预测后运行指标管线
python code/evaluation/export_adapointr_test.py            # 深度模型导出
python code/evaluation/baseline_recon.py           # 规则化基线
python code/evaluation/val_volume.py      # 体积 / N_slice（验证集）
python code/evaluation/val_common_support.py      # 共同支撑（验证集）
python code/stats/common_support_val_main.py     # 主终点（测试集）
python code/stats/test_2x2_bootstrap.py          # 最终 2×2 终点（表 4）
```

多数分析脚本默认以 `/data` 为根路径；在其他环境运行时请修改各脚本顶部路径变量。脚本与论文的对照见 [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)。

## 复现说明

- 比较终点采用同腔配对设计与腔级聚类 bootstrap（10000 次，95% 百分位）及精确符号检验。最终 2×2 终点使用种子 20261114；九配置 G2/G3 行与三次验证集终点使用种子 20261103。
- 几何计算使用 float64 / 归一化坐标；全部指标以物理米制报告（z × 0.3048）。
- 自检：`python tools/check_manuscript_sync.py` 核对当前表 3—表 6 与 `results/` 的数值；
  `python tools/check_sampling_reproducibility.py` 核对 ID-1024 的确定性重建。

## 命名约定

逐样本 CSV 列名与分析变量沿用发布文件中的短方法名；论文正式名对照：

| 标记（CSV 列 / 分析代码） | 论文名 |
|---|---|
| `BM` | AdaPoinTr 掩码（盲区）监督 |
| `E2` | AdaPoinTr 全区域监督 |
| `B1` / `B2` / `B3` | Cyl-NN / 周期样条 / IDW |
| `pc_v2` | 基准数据集 |

## 引用

```bibtex
@misc{saltcavern_pcc_2026,
  title  = {Paired benchmark and decoupled geometry--volume evaluation protocol for sonar-based salt-cavern point-cloud completion},
  author = {SaltCavern-PCC authors},
  year   = {2026},
  note   = {Manuscript in preparation; code, data and weights: https://github.com/y694339607/SaltCavern-PCC/releases/tag/data-v1.0}
}
```

## 许可证

代码：MIT（见 [LICENSE](LICENSE)）。数据集、导出预测与四个发布检查点：CC BY 4.0。第三方组件（AdaPoinTr/PoinTr、PCN 重实现、Sansmic）保留各自原许可证，见 [third_party/README.md](third_party/README.md) 与 [LICENSES.md](LICENSES.md)。

## 声明

全部结论限于仿真基准与所报告的运行。统计扰动缓解但不消除仿真真值的轴对称性质；缺失机制参数未用现场声呐统计校准。
