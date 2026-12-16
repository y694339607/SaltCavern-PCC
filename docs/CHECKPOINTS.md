# Checkpoints and release assets · 检查点与发布资产

> Bilingual document: English first, Chinese below. · 中英双语：上为英文，下为中文。

## English

### Released weights (GitHub Release `data-v1.0`)

| File | Arm | Selected epoch |
|---|---|---|
| `masked_main_e179.pt` | AdaPoinTr, blind-zone masked supervision | 179 |
| `full_region_main_e169.pt` | AdaPoinTr, full-region supervision | 169 |
| `pcn_main_e250.pt` | PCN | 243 |
| `pointr_main_e250.pt` | PoinTr | 250 |

A SHA-256 list accompanies the four assets; verify a download with
`sha256sum -c SHA256SUMS_checkpoints.txt`.

### Reading the file names

File names are release asset identifiers; the selected epoch for each asset is listed in the table. For `pcn_main_e250.pt`, `e250` denotes the 250-epoch training budget, while the released file contains the checkpoint selected at epoch 243. `pcn_main_last.pt` is not released.

### Not released as weights

- The validation runs behind current Table 6, the initialization stratum and the negative
  controls (additional analyses, not current tables) were run, but only their per-sample
  metrics are released (`results/three_run_endpoint.csv`,
  `results/val_main_per_sample.csv`, `results/val_order1_per_sample.csv`,
  `results/val_order2_per_sample.csv`, `results/repeats_per_sample.csv`,
  `results/init_repeats_per_sample.csv`, `results/negative_control_init_per_sample.csv`).
- The blind-window width ablations (window 30 m and 100 m) and one seed-reproduction run were also
  carried out; no row of the manuscript reports them and their weights are not published.

Weights and clouds of all of the above are available from the authors on request.

### Loading a checkpoint

```python
import torch
ck = torch.load("masked_main_e179.pt", map_location="cuda", weights_only=False)
state = ck["model"] if "model" in ck else ck
```

Training recipes: `configs/adapointr_masked.yaml` (`band_mask: true`) and
`configs/adapointr_full_fixedinit.yaml` (`band_mask: false`). Entry point: `code/models/train_pilot.py`.
Re-export: `code/evaluation/export_adapointr_test.py` (test) or
`code/evaluation/export_adapointr_validation.py` (validation).

---

## 中文

### 已发布的权重（GitHub Release `data-v1.0`）

| 文件 | 方法 | 被选中检查点的轮次 |
|---|---|---|
| `masked_main_e179.pt` | AdaPoinTr，盲区掩码监督 | 179 |
| `full_region_main_e169.pt` | AdaPoinTr，全区域监督 | 169 |
| `pcn_main_e250.pt` | PCN | 243 |
| `pointr_main_e250.pt` | PoinTr | 250 |

四份资产附一份 SHA-256 清单，下载后用 `sha256sum -c SHA256SUMS_checkpoints.txt` 核验。

### 文件名的读法

文件名为发布资产标识，各资产被选中的轮次见表格。对于 `pcn_main_e250.pt`，`e250` 表示 250 轮训练预算，发布文件包含的是第 243 轮被选中的检查点；`pcn_main_last.pt` 未发布。

### 未以权重形式发布

- 当前表 6 背后的三次验证集运行、初始化维度与阴性对照（附加分析，不属于当前表格）均已运行，
  但只发布**逐样本指标**：`results/three_run_endpoint.csv`、
  `results/val_main_per_sample.csv`、`results/val_order1_per_sample.csv`、
  `results/val_order2_per_sample.csv`、`results/repeats_per_sample.csv`、
  `results/init_repeats_per_sample.csv`、`results/negative_control_init_per_sample.csv`。
- 盲窗宽度消融（窗宽 30 m 与 100 m）与一次种子复现运行也已执行；论文没有任何一行报告它们，
  其权重不发布。

以上各项的权重与点云均可向作者索取。

### 加载检查点

```python
import torch
ck = torch.load("masked_main_e179.pt", map_location="cuda", weights_only=False)
state = ck["model"] if "model" in ck else ck
```

训练配置：`configs/adapointr_masked.yaml`（`band_mask: true`）与 `configs/adapointr_full_fixedinit.yaml`
（`band_mask: false`）。入口：`code/models/train_pilot.py`。重新导出：
`code/evaluation/export_adapointr_test.py`（测试集）或
`code/evaluation/export_adapointr_validation.py`（验证集）。
