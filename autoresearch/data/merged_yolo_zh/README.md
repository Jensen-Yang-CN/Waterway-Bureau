# merged_yolo_zh —— 人工校验 YOLO 数据集（4 类水工结构损伤）

项目原始人工标注数据集，本仓库的**唯一可信标注来源**。

## 数据概况

| 项目 | 数量 |
| --- | --- |
| 图片总数 | 301 |
| 带框（正样本） | 201 |
| 显式空标签（背景） | 100 |
| 标注框总数 | 277 |

类别框数：构件错位 60、可见冲刷裂口 97、水下冲刷破损 77、可见结构破损 43。

来源 manifest 记录 307 张，磁盘实有 301 张（缺 6 张丁坝图），2026-08-24 按 301 张完成切分。

## 目录结构

- `images/{train,val,test}/`、`labels/{train,val,test}/` —— 分组分层切分结果，211 / 45 / 45；
  同源视频（`vid_*`）整组进入同一 split，避免相邻帧泄漏；按类别分层，val/test 每类均有代表性框。
- `data.yaml` —— 训练配置（已改为相对路径，可移植到任意克隆位置）。
- `data.server.yaml`、`data_all.server.yaml` —— 原始服务器配置留档（`path` 为服务器绝对路径）。
- `label_mapping.json` —— 类别编号与中英文名对照（编号 0-3 冻结）。
- `all.txt` —— 完整图片清单（仅作查阅）。
- `reports/` —— `manifest.csv`（逐图来源与哈希）、`merge_report.json`、`split_report.json`、`split_manifest.csv`。

## 与原始版本的差异（交付裁剪）

原始数据集另有 `images/all/`、`labels/all/`「母本」目录。经逐文件校验，`images/all` 与
`train+val+test` 三个目录**逐字节完全相同**（301 个文件，约 484MB 纯重复），因此交付版删除该目录。
如需恢复，直接合并三个切分目录即可：

```bash
mkdir -p images/all labels/all
cp images/train/* images/val/* images/test/* images/all/
cp labels/train/* labels/val/* labels/test/* labels/all/
```

## 类别

| 编号 | 中文 | 英文 |
| --- | --- | --- |
| 0 | 构件错位 | misalignment |
| 1 | 可见冲刷裂口 | visible_scour_damage |
| 2 | 水下冲刷破损 | submerged_scour |
| 3 | 可见结构破损 | visible_structural_damage |

> `test` 切分为终审 holdout，调参全程禁止使用；`val` 仅 45 张 / 约 40 框，mAP 噪声水平约 ±0.02，
> 单框的误检或漏检即可造成明显抖动，解读指标时必须连同噪声水平一起看。
