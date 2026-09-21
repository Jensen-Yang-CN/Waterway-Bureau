# 水工结构损伤智能检测 —— YOLO 模型与自治训练工程

面向航道/水工建筑物巡检影像的**结构损伤目标检测**工程。使用 YOLO 系列模型识别 4 类典型病害，
并配套一套**自治超参搜索框架（autoresearch）**：由大模型驱动「提假设 → 改训练配置 → 训练 → 评测 → 裁决保留/回滚」
的闭环，在单卡上自动完成参数探索，人工只负责研究议程与终审。

---

## 1. 检测目标（4 类）

| 编号 | 中文类别 | 英文标识 | 说明 |
| --- | --- | --- | --- |
| 0 | 构件错位 | `misalignment` | 构件间相对位移、错台 |
| 1 | 可见冲刷裂口 | `visible_scour_damage` | 水上可见的冲刷裂缝与缺口 |
| 2 | 水下冲刷破损 | `submerged_scour` | 水下部位冲刷造成的破损 |
| 3 | 可见结构破损 | `visible_structural_damage` | 可见的结构性破损、剥落 |

类别编号 0-3 在全工程内**冻结**，与 `data/merged_yolo_zh/label_mapping.json` 严格一致。

---

## 2. 推荐模型与实测指标

当前推荐权重为 **`retrain_0831_3set`**（三数据集 + 背景负样本扩充版）。

```bash
runs/detect/runs/retrain_0831_3set/weights/best.pt
```

### 2.1 版本对比

| 版本 | 训练数据 | 图片数 | mAP50 | mAP50-95 | 说明 |
| --- | --- | --- | --- | --- | --- |
| **`retrain_0831_3set`** | `merged_yolo_zh` + `AllOriginal0.3_kept` + `AllOriginal_neg` | 788 | **0.909** | **0.673** | **推荐**，真实视频误报明显减少 |
| `retrain_proven0831` | `merged_yolo_zh` + `AllOriginal0.3_kept` | 589 | 0.937 | 0.710 | 伪标注修正后的两数据集版，真实误报偏多 |
| `plain_yolo_all` | `merged_yolo_zh` 全量 | 301 | 0.910 | 0.592 | 无伪标注、无负样本的对照基线 |

> ⚠️ **指标口径必读**：以上训练均为 **train = val**（刻意过拟合口径），数值反映的是**对已有数据的拟合程度**，
> **不能作为泛化能力依据**。这也是推荐版本 mAP50-95（0.673）低于两数据集版（0.710）却仍被选用的原因——
> 加入 199 张背景负样本后整体指标被"稀释"，换来的是真实视频上误报显著下降，这是预期内的权衡。

### 2.2 推荐版本分类别指标（val = train）

| 类别 | 框数 | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- |
| 构件错位 | 93 | 0.819 | 0.906 | 0.944 | 0.708 |
| 可见冲刷裂口 | 165 | 0.783 | 0.791 | 0.874 | 0.672 |
| 水下冲刷破损 | 127 | 0.750 | 0.799 | 0.861 | 0.578 |
| 可见结构破损 | 49 | 0.866 | 0.941 | 0.956 | 0.733 |
| **全部** | 786 | 0.805 | 0.859 | 0.909 | 0.673 |

**水下冲刷破损（0.578）是当前最弱类别**，样本多处于暗色/浑浊水下场景，特征可分辨性低；
**可见结构破损（49 框）是标注量最少的类别**，是后续扩标的首要方向。

---

## 3. 目录结构

```
.
├── README.md                       本文件
├── DESCRIPTION.md                  项目简介（约 300 字）
├── requirements.txt                环境依赖
├── .gitignore
└── autoresearch/                   ★ 代码与数据根目录（保持原工程相对路径）
    ├── train.py                    训练入口（薄封装，暴露全部可搜索超参）
    ├── agent.py                    自治训练主循环：提案 → 训练 → 评测 → 裁决
    ├── gate.py                     裁决门控：KEEP / REVERT 判定
    ├── evaluate.py                 独立评测脚本（按 split 分别评估）
    ├── split_data.py               分组分层切分（按视频分组，防相邻帧泄漏）
    ├── program.md                  ★ 研究议程：人写目标与红线，agent 只改 train.py
    ├── results.tsv                 权威实验日志（每轮一行：run / mAP / verdict / tag / reason）
    ├── data_combined.yaml          三数据集组合训练配置（可移植版）
    ├── 视频测试指令                 批量视频推理的操作说明
    ├── 数据准备工具
    │   ├── filter_pseudo.py        伪标注一级过滤
    │   ├── apply_second_filter.py  伪标注二级过滤
    │   ├── clean_pseudo_labels.py  伪标注清洗
    │   ├── extract_boxable.py      抽取可标注框的图/标签
    │   ├── make_negatives.py       背景负样本分层抽样
    │   ├── to5col.py               标签 6 列 → 5 列格式转换
    │   └── summarize_detect.py     检测结果汇总
    ├── data/                       ★ 数据集
    │   ├── merged_yolo_zh/         人工标注主数据集（301 张，唯一可信标注来源）
    │   ├── AllOriginal0.3_kept/    伪标注正样本扩充集（286 张）
    │   ├── AllOriginal_neg/        背景负样本集（199 张）
    │   └── README.md               各数据集说明见各自子目录
    ├── runs/detect/runs/           ★ 模型权重与训练产物
    │   ├── retrain_0831_3set/                  【推荐】三数据集 + 负样本
    │   ├── retrain_proven0831/                 两数据集 KEEP 版
    │   ├── plain_yolo_all/                     对照基线
    │   ├── pseudo_clean_retrain_3set_boxed/    伪标注清洗后数据集（237 张）
    │   ├── pseudo_clean_retrain_proven0831_boxed/  同上（302 张）
    │   ├── plain_yolo_all.zip                  基线 run 的数据打包
    │   └── 9.10目前最新的yolo模型检测结果folder_test/  最新视频帧检测结果（图 + 标签）
    └── docs/                       工程记录文档
        ├── 正式训练过程记录.md
        ├── 数据集汇总.md
        ├── yolo模型数据集汇总.docx
        ├── autoresearch托管方案.md
        ├── autoresearch运维手册.md
        ├── autoresearch新周期执行方案.md
        └── results-history/        4 类任务的历史实验日志（3 份）
```

每个 `runs/**/` 训练目录内含：`weights/best.pt`、`weights/last.pt`、`args.yaml`（完整训练参数）、
`results.csv`（逐 epoch 指标）、`results.png`、PR / P / R / F1 曲线、混淆矩阵、训练与验证批次可视化。

---

## 4. 数据集

### 4.1 组成

| 数据集 | 图片 | 带框 | 背景 | 框数 | 性质 |
| --- | --- | --- | --- | --- | --- |
| `merged_yolo_zh` | 301 | 201 | 100 | 277 | **人工标注**，唯一可信标注来源 |
| `AllOriginal0.3_kept` | 286 | 205 | 83 | 272 | 模型 conf=0.3 检测 + 人工筛选修正 |
| `AllOriginal_neg` | 199 | 0 | 199 | 0 | 空标签帧分层抽样，纯背景负样本 |

### 4.2 训练组合

| 组合 | 组成 | 总数 | 正负比 | 对应版本 |
| --- | --- | --- | --- | --- |
| 单数据集 | `merged_yolo_zh` | 301 | 2.0 : 1 | `plain_yolo_all` |
| 两数据集 | + `AllOriginal0.3_kept` | 589 | 2.2 : 1 | `retrain_proven0831` |
| 三数据集 | + `AllOriginal_neg` | 788 | 1.06 : 1 | **`retrain_0831_3set`** |

### 4.3 切分与冻结规则

- `merged_yolo_zh` 已按 **来源视频分组**、**按类别分层**完成 70/15/15 切分 → train 211 / val 45 / test 45。
  同源视频（`vid_*`）整组进入同一 split，避免相邻帧同时出现在训练与验证集中造成指标虚高。
- **`test` 切分是终审 holdout，调参全程禁止使用**；`val` 仅 45 张、约 40 框，mAP 噪声水平约 ±0.02，
  单张图的误检或漏检即可造成明显抖动。解读任何指标都要连同噪声水平一起看。
- 三数据集组合（`data_combined.yaml`）为**刻意过拟合口径**（train = val），无独立测试集。

### 4.4 数据来源链路

```
原始巡检视频
  → raw_evidence_frames（71 个视频目录，2068 帧，无标注）
  → 模型 conf=0.3 推理 → AllOriginal0.3（291 张带框 / 1777 张空标签）
  → 抽正样本 + 人工逐帧修正 → AllOriginal0.3_kept（286 张）
  → 空标签帧分层抽样（seed=0）→ AllOriginal_neg（199 张）
```

另有 `merged_yolo_zh` 为**独立的人工标注数据集**，不经过上述伪标注链路。

> ⚠️ `AllOriginal0.3_kept` 的标注由模型自动检测产生、再经人工修正，**证据等级低于纯人工标注**，
> 仍可能残留少量误标。2026-08-31 曾发现并修正「伪标注自污染」问题，详见
> `docs/autoresearch新周期执行方案.md` §12。

---

## 5. 环境安装

```bash
git clone https://github.com/Jensen-Yang-CN/Waterway-Bureau.git
cd Waterway-Bureau
pip install -r requirements.txt
```

训练环境为单卡 NVIDIA B200（约 55GB 可用显存）。锚点配置 `batch=8 / imgsz=1792` 在该显存下稳定
（实测约占 20-28GB）；显存不足时可下调 `batch`（4 或 2），精度会有小幅波动。

> 仓库中的数据文件使用 `git clone` 完整获取，无需额外下载。若克隆速度受限，可用
> `git clone --depth 1` 仅取最新版本。

---

## 6. 快速开始

所有命令均在 **`autoresearch/`** 目录下执行（脚本内的数据路径均为相对路径）。

### 6.1 评估模型

```bash
# 在 val 切分上评估推荐模型
python evaluate.py --data data/merged_yolo_zh/data.yaml \
                   --weights runs/detect/runs/retrain_0831_3set/weights/best.pt \
                   --split val

# 终审：在 test holdout 上评估（调参阶段不得执行）
python evaluate.py --data data/merged_yolo_zh/data.yaml \
                   --weights runs/detect/runs/retrain_0831_3set/weights/best.pt \
                   --split test
```

### 6.2 推理（图片 / 文件夹 / 视频）

```bash
# 单张或整个文件夹
yolo predict model=runs/detect/runs/retrain_0831_3set/weights/best.pt \
     source="data/待测图片文件夹" imgsz=1792 conf=0.3 \
     save=True save_txt=True save_conf=True \
     project=runs/infer name=folder_test

# 视频（source 为文件夹时不会递归子目录，需用 find 遍历）
yolo predict model=runs/detect/runs/retrain_0831_3set/weights/best.pt \
     source="data/待测视频.mp4" imgsz=1792 conf=0.3 save=True
```

输出：带框图片位于 `runs/infer/<name>/`，坐标与置信度位于同目录 `labels/*.txt`。
批量视频推理的完整操作见 `autoresearch/视频测试指令`。

> **推理置信度建议 `conf=0.3`**。若需要提高召回（少漏检），可降到 `0.2`，代价是误报上升——
> 实测表明召回主要由推理阶段的 `conf` 控制，**调整训练侧超参（box / cls / lr0）并不能有效提召回**。

### 6.3 重新训练

```bash
# 三数据集组合（推荐版本的口径）
python train.py --weights yolov26s.pt \
                --data data_combined.yaml \
                --name retrain_3set_repro

# 单数据集 + 独立 test 终审
python train.py --weights yolov26s.pt \
                --data data/merged_yolo_zh/data.yaml \
                --name single_repro
```

锚点配置：`epochs=250 / imgsz=1792 / batch=8 / optimizer=adamw / lr0=0.003 / seed=0 / patience=0`。
完整参数以 `runs/**/args.yaml` 为准；`train.py` 内每个参数的注释标注了它是否属于"可搜索面"。

### 6.4 启动自治训练循环（可选）

```bash
export DEEPSEEK_API_KEY=sk-xxxx
export DEEPSEEK_API_URL=https://api.deepseek.com/chat/completions

python agent.py --rounds 100 --init-weights yolov26s.pt
```

---

## 7. autoresearch 自治训练框架

### 7.1 设计要点

| 杠杆 | 做法 |
| --- | --- |
| **受限编辑面** | agent 只能修改 `train.py` 中白名单内的超参（与 ultralytics `DEFAULT_CFG` 求交集），每次**只动一个变量**、diff ≤ 20 行，且必须能在 commit message 里一句话说清假设 |
| **廉价代理预算** | 单轮训练控制在约 3.5 小时内（250 epochs / imgsz 1792 / batch 8 / cache on），使"一夜多轮"成为可能 |
| **抗 Goodhart 门控** | 主门为 mAP50-95 净增 ≥ 0.005，同时硬约束**任一类别 AP50 回撤 ≤ 0.05**，防止靠牺牲少数类刷总分 |
| **硬防重复** | 同一 (参数, 值) 组合真跑过就禁止再试；参数族连续 3 次 no-op / 重复即整族拉黑（`state.json` 持久化） |
| **热启动链** | 每轮从上一轮 KEEP 的权重续跑，KEEP 后基线前移——爬坡链而非隔离扫描 |

`program.md` 是**人**写的研究议程（目标、红线、已穷尽方向、预算约束），`agent.py` 强制执行；
`train.py` 是唯一由 agent 修改的实验面。该分工使得"自动化探索"始终被约束在人工设定的边界内。

### 7.2 单轮流水

```
① 提案：LLM 读 program.md + 历史 results.tsv，给出「单变量改动 + 一句话假设」
② 预检：no-op 检测（改动是否真的生效）、声称-实际交叉核对、硬防重复
③ 训练：python train.py --proxy --weights <当前最优> --name expNN_<简述>
④ 评测：python evaluate.py --data data/merged_yolo_zh/data.yaml --split val
⑤ 裁决：python gate.py 对比 baseline_proxy.txt → KEEP / REVERT
⑥ 收尾：KEEP → git commit + 基线前移；REVERT → git reset --hard
```

### 7.3 框架得出的结论（部分）

**有效方向**
- `hsv_s=0.3`（饱和度增强提升）：val +0.0074，test 终审 0.1157 → 0.1545，水下冲刷与结构破损均显著提升。
  这是本任务最强已知增益，低饱和的水下场景是其主要受益来源。

**已证伪 / 惰性方向（不必重复尝试）**
- 终审证伪：`weight_decay=0.001`（val +0.0099，但 test 0.1074 低于基线且构件错位类别崩溃）。
- 惰性（改了结果逐字节不变）：`cos_lr=True`、`close_mosaic∈{5,15}`、`lrf=0.005`、`weight_decay=0.0015`。
- 全灭方向：`degrees`、`perspective`、`scale↓`、`translate`、`mixup`、`fliplr` 各档、
  `flipud`、`box`、`dfl`、`cls=1.0`、`momentum`、`mosaic`、`hsv_h`、`lr0∈{0.005,0.02,0.03}`。
- 死参数（物理上不接线）：`dropout`（检测头不接线）、`label_smoothing`（ultralytics 8.4 已弃用）。

**方法论教训**
- 小数据集（train 211 张 / 277 框）上，`val` 噪声约 ±0.02，**净增 < 0.005 一律视为噪声**，
  不得表述为"显著提升"；晋升必须通过 `test` 终审。
- 热启动链会混入"多训若干轮的白送增益"，因此只看净增、不看绝对值。
- 推理阶段降 `conf` 比调整训练超参更能有效提高召回。

完整实验明细见 `docs/正式训练过程记录.md` 与 `docs/autoresearch新周期执行方案.md`，
工程实操与踩坑修复见 `docs/autoresearch运维手册.md`。

---

## 8. 交付裁剪说明

本仓库为交付版本，对原始工作目录做了如下裁剪。**所有被剔除的文件均为已被取代、重复或与当前任务无关的产物**，
原始工作目录中的文件未做任何修改。

### 8.1 已删除的冗余数据

| 项目 | 大小 | 原因 |
| --- | --- | --- |
| `merged_yolo_zh/images/all/`、`labels/all/` | 约 484MB | 经逐文件 MD5 校验，与 `train+val+test` 三个目录**逐字节完全相同**，纯重复副本。训练配置已改为直接并列三个切分目录，图片集合完全等价 |

### 8.2 未上传的过时文件

| 项目 | 原因 |
| --- | --- |
| `data/proxy/`、`proxy.yaml`、`proxy.py` | **上一代任务的遗留**。旧议程为「三峡 5 类」（`vest` / `no_vest` / `helmet` / `no_helmet` / `fire`），该议程已于 2026-08-24 整体作废，与当前 4 类结构损伤任务无关 |
| `8.14早上的results_V1.tsv`、`8.14下午的results_V2.tsv`、`8.17早上采用SGD后的results_V3.tsv`、`8.17下午修改后的得到的results_V4.tsv`、`8.17晚上用yolov8l始终作为基线results.tsv`、`有问题的results.tsv` | 均为**旧 5 类任务**的实验日志（指标涉及 `fire` / `helmet` 等类别，且阈值口径为旧任务重定标前的 0.001 / 0.002），对当前任务无参考价值 |
| `runs/detect/runs/detect_1792第一次部署/`、`detect_1792第二次训练_采用AdamW并更改训练参数/` | 共约 **2.6GB**，为已被后续版本取代的超参搜索中间轮次（含 90+ 个 `expNN` 训练产物）。其中的有效结论已提炼进 `program.md` §6 与 `docs/` |
| `（没有进行增强效果之前的）train.py` | 被现行 `train.py`（v7.6 干净配方）取代的旧版本 |
| `yolo26n.pt` | 旧任务时代的官方预训练权重。当前管线统一以 `yolov26s.pt` 为初始权重（可由 ultralytics 自动下载） |
| `测试指令.txt` | 内容为一次性上传校验指令，其中记录的文件指纹（`68e99522813706ff`）与现行 `train.py` 已不匹配，属失效指令 |
| `_check_defaults.py`、`_chk.py`、`_clear_fp.py`、`_verify_files.py` | 一次性调试脚本，内含本机绝对路径（`D:\CodeBase\...`、`D:\Dataset\...`）与已被移除的 `proposals/` 目录引用，在其它环境无法运行 |
| `.claude/code_trim_backup_20260818/*.orig` | 2026-08-18 的代码裁剪备份，已被后续 4 类任务的版本全面取代 |
| `__pycache__/`、`*.cache`、`autoresearch.log`、`state.json`、`current_best.txt`、`baseline_proxy.txt`、`proposals/` | 运行期中间产物与本地状态文件，不具备跨环境价值 |

### 8.3 与原始版本的差异（需注意）

1. **数据配置路径改为可移植**：原始 `data.yaml` / `data_all.yaml` / `data_combined.yaml` 中的
   `path` 为服务器绝对路径（`/root/kube-user/...`）。交付版**故意省略 `path` 字段**，
   由 ultralytics 以「yaml 文件所在目录」为根解析，克隆到任意路径均可直接使用。
   原始服务器版留档为同目录下的 `data.server.yaml` / `data_all.server.yaml`。
2. **`images/all` 已删除**（见 8.1），相关配置已改写为并列三个切分目录。
3. 部分数据准备脚本（`to5col.py`、`make_negatives.py`、`_clear_fp.py` 等）内含原始工作机的
   绝对路径（`D:\Dataset\...`），**作为处理流程留档保留**，直接运行前需修改路径。
   数据本身已按最终形态入库，一般无需重跑这些脚本。

---

## 9. 已知限制

1. **数据规模小**：主数据集仅 301 张、277 个标注框；`可见结构破损` 仅 49 框（训练用），
   是当前最明显的短板，模型对该类的新形态泛化能力有限。
2. **验证口径偏乐观**：现有全部版本均为 train = val 的过拟合口径，
   表中 mAP 反映拟合程度而非泛化能力。真正的泛化能力需以 `test` holdout（45 张）为准，
   而该规模下单次评估的噪声约 ±0.02，仍不足以支撑精细结论。
3. **水下场景最弱**：`水下冲刷破损` mAP50-95 仅 0.578，暗色/浑浊水下影像的可分辨性差是主因。
4. **伪标注数据的固有风险**：两/三数据集组合中，`AllOriginal0.3_kept` 与 `AllOriginal_neg`
   均源自模型自动检测链路，存在系统性偏差与残留误标的可能，其证据等级低于人工标注。
5. **类别语义边界**：`可见冲刷裂口` 与 `水下冲刷破损` 存在视觉相似样本，混淆矩阵显示二者互混，
   标注边界的一致性仍有提升空间。

---

## 10. 文档索引

| 文档 | 内容 |
| --- | --- |
| `autoresearch/docs/正式训练过程记录.md` | 正式训练的完整过程记录，含 50 轮明细表与关键分析 |
| `autoresearch/docs/数据集汇总.md` | 数据集的组成、规模、类别分布与切分说明 |
| `autoresearch/docs/yolo模型数据集汇总.docx` | 数据集汇总（Word 版，便于汇报） |
| `autoresearch/docs/autoresearch托管方案.md` | 自治训练框架的设计方案与三个设计杠杆 |
| `autoresearch/docs/autoresearch运维手册.md` | 工程实操手册：环境、流水、常用指令、踩坑修复 |
| `autoresearch/docs/autoresearch新周期执行方案.md` | 4 类任务切换后的执行方案、伪标注流水线、伪标注污染问题与修正 |
| `autoresearch/docs/results-history/` | 4 类任务的历史实验日志（每轮一行，权威日志） |
| `autoresearch/program.md` | 研究议程（人工维护）：目标、红线、已穷尽方向、预算约束 |

---

## 11. 数据合规提示

本仓库包含的巡检影像与标注数据来源于实际水工/航道建筑物巡检工作。
**在对外分发或公开发布前，请先与数据提供方确认影像的公开范围与脱敏要求。**
代码部分可自由用于学习与研究。
