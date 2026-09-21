# 研究议程：4 类结构损伤检测模型（构件错位 / 可见冲刷裂口 / 水下冲刷破损 / 可见结构破损）

> 这份文件是给自治研究 agent（Claude Code）看的研究纲领。**人类改这里，agent 改 train.py**。
> 配套设计说明见 `autoresearch托管方案.md`，裁决规则由 `gate.py` 强制执行。
> **v7（2026-08-24）任务切换**：旧议程"三峡 5 类（vest/no_vest/helmet/no_helmet/fire）"整体作废；
> 本 run 数据集 = `data/merged_yolo_zh`（4 类结构损伤，301 张，已按视频分组切分 train/val/test）。
> 旧任务的"已穷尽清单 / 历史 mAP / 晋升候选"全部失效，不要引用任何旧数字。

---

## 1. 目标

在单个 GPU 上，通过自主实验让 **merged_yolo_zh 训练切分（train: 211 张）上的 mAP50-95 单调提升**，
同时守住每个类的 AP50 下限。最终把 top-3 改进重训（train+val）后过 **test 切分（45 张，全程 holdout）终审**。

- 数据基本盘：301 张 = train 211 / val 45 / test 45；框 277（构件错位 60 / 可见冲刷裂口 97 /
  水下冲刷破损 77 / 可见结构破损 43）；背景图 100 张（含负样本，val/test 各 15）。
- 类别编号 0-3 冻结（与 label_mapping.json 一致）；test 切分**只用于终审**，循环全程禁止碰它。

## 2. 文件权限（只读 vs 可改）——绝对红线

| 文件 | 权限 |
| --- | --- |
| `train.py` | ✅ 唯一可改的实验面 |
| 本文件 `program.md` | ✅ 可改（改前先说清理由） |
| `split_data.py` / `gate.py` / `evaluate.py` | ❌ 只读 |
| `data/merged_yolo_zh/data.yaml`（类别编号） / 各切分目录 | ❌ 冻结，不许动 |
| ultralytics 源码 | ❌ 禁止 |

违反任一条 → 本轮直接作废。

## 3. 单次实验协议（每轮严格照做）

1. **只改一个变量**，diff ≤ 20 行，能一句话说清理由（写进 commit message）。
   ⚠️ 改超参必须真的改到 argparse 里该参数的 default 行（如 `default=None` → `default=0.005`）；
   只改注释 / 文档字符串 / 空白 = 无效改动（训练指标会与上轮逐字节相同），本轮作废。
   ⚠️ **只调 agent.py 喂给你的"合法参数"（与 ultralytics DEFAULT_CFG 求交集的白名单）里的参数**；
   严禁新增 argparse 参数（ultralytics 不认，历史 exp62 --fl_gamma 已炸过）。
   ⚠️ **假设与代码必须一致**：hypothesis 写什么，train.py 就必须真的改什么。agent.py 会在 apply 前
   做 no-op 预检 + 声称-实际交叉核对，改不到任何生效参数、或声称与实际零交集 → 直接拦下记 ERROR。
   ⚠️ **只动目标参数那一行**：别顺手删 docstring、删 `# ----` 注释、挪 import——格式化噪音会把
   diff 撑过 20 行直接 ERROR（exp05/exp06 各 90+ 行就是这种死法）。
2. 训练（预算 ~10 分钟；命令由 agent.py 自动拼装，这里只标注关键参数）：
   ```bash
   python train.py --proxy --weights <当前最优/best.pt> --name expNN_<简述>
   ```
   ⚠️ `--weights` 由 agent.py 每轮 CLI 强传（热启动链 = current_best.txt），CLI 优先级高于
   train.py 里的 default——你在 default 里改 weights 永远被覆盖、本轮即 no-op。**不要**以
   "换基线/换模型规格"为实验主题（换初始权重实验由 operator 的 `--init-weights` 接管）。
   `runs/detect/runs/detect/<name>/...` 的**双前缀是服务器正确布局**（project/name 两层叠加），
   别当 bug 去改路径。
3. 评估（agent.py 自动执行）：`evaluate.py --data data/merged_yolo_zh/data.yaml --split val`，
   评测用 val 切分（45 张）；evaluate.py 的 --imgsz 默认 640 与训练一致。
4. 裁决：`gate.py` 对比 `baseline_proxy.txt`（见 §5），输出 KEEP/REVERT。
5. 收尾：
   - **KEEP** → `git add train.py && git commit`；gate 已更新 `baseline_proxy.txt`，current_best.txt
     指向本轮权重 → **下一轮自动从本轮模型续跑（热启动链）**；
   - **REVERT** → `git reset --hard`，train.py 回到上一个 KEEP。

## 4. 预算约束

- 单轮训练**必须 ≤ ~3.5 小时**（v7.5 锚点：**250 epochs / imgsz 1792 / batch 8** / patience 10 / cache on，
  由 train.py `--proxy` 收紧；baseline 建链显式 250 epochs 与轮次同价——链头必须训透）。
  ⚠️ batch 8 ≈ 20-28GB（B200 55GB 可用内稳）；共享卡紧张时传 `--batch 4/2`。
  每轮 2-3.5 小时，**一轮 20 轮 ≈ 2-3 天**——**不要再加分辨率/加轮次**，想提速先问 operator。
- **不许**通过减图、减轮次、减分辨率来"刷时间"掩盖收益。若实验主题确实是"降本提速"，单独标注，
  且必须同时报告精度代价。
- **优化器族别换（本 run 与任何历史链混续都会破坏优化器动量状态）**：当前锚点 = **adamw（带教指定
  2026-08-25）**，`--optimizer` 的 default 动都别动。✅ 显式 optimizer=adamw 下 **lr0 / momentum(=beta1)
  / lrf / warmup_* 全部真实生效**——auto 时代"改参数全无效"的病根是 auto 分支硬覆盖 lr0/momentum，
  显式指定后不存在；dropout 仍是死参数（检测头不接线，与优化器无关）。
  AdamW 内部参数（lr0 / momentum(=beta1) / weight_decay / warmup_*）是本链真实实验面，可扫。
- 每次训练用 `--cache`（proxy 已默认开；数据里有多张 24MP+ 大图，RAM 缓存值得）。

## 5. 门控规则（与 gate.py 一致，agent 不得自行放宽）

```
KEEP 当且仅当：
  ① mAP50-95 净增 ≥ 0.005    ← v7 小数据集重定标（旧 0.001 是 256 张代理 val 时代的阈值）
  ② 任一类的 AP50 回撤 ≤ 0.05
  ③ diff ≤ 20 行
否则 REVERT。
```

⚠️ **val 只有 45 张 / ~40 框，噪声水平 ±0.02**：单张框的误检/漏检即可抖动 mAP50-95、
单框波动即可抖动少数类（可见结构破损在 val 只有 6 框）AP50。
- 净增 **< 0.005 一律视为噪声**，哪怕数字好看也别在 tag 里吹成"显著提升"；
- 净增 ≥ 0.005 才值得写进结论，且**晋升必须过 test 终审**（§8），test 是唯一可信的尺子；
- 看到"逐字节等于基线/上轮" = 改动没生效（no-op），立刻换方向，别再试；
- 只看 `eval_metrics.txt` 里的数字，不许"感觉"；改动必须能一句话说清原理。

## 6. 研究议程（本 run = 热启动链；旧清单全部作废，按新任务从零开始）

> 本 run 由 operator 以 `python agent.py --rounds 100 --init-weights yolov26s.pt` 启动（不加 `--sweep`）；
> **v7.3（2026-08-25）口径变更**：初始权重 = **yolov26s.pt**（带教同集拟合诊断同款）、
> 分辨率 **1792**（带教 1280 之上再探上限，与其结果对比时注意分辨率不同、只比趋势）。
> **每轮从 current_best.txt（上一个 KEEP）续跑；KEEP 后 baseline_proxy.txt 前移**——这是"爬坡链"，
> 与你之前看到的 v5/v6 隔离扫描（固定 init、基线冻结）不同：本 run 每轮对比的是**上一个 KEEP**。
> 初始权重 = yolov26s.pt（官方预训练）→ ensure_baseline 用默认配置训 120 epochs 建链头，
> 之后每轮从链头/KEEP 模型起跑。**注意机制代价**：热启动链里"多训 50 轮的白送增益"会混进配置效应
> （运维手册 §4.4），所以：① 净增 < 0.005 别当事；② 一次只动一个参数；③ 晋升必须 test 终审。
> 每轮的 mAP50-95 数值会随基线前移而走高，**别把绝对值当能力**，只看净增。

**本任务的基础事实（和旧任务完全不同，别套旧经验）**：

- 数据极小（train 211 张 / 277 框），模型从 COCO 预训练起跑 → 收敛快，**大改增强/大改学习率
  更容易直接崩**；
- 类别不平衡：可见结构破损仅 43 框（且几乎都在旧 sample_* 照片里）；水下冲刷破损多在暗色/水下
  图像；构件错位最常见于连续帧视频（同 vid 帧已整组隔离，不要打乱数据路径）；
- 图片分辨率混杂（1920×1080 为主，另有 34 张 24MP、8 张 42MP）——大图的信息量≠小图，别依据
  单张图调东西。

**改动前必查 ultralytics 默认值**：把参数改成【当前基线里的值】= 铁 no-op（agent.py 会点名拦截）。
⚠️ **v7.5 起当前 train.py 默认值 = 带教"保守增强"配方（不是 ultralytics 默认！）**：
optimizer=adamw、lr0=0.001、hsv_h=0.01、hsv_s=0.25、hsv_v=0.20、scale=0.10、translate=0.03、
fliplr=0.5、degrees=0.0、perspective=0.0、mosaic=0.0、mixup=0.0、erasing=0.0、epochs=250、imgsz=1792、batch=8。
**"改回 ultralytics 默认值"（如 hsv_s=0.7 / mosaic=1.0 / lr0=0.01）现在是真实改动，是合法实验**
（但别声称"恢复默认就好"——它是假设，必须测）。ultralytics 原始默认值清单（参考）：
lr0=0.01、lrf=0.01、momentum=0.937、weight_decay=0.0005、warmup_epochs=3.0、
warmup_momentum=0.8、warmup_bias_lr=0.1、cos_lr=False、box=7.5、cls=0.5、dfl=1.5、dropout=0.0、
hsv_h=0.015、hsv_s=0.7、hsv_v=0.4、degrees=0.0、translate=0.1、scale=0.5、shear=0.0、
perspective=0.0、flipud=0.0、fliplr=0.5、mosaic=1.0、mixup=0.0、close_mosaic=10、erasing=0.4、patience=100。

**⚠️ 重写 train.py 时严禁"补全/臆造"默认值（v7 血的教训，2026-08-25）**：
模型重生成整个 train.py 时把 `warmup_epochs` 的 `default=None` 擅自"补全"成了 `6.0`，
导致**整晚 50 轮实验全部在 warmup=6.0 下运行**（ultralytics 默认是 3.0，基线是 3.0 训练的）——
每轮结果都混入了这个无声明改动。**规则**：除你要改的那一行外，其余所有 `default=` 必须与
当前文件**逐字一致**；agent 已加硬拦截：**实际生效改动 ≠ 恰好 1 个参数 → 本轮直接作废**。
宁可写 `default=None`（= 交给 ultralytics），也不要写"你认为的默认值"。

**跨任务的死参数 / 勿动（物理知识，不论任务都成立）**：

- `dropout`：检测模型 head 不接线，改了等于没改（v6/v7 轮次与基线**逐字节全等**，别碰）；
- `label_smoothing`：ultralytics 8.4.115 已弃用，收下打警告后丢弃（死参数）；
- `copy_paste` / `erasing` 类模型结构没接的参数：别碰；
- `--weights` / `--optimizer(default 保持 None)` / 预算锚点 / `--seed=0`（确定性，no-op 可识别）
  / `--device` / `--project` / `--data`（proxy 靠它切数据）——全在"勿动"清单，agent.py 提示词
  有完整合法参数表，只动表里的。

**v7 首轮实测结论（本任务专属，直接引用，别重复烧 GPU）**：

- ✅ **真实有效**：`hsv_s=0.3`（v7 exp09 KEEP，val +0.0074 且 **test 终审 0.1157→0.1545**，
  水下+0.143/结构+0.107 显著提升）——低饱和场景方向是本任务最强已知增益，**优先复测/组合**；
- ⚠️ **终审证伪**：`weight_decay=0.001`（v7 exp07 val +0.0099 但 test 0.1074 低于基线 0.1157，
  且构件错位崩）——**wd 方向关闭**；`weight_decay=0.0015` 与默认逐字节相同（惰性）；
- ❌ **惰性（改了结果逐字节不变，别试）**：`cos_lr=True`、`close_mosaic∈{5,15}`、`lrf=0.005`、
  `weight_decay=0.0015`（v7 五胞胎 0.0965 证据）；`warmup_epochs` 留意：3.0=默认、6.0 是污染源
  （只有 2.0/3.0 真改过，效果 REVERT）；
- ❌ **全灭方向（别再试相邻值）**：`degrees`、`perspective`、`scale↓`∈{0.2,0.3,0.4}、
  `translate` 双向、`mixup`∈{0.1,0.05}、`fliplr`∈{0,0.2,0.3,0.7}、`flipud`、`box`∈{5,10}、
  `dfl`∈{1.0,2.0}、`cls=1.0`、`warmup_bias_lr`、`warmup_momentum`、`momentum`、`mosaic=0.5/0.8`、
  `hsv_h`、`hsv_v→0.2/0.1`、`lr0`∈{0.005,0.02,0.03}、`lrf=0.005`——**以上全部 REVERT，别原样重试**；
- ✅ **擦线保留（+0.0026 上下、无类别崩）**：`mosaic=0.8`、`lrf=0.05`——若想深入，建议做
  **组合**（如 hsv_s=0.3 + mosaic=0.8），单参数擦线不值得单独跑。

**建议实验顺序（新任务，无历史包袱，一次一个）**：

1. **基础面（先建立"什么参数在这个数据上有用"的感知，高价值）**：
   - sgd 内部：`lr0`（0.005~0.02 各方向）、`momentum`、`weight_decay`（0.0005 附近两侧）；
   - 损失权重：`box` / `cls` / `dfl`（注意 cls 主要管 4 类区分，调大易压少数类）；
2. **增强面（本数据增广取舍，注意小数据+视频帧场景）**：`translate` / `scale` / `degrees` /
   `perspective`（小值起手）、`fliplr` / `flipud`、`hsv_s`（水下/水下冲刷是低饱和场景，但别把
   饱和增强拉到害了"水下冲刷破损"这类靠颜色定义的少数类）、`mosaic` / `mixup` / `close_mosaic`；
3. **收尾**：把提升最多的 2-3 个参数**逐个**在链上复核一次（新基线重测，防 warm-start 假象），
   然后停下等 operator 做 test 终审——**不要无脑跑满 50 轮**，连续多个参数重复 REVERT 就换方向。

**硬防重复（agent.py 自动拦截）**：同一 (参数, 值) 组合本轮已真跑过（KEEP/REVERT）就禁止再试——
重复提案会被拦下记 ERROR、不烧 GPU。参数族 ≥3 次 no-op/重复拦截会被整族拉黑（state.json 持久化）。

## 7. 终止条件（agent.py 硬执行，到点必停）

- **一轮预算耗尽（`--rounds N` 跑完）**。
- 连续 N 轮无一 KEEP 的早停**默认禁用**（`--no-keep-limit` 默认 None）；想启用，启动时显式传 `--no-keep-limit N`。

触发后 agent.py 自动收尾：生成 `summary.md`（统计 + top-3 + 晋升建议），并在 `state.json` 记终止；
下次重开前按运维手册 §4.2 删 state.json。

## 8. 纪律

- 一次一变量；commit message = 假设一句话。
- 不折腾评测口径、不重割数据、不改类别编号；**test 切分任何轮次都不许评测**（终审专用）。
- 收益微小的 hacky 改动（魔数、特判分支）主动放弃——简洁优先。
- 每轮结束后 `results.tsv` 是权威日志，回顾只看它。
- 晋升流程（operator 执行）：top-3 配置 → 用 train+val **重新训练**（`train.py --proxy` 去掉、
  或直接 `--epochs 200` 全量训）→ `evaluate.py --split test` 终审 → 人拍板落盘。
