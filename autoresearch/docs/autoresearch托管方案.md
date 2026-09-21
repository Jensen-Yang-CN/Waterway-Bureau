# 用 autoresearch 模式托管 YOLO 训练 —— 设计方案

> 日期：2026-08-12　定位：把 Karpathy 的 [autoresearch](https://github.com/karpathy/autoresearch) 自治研究循环，套到本仓库的 YOLO 检测模型（5 类：vest / no_vest / helmet / no_helmet / fire）训练上。
> 目标读者：算法实习生 + 接手人。本文是"设计说明书"，配套落地文件见第 3 节表格。

---

## 0. 一句话

**让一个 AI agent 整晚自动跑上百次小规模训练实验，每次只改一个超参，用统一的指标裁决"留下还是回退"，最后把胜出的改进晋升到全量数据复验**——你早上起来挑结果，而不是自己熬夜试参。

---

## 1. autoresearch 是什么：三个设计杠杆

它 ~630 行代码，核心不是代码而是三条规则：

1. **固定时间预算**（5 分钟/次）——所有实验直接可比，一晚能跑 ~100 次；
2. **单一指标**（GPT 用 val_bpb，低更好）——指标跟 tokenizer 无关，agent 无法刷分；
3. **只有一个文件可改**（train.py）+ **git 保留/回退**——分支是单调改进的"正确历史"，`results.tsv` 记录所有失败尝试。

关键哲学：**人在 Markdown 里编程研究议程（program.md），agent 在代码里做实验**。

---

## 2. 适配到 YOLO 的三个硬决策

### 2.1 预算：满血训练 1.6h ≫ 5 分钟 → 代理（proxy）机制

这是最大的坎。V3 全量训练 1.66h/次，一晚只够 4 次，循环直接废掉。
解法：**`train.py --proxy`**——从全量数据按类别均衡抽一个小代理集（train ~1024 张 / val ~256 张），epochs 缩到 12、imgsz 降到 416、batch 加大，单轮落在 ~5 分钟。

- agent 只在 **proxy 上快速试错**；
- **top-3 胜出者晋升**到全量数据跑满 1.6h 复验，人确认后落盘。

> proxy 小 → 信号噪 → 所以晋升是必须的最后一道闸，不可省。

### 2.2 指标：mAP50-95 做主门 + 每类 AP50 下限（anti-Goodhart）

val_bpb 的 YOLO 对应物是 **mAP50-95**（对置信度积分，阈值无关，agent 没法靠调阈值刷分）。
但你的任务是 5 类，且 `fire`/`no_vest` 是少数类（fire 只占 22881 框的 8%）——只盯整体 mAP 会让 agent 牺牲掉少数类。

门控规则（与 `gate.py`、`program.md` 完全一致）：

```text
KEEP 当且仅当：
  ① mAP50-95 净增 ≥ 0.001（2026.8.17 由 0.002 放宽，人类决定，见运维手册 §10.7）
  ② 任一类的 AP50 回撤 ≤ 0.03（保护 fire / no_vest；由 0.02 放宽）
  ③ diff ≤ 20 行（简单性裁决：微小收益 + hacky 复杂度 → 否决）
否则 REVERT。
```

### 2.3 编辑面：train.py 是薄包装，必须暴露超参

autoresearch 的威力来自"整个模型 630 行全在 context 里随便改"。你的 train.py 只是参数转发器，模型本体在 ultralytics 里。
所以 **train.py 已扩展**：optimizer / lr0 / lrf / momentum / weight_decay / box·cls·dfl 损失权重 / hsv / degrees / scale / fliplr / mosaic / mixup / dropout / label_smoothing 等全部透传成命令行参数（默认 `None` = 交给 ultralytics，**旧命令完全兼容**）。

agent 的"实验面"= 这些参数 + `--proxy`；`data.yaml` 的类别编号冻结。

---

## 3. 文件布局

| 文件 | 职责 | 谁可改 | 类比 |
|---|---|---|---|
| `autoresearch托管方案.md` | 本文，设计说明书 | 人 | - |
| `program.md` | agent 的研究议程 + 硬约束（喂给 agent.py） | 人 | program.md |
| `train.py` | **唯一的实验面**：代理模式 + 超参透传 | agent | train.py |
| `gate.py` | 读 eval_metrics.txt → 裁决 keep/revert → 追加 results.tsv | 只读 | 门控裁判 |
| `proxy.py` | 从全量 two 生成类别均衡的代理集 + proxy.yaml | 只读 | prepare.py |
| `evaluate.py` | 评测并留档 eval_metrics.txt（已有） | 只读 | 评估器 |

> 原则：**agent 只能改 train.py 和 program.md**；数据划分、评测口径、类别编号全部冻结。

---

## 4. 一次实验的完整流水（agent 每轮执行）

```bash
# ① 只改一个变量，diff ≤ 20 行，能一句话说清理由
# ② 代理训练（5 分钟级；--weights 固定为当前最优，除非本实验主题就是换基线）
python train.py --proxy --weights <当前最优/best.pt> --name exp01_hsv_tune --hsv_h 0.015

# ③ 代理评估（conf=0.001 出完整 AP 曲线）
python evaluate.py --data data/proxy/proxy.yaml \
    --weights runs/detect/exp01_hsv_tune/weights/best.pt \
    --split val --name exp01_hsv_tune_proxy_eval

# ④ 裁决：对比 baseline，输出 KEEP/REVERT，记入 results.tsv
python gate.py --metrics runs/detect/exp01_hsv_tune_proxy_eval/eval_metrics.txt \
    --baseline baseline_proxy.txt --diff-lines 6

# ⑤ 按裁决收尾
#   KEEP    → git add train.py; git commit；cp eval_metrics.txt 为新的 baseline_proxy.txt（--save-baseline 自动做）
#   REVERT  → git reset --hard（train.py 回到上一个 KEEP）
```

---

## 5. 一晚上的运转节奏

```text
晚上：agent 循环上面的流水 × ~100 次（results.tsv 全量记录，git 分支单调改进）
   ↓ 次日
top-3 晋升 → 全量 1.6h 复验 → holdout test 终审 → 人拍板落盘
```

---

## 6. 前置准备（在服务器上做一次，~15 分钟）

```bash
# ① git 初始化（keep/revert 的前提）
cd ~/kube-user/CodeBase_YangJunjie/helmet_detection
git init && git add -A && git commit -m "baseline: V1/V2/V3 + FiveClassesV4 + 托管脚本"

# ② 修 runs_dir，消除 results 嵌套路径坑（runs/detect/runs/detect/...）
yolo settings runs_dir=runs

# ③ 同步本文件 + 脚本到服务器（本地已生成，scp/rsync 上传即可）

# ④ 生成代理数据（一次性）
python proxy.py   # 默认 train 1024 / val 256，输出 data/proxy/

# ⑤ 建立 baseline：跑一次未改动的 --proxy 实验并留档
python train.py --proxy --weights runs/detect/runs/detect/FiveClassesV4/weights/best.pt --name baseline_proxy
python evaluate.py --data data/proxy/proxy.yaml \
    --weights runs/detect/baseline_proxy/weights/best.pt --split val --name baseline_proxy_eval
python gate.py --metrics runs/detect/baseline_proxy_eval/eval_metrics.txt --save-baseline baseline_proxy.txt
# ⑥ 把 baseline 权重/baseline_proxy.txt 提交为 git 初始状态，然后启动循环
```

### 补一个前置：holdout test 集（必须）

`two` 数据集**没有 test 集**。100 次实验反复看同一份 proxy val 必然过拟合 val。
做法二选一：
- 从 `two/val` 里割固定 10~15% 做 holdout（冻结，循环永不见它，只给晋升终审用）；
- 或去服务器原始位置把 test 集拉回来。

> 已落地：用 `holdout.py` 从 val 割出固定 test 集（详见汇报第 10.4 节，test 162 张已就绪）。

---

## 7. 风险与缓解

| 风险 | 缓解 |
|---|---|
| proxy 上赢、全量上输（代理保真度） | 强制晋升复验，代理指标只用于排序 |
| 反复看同一份 proxy val → val 过拟合 | 固定 + 轮换 seed 的 proxy val；最终以 holdout 终审 |
| agent 刷分（减图减轮次"提速"） | 预算固定 + results.tsv 要求标注成本；改成本类实验单独标记 |
| 少数类（fire）被牺牲 | 门控 ② 每类 AP50 下限 |
| 微收益 + 脏代码 | 门控 ③ 简单性裁决 |
| 环境坑（NFS 慢、嵌套路径） | 前置已修 runs_dir + --cache |

## 8. 预期管理

autoresearch 本质是**超参/局部搜索**，不是"重大科研发现"——它把"mosaic 要不要关""fire 要不要加权"这类一念之差的实验，变成一晚上 100 次的系统遍历。对本项目（5 类、类不均衡、有部署成本约束）收益直接。

## 9. 下一步（未决）

1. holdout test 集怎么割（等你定）；
2. 循环跑起来用哪个 agent 载体（agent.py 直调 DeepSeek API，读取 `program.md`，只放开 train.py 写权限）；
3. top-3 晋升后谁来跑全量（可人肉，也可后续自动化）。
