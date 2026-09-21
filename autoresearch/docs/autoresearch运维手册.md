# autoresearch 运维手册（实操记录 + 踩坑修复）

> 日期：2026-08-13　定位：autoresearch 自治训练循环的**操作手册 + 排障记录**，面向实习生本人与接手人。
>
> 配套文件（都在本地 `D:\CodeBase\helmet_detection\autoresearch\` / 服务器 `autoresearch/`，与 yolo 模型本体分开存放）：
>
> - `autoresearch托管方案.md` —— 设计说明书（"为什么这么做"）
> - `program.md` —— 研究议程（agent 的任务书，人类可改）
> - `agent.py` —— 循环驱动（调 DeepSeek API → 改 train.py → 跑训练/评测/gate → git 提交或回滚）
> - `gate.py` —— 裁决器（KEEP / REVERT，写 results.tsv）
> - `train.py` / `evaluate.py` / `proxy.py` —— 训练 / 评测 / 代理数据生成

---

## 1. 服务器环境速查

| 项                | 值                                                                                                 |
| ----------------- | -------------------------------------------------------------------------------------------------- |
| 运行环境          | 服务器 Linux 容器（k8s pod），终端是 Linux 命令行（不是本地 Windows）                              |
| 工作根目录        | `~/kube-user/CodeBase_YangJunjie/helmet_detection/`（`~` 即 `/root`）                              |
| autoresearch 目录 | `~/kube-user/CodeBase_YangJunjie/helmet_detection/autoresearch/`                                   |
| 全量数据集        | 相对路径 `../../two/`（= `CodeBase_YangJunjie/two`），自带 `data.yaml`                             |
| 代理数据集        | `autoresearch/data/proxy/`（proxy.py 一次性生成，已就绪）                                          |
| 初始权重（别删）  | `../runs/detect/runs/detect/FiveClassesV4/weights/best.pt`（在 helmet_detection 根目录的 runs 下） |
| API key           | `~/.bashrc` 里的环境变量 `DEEPSEEK_API_KEY`，**绝不写进仓库文件**（`git add -A` 会把它提交进历史） |
| git               | 在 autoresearch 内初始化，全局已加 `safe.directory`                                                |

**终端显示注意**：服务器终端把中文显示成 `____`（渲染问题，不影响程序运行；想显示中文，当前会话 `export LC_ALL=C.UTF-8` 即可，见 §7.5）；git 输出的中文文件名变八进制转义，用 `git config --global core.quotepath false` 修。

---

## 2. 文件清单与权限

| 文件                 | 职责                                                                                                   | 谁可改         |
| -------------------- | ------------------------------------------------------------------------------------------------------ | -------------- |
| `train.py`           | 唯一实验面：代理模式 + 超参透传（旧命令完全兼容）                                                      | agent          |
| `program.md`         | 研究议程 + 硬约束（喂给 agent.py）                                                                     | 人类           |
| `agent.py`           | 循环驱动：调 API、写 train.py、跑 gate、git 提交/回滚、断点续跑、no-op 预检/硬去重/族黑名单、`--sweep` | 人类           |
| `gate.py`            | 读 eval_metrics.txt → 裁决 keep/revert → 追加 results.tsv                                              | 只读           |
| `evaluate.py`        | 评测并留档 eval_metrics.txt                                                                            | 只读           |
| `proxy.py`           | 生成类别均衡代理集 + proxy.yaml                                                                        | 只读（一次性） |
| `results.tsv`        | **权威实验日志**（每轮一行：run / mAP50-95 / verdict / tag / reason；模型每次复盘的唯一可信依据）      | agent 写       |
| `progress.md`        | 模型自记实验记忆（每轮一行概要，build_user 喂尾部 120 行；**换基线必须清**，§4.2）                     | agent 写       |
| `state.json`         | 断点续跑轮次 + 参数族黑名单（blocked_params）；**想从第 1 轮重开必须删**（§4.2）                       | agent 写       |
| `current_best.txt`   | 热启动链"当前最优"权重路径；隔离扫描（`--sweep`）下全程指向 init 基线、不被 KEEP 更新                  | agent 写       |
| `baseline_proxy.txt` | gate 对比基线；热启动链 KEEP 时前移、隔离扫描下全程冻结                                                | agent 写       |
| `summary.md`         | 终止报告（--rounds 跑完自动生成：统计 + top-3 + 晋升建议）                                             | agent 写       |
| `proposals/`         | 每轮模型产出的 train_py 存档（expNN.py）；新 run 时旧 run 归档进 proposals/archive/                    | agent 写       |

---

## 3. 一次性前置（已做过；换机/重装才重做）

```bash
cd ~/kube-user/CodeBase_YangJunjie/helmet_detection/autoresearch

# ① git 初始化（keep/revert 的前提；遇到 dubious ownership 见 §7.1）
git init && git add -A && git commit -m "baseline: 初始提交"

# ② 生成代理数据（类别均衡：train 1024 / val 256，一次性）
python proxy.py

# ③ baseline 建议直接交给 agent.py 自动建（见 §4.1），它会自动找 runs 布局、
#    训练 baseline_proxy（~6 分钟）并归档 baseline_proxy.txt。
#    手动建也行，路径以实际 runs 布局为准（可能嵌套 runs/detect/runs/detect/）：
#   python train.py --proxy --weights <FiveClassesV4 best.pt> --name baseline_proxy
#   python evaluate.py --data data/proxy/proxy.yaml --weights <baseline best.pt> \
#       --split val --name baseline_proxy_eval
#   python gate.py --metrics <baseline eval_metrics.txt> --save-baseline baseline_proxy.txt
```

---

## 4. 日常操作

### 4.1 启动循环

```bash
cd ~/kube-user/CodeBase_YangJunjie/helmet_detection/autoresearch

# 推荐 tmux 前台跑，防关终端杀掉（见 §7.8）：
tmux new -s ar            # 建会话；进入后前台跑，日志实时刷屏
python agent.py --rounds 100
#   离开：Ctrl+B 再按 D；回来：tmux attach -t ar
#   没有 tmux 的替代：nohup python agent.py --rounds 100 > autoresearch.log 2>&1 &
```

参数：

- `--rounds N`：最多跑 N 轮（整晚一般 100）
- `--baseline-only`：只建 baseline，不进入循环
- `--init-weights`：初始权重（默认 FiveClassesV4 best.pt；隔离扫描时传 `yolov8l.pt`）
- `--sweep`：**隔离扫描模式（2026.8.17 新增）**——每轮都用 `--init-weights` 做固定初始权重，不走 current_best 热启动链。配 `--init-weights yolov8l.pt` 用，详见 §4.4
- `--no-keep-limit N`：连续 N 轮无一 KEEP 就自动停（**2026.8.17 起默认 None = 不禁用**；想重新启用早停就显式传，如 `--no-keep-limit 20`）
- **自动终止**：`--rounds` 跑完（预算耗尽）即停并生成 `summary.md`；无 KEEP 早停已禁用（历史见 §7.14）。启动时若 `state.json` 记着已终止，会提示先按下面 §4.2 删 state.json 再重开
- **断点续跑**：`state.json` 记进度，重启自动从下一轮开始；跑过的轮次也会被 results.tsv 跳过，不会重复。**想回到第 1 轮重来，必须先删 `state.json`**（§4.2），否则永远从上次停下的轮次续跑（§7.12）

### 4.2 日常重来（只清实验日志，推荐）

每次开新的一晚都够用：**不动 baseline、不动 git 历史、不动训练产物**，纯把实验记录清零、从第 1 轮重新记。

> ⚠️ **`rm -f state.json` 是"从第 1 轮重新开始"的关键一步，最容易漏**：不删它，`state.json` 还记着上次的轮次，启动会**断点续跑**（如上次停在第 32 轮，这次就从 `第 33 轮` 开始，weights 也还指向上次的最优）。杀掉进程不会重置轮次计数（见§7.12）。
>
> ⚠️ **用WinSCP上传的新文件必须先 `git add` + `git commit`，光放到磁盘不够**：
> agent.py 在 REVERT / 报错恢复时会执行**无路径参数的 `git reset --hard`**（agent.py:728 / 951），它把**整个工作区**恢复成最后一次 commit。
> agent.py / program.md / 本手册都是被 git 跟踪的文件，如果它们只是 WinSCP 覆盖了磁盘、没提交，**新 run 第一轮只要 REVERT，`git reset --hard` 就把它们打回上传前的旧版**——你传的新逻辑悄悄报废，日志还一切正常。
> 提交后 `git status` 必须显示 working tree clean（v4 部署时踩过，见 §10.6）。
>
> ⚠️ **progress.md 是喂给大模型的"实验记忆"，换基线重跑时不清会污染本轮**：
> agent.py 每轮把 progress.md 尾部 120 行原样塞进 prompt（agent.py:234，build_user），并明确要求模型
> **"先读它，同一方向试过 ≥2 次就换方向"**——它是模型做决定的输入，不是存档。
> 换基线 / 放弃 KEEP 后，旧 progress.md 里的 mAP（如 perspective=0.0005→0.5961 KEEP）是旧轨迹上的数字，
> 会让新 run 误以为某些方向已试过/已 KEEP，漏掉本该从干净基线重测的实验。
> 判断标准：**重训了 baseline_proxy（换基线）→ 必须 `rm -f progress.md`**；
> 同一基线只是清轮次重跑 → 可留（跨晚防重复），但 v4 起 agent.py 已有硬去重，嫌乱清掉也无妨。

```bash
cd ~/kube-user/CodeBase_YangJunjie/helmet_detection/autoresearch
# 只要上传过被跟踪文件（agent.py / program.md / 手册…），这两步 git 就是强制项（见上面 ⚠️）
git add agent.py program.md autoresearch运维手册.md（上传了什么就写什么）
git commit -m "v5: 简述本次传了什么（如: 隔离扫描 --sweep + yolov8l.pt init + 冻结基线）"

rm -f results.tsv state.json current_best.txt

# 顺带清干净 train.py（防上一轮崩在半路、改动没回滚，污染下一轮 diff 统计）
git checkout -- train.py

# 启动（初始权重自动回到 FiveClassesV4，baseline 复用上次的）
python agent.py --rounds 100
```

- 想连 baseline 也重训（换基线）→ 清日志那一段直接改为： rm -f results.tsv state.json current_best.txt baseline_proxy.txt progress.md（下次启动会重训 ~6 分钟）。⚠️ **换基线必须连 progress.md 一起清**：它每行的 mAP 全是旧基线轨迹上测的，留着会让模型误判方向（例如以为 perspective 已 KEEP 就不再试，而新基线需要重测），见下面 ⚠️ 块。
- **想放弃上一个 KEEP、从更早基线重跑**（v4 的做法，§10.6）→ 先 `git checkout HEAD~1 -- train.py` 把 train.py 退回上一个提交（已 KEEP 的参数如 perspective 跟着回退，只动 train.py、不影响上传的新文件），`git add train.py && git commit`，再把 `baseline_proxy.txt` / `current_best.txt` 一并 rm，最后走上面的启动。⚠️ 别用 `git reset --hard` 干这事——它会连同你刚上传的 agent.py / program.md 一起回退。
- 想从上次最优接着跑而不是回到 FiveClassesV4 → 别删 `current_best.txt`。
- **不需要 `rm -rf .git`**：那只是早期 git 历史脏（中文文件名、未提交改名）时的**一次性**清理；现在 git 历史干净，日常重来不动它。
- **同版本内日常重来不需要 `rm -rf runs`**：留着能让新循环直接复用 baseline 权重当初始，省重训。⚠️ **跨版本 / 换 init 必须清**——v5 事故（§10.10/§7.16）：不同版本 slug 同名会留同名 run 目录，ultralytics 自增出 `<name>-2`，`find_output` 精确查名读到旧模型 → 假评测。换 init 换版本前：`tar czf runs_backup_$(date +%Y%m%d).tar.gz runs/` 归档后 `rm -rf runs`。

### 4.3 彻底重来（核弹级，几乎不用）

**判断标准**：这次改动会不会让"以前的实验数字失去可比性"？会 → 核弹；不会 → 日常重来（§4.2）。

触发核弹的改动（动了"测量/裁决的尺子"）：

- **train.py 改了默认值/默认行为**（只加新超参、默认不变则不用）
- **gate.py** 改裁决阈值或规则
- **evaluate.py** 改评测口径
- **proxy.py / data/proxy/** 重新采样，或 **two/** 全量集 / **data.yaml** 类别变化
- git 历史脏了（早期中文文件名/未提交改名那种）

注意：**train.py 是循环每轮都在改的正常实验面**，日常改动不算"改了脚本"；但改完必须 `git add train.py && git commit`，否则下一轮 REVERT 的 `git reset --hard` 会把改动抹掉。

核弹级操作：

```bash
cd ~/kube-user/CodeBase_YangJunjie/helmet_detection/autoresearch

# ① 删实验成果（日志 / 状态 / 基线 / 训练产物）
rm -f results.tsv state.json current_best.txt baseline_proxy.txt progress.md
rm -rf runs
rm -rf runs/detect/runs/detect runs/detect（或者这样也行）
# ② 重置 git（旧历史残留中文文件名、未提交的改名，直接清掉最干净）
rm -rf .git

# ③ 建 .gitignore，防止 runs/ 等被 git add 进提交
printf 'runs/\ndata/proxy/\nresults.tsv\nstate.json\ncurrent_best.txt\nbaseline_proxy.txt\nproposals/\nprogress.md\n__pycache__/\n' > .gitignore

# ④ 重新初始化并提交（提交前可 ls 确认目录里没有残留的中文名文件）
git init && git add -A && git commit -m "restart: autoresearch clean slate"

# ⑤ 启动循环（agent.py 会自动重训 baseline ~6 分钟，再从第 1 轮开始）
#    tmux 方式（推荐，本机在用）：前台跑，实时看输出；Ctrl+B 再按 D 离开（进程不杀），随时 tmux attach -t ar 回来
tmux new -s ar        # 没建会话时用；已建则 tmux attach -t ar
python agent.py --rounds 100
#    等价替代（无 tmux 时）：nohup python agent.py --rounds 100 > autoresearch.log 2>&1 &
#    注意：nohup 和 tmux 二选一即可，不必混用；tmux 前台跑不要加 & / 重定向
```

> ⚠️ **只删 autoresearch 内的东西**。`../runs/detect/runs/detect/FiveClassesV4` 是初始权重来源，在 helmet_detection 根目录的 runs 下，别动；`data/proxy/` 也保留（代理数据复用好）。

### 4.4 隔离扫描模式（`--sweep --init-weights yolov8l.pt`，2026.8.17 新增）

**干什么用的**：v4 暴露热启动链的毛病——每轮从上一个 KEEP 起跑，warm-start 会让效应读不准（dropout/perspective 的"增益"后来证实是 warm-start 假象）。隔离扫描让**每一轮都从同一个固定初始权重（yolov8l.pt）起跑**，配置效应又大又干净，归因可靠。

**热启动链 vs 隔离扫描（机制对比，v5 结果对比的参照系）**

| 维度               | 热启动链（v3/v4，默认，不加 `--sweep`）             | 隔离扫描（v5，`--sweep --init-weights yolov8l.pt`）          |
| ------------------ | --------------------------------------------------- | ------------------------------------------------------------ |
| 每轮训练起点       | 上一个 KEEP 的模型（`current_best.txt`）            | **固定 yolov8l.pt**（每轮都一样）                            |
| 每轮对比基线       | 上一个 KEEP（KEEP 后 `baseline_proxy.txt` 前移）    | **固定初始基线**（KEEP 不前移，全程同一把尺子）              |
| 每轮是否独立测量   | 否——"在已收敛模型上多精调 12 轮"的白送增益逐轮叠加  | **是**——每轮从同一起点独立测，无白送增益                     |
| 效应可信度         | 分不清"配置效果"还是"warm-start 白送"（假 KEEP 多） | 净增 = 相对同一固定参考的真实效应                            |
| 代理 mAP50-95      | 0.59~0.60 一带                                      | **~0.4**（mAP50-95 本身比热启动低，别跟旧 run 比，只看净增） |
| `current_best.txt` | 当前最优，每轮被读取                                | 全程指向 init 基线、不被 KEEP 更新，无"当前最优"语义         |

**v3/v4 实测证据（为什么换）**：

- `perspective=0.0005`：v3 热启动链 +0.0038 **KEEP**（exp09）→ v4 干净基线重测 **−0.0091 REVERT**（exp20，progress.md 记"确认 warm-start 假象"）→ **假增益**
- `dropout=0.1`：v3 热启动链 +0.0010（exp25，当时判定"真实小效应"）→ v4 干净基线重测 **−0.0003 REVERT**（exp01）→ **假增益**
- `scale=0.9`（对照组）：v3 +0.0064 → v4 干净基线重测 **0.5987 逐位复现 +0.0064 KEEP**（exp05）→ **真效应**，也据此把 program.md §6"scale 已证伪"翻案

**热启动链为什么读不准（机制拆解，2026.8.17 人类理解确认）**：

一句话概括：**起点太熟 + 精调白送 + 基线前移**，三件事把"配置效果"和"训练本身的收益"糊成一团，读不出哪个是真效果。

1. **起点已经是"在这个数据集上训得很好的模型"** → 新配置的效应被挤压到很小。因为模型已基本收敛到代理数据分布，改超参能带来的边际变化本就有限。
2. **精调本身就会产生增益（白送）** → 模型没完全收敛（12 轮 / 1024 张小图远没训满），每多跑 12 轮 mAP50-95 就无条件涨一点。
3. **两者量级接近 → 分不清** → 配置效应（+0.001~+0.006）与白送增益同数量级，"净增"是混在一起的。

两个关键细节（不止上面三条）：

- **白送增益里还有"对 val 的过拟合"成分，不只是"多练几轮"**：热启动链是**同一份 1024 张代理图反复练**（每个 KEEP 都在上面多训 12 轮），proxy val 只有 256 张且和训练集同源——"多精调 12 轮"涨的 mAP50-95 一部分是拟合得更好（真训练效果），另一部分是**把 val 也记住了一点**（过拟合噪声，非泛化提升）。这更致命：涨得既不真实、又无法归因到配置。
- **不止训练起点在热启动，对比基线也在前移**：每轮 KEEP 后 `baseline_proxy.txt` 更新成那一轮的指标，净增是**相对上一个 KEEP** 算的——而那个 KEEP 本身已吞掉一截白送增益，两层混淆叠加。

> 决定性证据 = 上面"v3/v4 实测证据"三条：perspective / dropout 在干净基线上假增益消失（甚至变负），scale=0.9 逐位复现——没有热启动垫底，配置的真实（无效/负面）效果就现形；scale 是量级够大才从噪音里浮出来。
>
> **所以隔离扫描治的就是这个**：固定 init + 冻结基线 = 起点和尺子都钉死，每轮是一台独立的"称"，净增不再混入"多精调 12 轮"的白送增益（上面的机制对比表右列）。

**v5 隔离扫描对比表（v5 列已填，详见 §10.10；v4 数据已在 §10.8）**

| 指标                          | v4 热启动链（已跑完）                                                            | v5 隔离扫描（已跑完，§10.10）                                                          |
| ----------------------------- | -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| 轮次分布（KEEP/REVERT/ERROR） | 100 = **2 / 41 / 57**（57 ERROR 里 22 个是 weight_decay 死循环）                 | 100 = **49 / 44 / 7**（8 个高分轮全是假评测，§10.10）                                  |
| KEEP 数 / 净增量级            | 2 个：scale=0.9 +0.0064、fliplr=0 +0.0010（后者是假叙事，净改动其实是 fliplr=0） | 49 个 KEEP 里 ≥12 无效（假评测产物）；真实信号 = 多数配置在 0.4636 基线上下 ±0.01~0.03 |
| 假 KEEP / 假叙事风险          | exp28 声称 scale、实际只改 fliplr（假设与代码脱节）                              | 8 个高分轮读旧 run 目录残留暖模型，字节级等于历史评测；4 轮复读上轮评测（§10.10）      |
| ERROR 数                      | 57（死循环已修，v5 应大幅下降）                                                  | 7（no-op/重复假设预检拦截；weight_decay 死循环未复发）                                 |
| 扫出的最佳配置 mAP            | 0.6003（hsv_h=0.01，REVERT，差 0.0004 没过线）                                   | 真实冷带最高 0.4915（exp05 translate=0.2）；0.59 全是假评测                            |

```bash
cd ~/kube-user/CodeBase_YangJunjie/helmet_detection/autoresearch

# ① 换初始权重 = 换基线 = 必须连带清掉旧实验日志 + 旧 baseline + progress.md
rm -f results.tsv state.json current_best.txt baseline_proxy.txt progress.md
git checkout -- train.py

# ② 启动（agent.py 会自动清掉旧 baseline 产物、用 yolov8l.pt 重建 baseline ~6 分钟）
python agent.py --rounds 100 --sweep --init-weights yolov8l.pt
```

要点 / 坑：

- **换 init 必须把 `baseline_proxy.txt` 一起 rm**，否则 gate 会拿「yolov8l.pt 起跑的实验」对比「FiveClassesV4 起跑的基线」，基准不同、净增失真。`--sweep` 启动时 agent.py 会自动兜底（force_rebuild 删 baseline 产物重建），但手动清更干净。
- **对比基线全程【冻结】**：整个 run 里 `baseline_proxy.txt` 固定为首次从 yolov8l.pt 建的那一份，**每一轮都跟同一个参考比，KEEP 也不前移**（热启动链才是 KEEP 后基线前移）。这是隔离扫描归因干净的关键。
- **`current_best.txt` 在隔离扫描下没有"当前最优"语义**：它全程指向 init 基线、KEEP 也不更新。中途想看跑得怎么样 → 看 `results.tsv` 每轮净增（都相对同一把尺子），别 `cat current_best.txt`。
- **代理 mAP50-95 会掉到 ~0.4**（yolov8l 起跑 + 固定 init），**别拿它跟旧 run 的 0.5997 比**——gate 只看相对【固定】基线的净增。program.md 顶部已写死提示，模型不会误读，但你自己复盘 summary.md 时心里有数。
- **yolov8l.pt 不用上传**：服务器上若没有，ultralytics 首次用到时自动下载（需联网）；若 FiveClassesV4 是从 yolov8l 练的，本地已缓存 `.pt` 文件，直接复用。
- 想从固定 init 扫描但不想联网下载 → 传绝对路径 `--init-weights /path/to/yolov8l.pt`。
- **改回热启动链**：去掉 `--sweep`，`--init-weights` 回到默认 FiveClassesV4 即可。
- ⚠️ **本轮 agent.py 会每轮强传 `--weights <固定init>`**：你在 default 里改 weights 依旧无效（§7.15 问题一仍成立），模型照样别碰 weights 参数。
- ⚠️ **旧版本同名 run 目录是地雷（v5 事故，§10.10/§7.16）**：若 runs/ 里还留着 v1~v4 的 `expNN_slug/`，本轮同 slug 会被 ultralytics 自增成 `<name>-2`，`find_output` 精确查名读到**旧模型** → 假评测。**换 init / 换版本前：`tar czf runs_backup_$(date +%Y%m%d).tar.gz runs/` 归档后 `rm -rf runs`**。

---

## 5. 常用检查指令

```bash
# 实时看进度（每轮：假设 → 训练 → 评测 → VERDICT）
tail -f autoresearch.log

# 看实验日志（每轮一行：run / mAP50-95 / verdict / 假设 tag / 明细）
cat results.tsv

# 看某轮完整指标（路径以实际 runs 布局为准，可能嵌套 runs/detect/runs/detect/）
cat runs/detect/expNN_xxx_eval/eval_metrics.txt

# 看当前最优权重 / 当前基线指标
cat current_best.txt
cat baseline_proxy.txt

# 看 git 提交历史（KEEP 会留 commit）
git log --oneline

# 看本轮对 train.py 的改动（diff 行数 ≤ 20 是裁决项之一）
git diff

# 看 GPU / 产物大小
nvidia-smi
du -sh runs
```

---

## 6. 怎么读一轮结果

每轮日志三件套：`VERDICT: KEEP/REVERT` + 指标明细 + results.tsv 一行。

**KEEP 当且仅当（gate.py 强制执行，agent 不得自行放宽）：**

1. mAP50-95 净增 ≥ 0.001（2026.8.17 由 0.002 放宽，人类决定，见 §10.7）
2. 任一类的 AP50 回撤 ≤ 0.03（由 0.02 放宽；仍保护 fire / no_vest 少数类）
3. diff ≤ 20 行（简单性裁决）

- **KEEP** → `git add train.py && git commit`；`current_best.txt` 与 `baseline_proxy.txt` 更新（下一轮以此为基线，单调改进链）
- **REVERT** → `git reset --hard`（train.py 回到上一个 KEEP，日志里留一条 REVERT 记录）

> **隔离扫描（`--sweep`，2026.8.17）下 KEEP 语义不同，别按上面的"单调改进链"理解**：
> KEEP 同样 git commit，但 **`baseline_proxy.txt` 与 `current_best.txt` 全程不动**——每轮都跟同一个【固定】init 基线比，
> KEEP 只表示"这个配置胜过初始 yolov8l 基线"，不代表它是全场最优、也不推进任何链。
> 读结果看 `results.tsv` 每轮的净增（都是相对同一把尺子）+ 跑完的 `summary.md` top-3，别查 `current_best.txt`（它指向 init 基线，没有意义）。
> 详细见 §4.4。

### 6.1 超参面速查（模型每轮能改的超参 · 作用 · 实测）

模型每轮能动的超参 = **train.py 里 argparse 暴露的那些参数的默认值**（模型输出"改动后的整个 train.py"，改的是 default；agent 运行时不再显式传参，新默认值生效）。`实测` 列来自历轮 results.tsv；★ = 已穷尽、禁止原样重试（完整问题数据见 `D:\CodeBase\helmet_detection\autoresearch\有问题的results.tsv`（34 轮，§7.13）与 `D:\CodeBase\helmet_detection\autoresearch\results.tsv`（100 轮，§7.15））。

**① 训练策略（train.py:35-48）**

| 超参                                                     | 作用                                                                                                                                        | 实测                                                                                                                                                                   |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--optimizer`                                            | 优化器：`auto / sgd / adam / adamw`                                                                                                         | ★ 换族几乎必崩：exp04 试 AdamW，mAP 0.593→0.175，program.md 禁止代理预算下换族（§7.9）                                                                                 |
| `--lr0`                                                  | 初始学习率                                                                                                                                  | 0.008 **KEEP**（exp01）；0.005 / 0.01 REVERT → ★ 小调已穷尽                                                                                                            |
| `--lrf`                                                  | 末段学习率系数（结束 = lr0×lrf）                                                                                                            | 0.1 REVERT（no-op 簇）；0.03 REVERT（0.5932 簇）→ ★ 疑似惰性，别再试（§7.15）                                                                                          |
| `--momentum`                                             | SGD 动量                                                                                                                                    | momentum∈{0.9,0.95} ×6 全 REVERT（0.5932 簇）→ 疑似惰性，别再试（§7.15）                                                                                               |
| `--weight_decay`                                         | 权重衰减（L2 正则，抗过拟合）                                                                                                               | 0.001 ×5（0.5958，+0.0006 <0.002 且 no_vest 回撤 0.032 被否）、0.0001（0.5904）、0（0.5908）→ ★ 全 REVERT；0.001 是全场最高候选之一，值得晋升全量（§7.15）             |
| `--warmup_epochs / --warmup_momentum / --warmup_bias_lr` | 预热三件套                                                                                                                                  | warmup_epochs=1 REVERT（0.5623，no_vest AP 崩）→ ★                                                                                                                     |
| `--cos_lr`                                               | 余弦退火学习率曲线                                                                                                                          | REVERT（收益要长训练才显形，12 轮代理预算来不及）→ ★                                                                                                                   |
| `--box`                                                  | 框回归损失权重（CIoU，默认 7.5）：管"框准不准"——预测框与真框的重合质量（位置/宽高比）；调大→重定位，调小→让位给分类。定位路线               | box∈{5,8,10} 全 REVERT（0.5883~0.5905，mAP 净负且踩 no_vest/no_helmet 回撤）→ ★                                                                                        |
| `--cls`                                                  | 分类损失权重（BCE，默认 0.5）：管"类对不对"——每个 anchor 判断有无目标 + 5 类归属，压误检/漏检；调大→重分类，易压到少数类。分类路线          | cls=0.8 REVERT（0.5828）；cls=1.5 REVERT（0.5869）→ ★                                                                                                                  |
| `--dfl`                                                  | 分布焦点损失权重（DFL，默认 1.5）：回归头把每条框边编码成 reg_max=16 的离散位置分布，DFL 让分布峰值收敛到真值，管"边界贴不贴得紧"。定位路线 | dfl∈{1,2} 全 REVERT（0.5880~0.5922，mAP 净负，dfl=2 另踩 no_vest）→ ★                                                                                                  |
| `--dropout`                                              | 随机失活                                                                                                                                    | auto 时代 0.1 ×6 REVERT（0.5932 簇，惰性假象）；sgd 时代 exp25 0.1→0.5932（+0.0010 真实效应）→ **2026.8.17 gate 放宽到 0.001 后重新开放，新基线重测**（§10.2 / §10.7） |
| `--label_smoothing`                                      | 标签平滑（防过拟合）                                                                                                                        | 0 / 0.05 REVERT（no-op 簇）→ ★                                                                                                                                         |

> 三项损失权重合起来构成总损失：`box·L_CIoU + cls·L_BCE + dfl·L_DFL`，调它们 = 重新分配"框准 / 类对 / 边紧"三件事的梯度优先级；默认 7.5 / 0.5 / 1.5 已近平衡，12 epoch 代理预算下任何单项调整都净负（见上三行）。

**② 数据增强（train.py:51-63）**

| 超参                                              | 作用                             | 实测                                                                                                                                                                                    |
| ------------------------------------------------- | -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--hsv_h / --hsv_s / --hsv_v`                     | HSV 颜色抖动（色相/饱和度/亮度） | hsv_s∈{0.3,0.4,0.8} 全 REVERT → ★。⚠️ 救生衣橙与火苗同色系，调色增强是双刃剑：抖动保护不了 fire（最靠颜色定义的少数类），实测 hsv_s 调温和救了 fire 却伤整体（§7.13）                   |
| `--degrees`                                       | 旋转增强                         | 10 REVERT（0.5449，大跌）→ ★                                                                                                                                                            |
| `--translate / --scale / --shear / --perspective` | 平移/缩放/剪切/透视              | translate∈{0,0.05,0.2} REVERT（0.5832/0.5772/0.5919）；scale∈{0.3,0.7} REVERT（0.5779/0.5799）；shear∈{0.05,2} REVERT（0.5884/0.5824）→ 全 REVERT                                       |
| `--flipud / --fliplr`                             | 上下/左右翻转                    | flipud=0.5 ×4 REVERT（0.5659，大跌）；**fliplr=0 ×2（0.5983 全场最高：净增 +0.0031 过①但 no_vest 回撤 0.022 差 0.002 被否）**；fliplr∈{0.1,0.3} REVERT → fliplr=0 值得晋升全量（§7.15） |
| `--mosaic / --close_mosaic`                       | 马赛克拼接 / 末段关闭马赛克      | mosaic∈{0.5,0}、close_mosaic∈{0,2,5} 全 REVERT → ★                                                                                                                                      |
| `--mixup`                                         | 样本混合增强                     | 0.1 ×6（0.5925）、0.05（0.5901）→ 全 REVERT                                                                                                                                             |

**③ 输入与规模（train.py:20-32）**

| 超参                           | 作用                    | 实测                                                                                                                                                                                                                                                                                                                                                    |
| ------------------------------ | ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--imgsz`                      | 输入分辨率              | 512 REVERT（0.5872）、640 REVERT（0.5937 且 fire/no_vest 回撤超限）→ ★（416 是代理预算锚点）                                                                                                                                                                                                                                                            |
| `--epochs / --batch / --cache` | 预算参数                | 代理锁 12 / 64 / on；可显式覆盖但不建议（盖预算会被 program.md §4 盯）                                                                                                                                                                                                                                                                                  |
| `--weights`                    | 换初始权重 / 换模型规格 | ⚠️ **agent.py 每轮 CLI 强传 `--weights <固定值>`，改 train.py 的 weights default 永远被覆盖 → 模型自己"换模型规格/换初始权重"仍是 no-op（exp01 假 KEEP 即此，§7.15 问题一），模型别碰**。**换初始权重实验已由 operator 的 `--sweep --init-weights yolov8l.pt` 接管（§4.4，2026.8.17）**——那是 harness 层的事，不用模型动手；换基线需在 results.tsv 标注 |
| `--seed`                       | 随机种子                | 固定 0（训练确定性，指标可逐字节复现——no-op 能被识破的根基）                                                                                                                                                                                                                                                                                            |

**五个注意点**：① 一次只动一个，diff ≤ 20 行；② 禁改：`--proxy` 逻辑、数据路径、类别编号、评测/gate 调用；③ `None` = ultralytics 默认，模型不把它改成数值就不生效——no-op 的根源（§7.13）；④ 换 `--weights` 属"换基线"，必须在 results.tsv 标注；⑤ `--weights` 陷阱：agent.py 每轮固定传 `--weights <current_best>`，模型改不动它——"换模型规格/换初始权重"全是 no-op（§7.15 问题一）；模型还可能乱加 train.py 里不存在的参数（copy_paste / multi_scale / freeze / fl_gamma），有效则生效但大多 REVERT、无效则训练失败（fl_gamma，§7.15 问题五）。

---

## 7. 踩坑记录（问题 → 原因 → 解决）

> ⚠️ **2026.8.18 机制精简**：以下历史记录提到的机制已从当前代码删除，别照抄到 agent.py / train.py ——
> `results_tail()`（全量记忆现由 verdict_table 裁决表承担，§9）、`find_output` 的单前缀兜底（现只查嵌套布局 `runs/detect/runs/detect/`）、
> `agent.lock` 单实例锁（现靠启动前 `ps` 确认不重复开）、`resolve_weights` / `resolve_init_weights` 双布局兜底。各节史实叙述保留原文。

### 7.1 git `dubious ownership` 警告

- **现象**：`fatal: detected dubious ownership in repository at '/root/kube-user/.../autoresearch'`
- **原因**：容器/NFS 挂载目录属主与当前用户不一致，git 的安全保护（CVE-2022-24765）拒绝操作
- **解决**：`git config --global --add safe.directory /root/kube-user/CodeBase_YangJunjie/helmet_detection/autoresearch`（一次即可，全局生效）

### 7.2 上传路径 `/home/ubuntu/data/...` 不存在

- **现象**：以为工作目录是 `/home/ubuntu/data/km-nfs/...`，`ls -la` 确认根本不存在
- **原因**：服务器真实结构是 `~/kube-user/CodeBase_YangJunjie/helmet_detection/`
- **解决**：改用真实相对路径——`proxy.py` 默认 `../../two/...`，`agent.py` 的 BEST_INIT 用 `../runs/...`（相对 autoresearch 子文件夹定位）

### 7.3 建 baseline 报 `FileNotFoundError: 'baseline_proxy.txt'`

- **现象**：首次跑 baseline，gate 报找不到基线文件
- **原因**：驱动在 baseline 文件还不存在时就传了 `--baseline`，gate 尝试解析不存在的文件
- **解决**：首次运行不传 `--baseline`（gate 记为 BASELINE 并存档）；重试复用已完成的训练/评测产物，只补 gate 一步，不重复烧 GPU

### 7.4 前 3 轮全 ERROR（train.py 语法错误）

- **现象**：results.tsv 里 exp01-03 全是 `ERROR`；错误信息是 train.py 语法错误
- **原因**：模型输出的 `train_py` 被 Markdown 代码围栏（`python `）包裹，`py_compile` 直接失败；`max_tokens` 太小还导致输出被截断
- **解决**：驱动加 `strip_fences()` 剥围栏；异常信息带诊断（py_compile 报错 + 文件开头前 5 行）；`max_tokens` 8000→12000；强化提示词明令禁止围栏。修复后第 4/5/6 轮全部正常（REVERT / KEEP / REVERT）
- **教训**：大模型产出代码"大概率包围栏"，任何写文件的路径都必须做去围栏处理

### 7.5 服务器终端中文全显示成 `____`

- **现象**：所有中文输出变成 `____`
- **原因**：shell 的 locale 是 C/POSIX（`locale` 输出全是 POSIX），显示层把非 ASCII 字节渲染成 `_`。**不是数据问题**——git 历史、文件名、日志文件底层都是真 UTF-8，只有显示画不出来（终端里 `autoresearch运维手册.md` 显示成 `autoresearch________.md` 就是例子）。
- **解决（2026.8.17 实测有效）**：真正的开关是**终端 locale**，不是 Python 编码——`export PYTHONIOENCODING=utf-8` 无效，它只管 Python 怎么编码 stdout，管不到终端渲染。当前会话执行：
  ```bash
  export LC_ALL=C.UTF-8      # ⚠️ 全大写 ALL；敲成 LC_All（小写 l）是另一个变量，无效
  locale                      # 应显示 LC_ALL="C.UTF-8"
  locale -a                   # 若系统里没有 C.UTF-8，改用存在的，如 export LANG=en_US.UTF-8
  ```
  设完判定是否真解决：`echo "中文测试"`。能显示 → 就绪；还是 `____` → 是终端渲染层（SSH 客户端 / 网页控制台字符集）问题，shell 改不了，得改终端设置。
- **注意**：纯观感问题，不改不影响运行和数据正确性；`export` 只对当前会话生效，重开终端要重设。

### 7.6 git 输出中文文件名变成八进制转义

- **现象**：`\345\276\227...` 这样的乱码文件名
- **原因**：git 默认对非 ASCII 文件名转义显示
- **解决**：`git config --global core.quotepath false`

### 7.7 results.tsv 每轮写两行、格式错乱

- **现象**：每轮 gate 写一行 4 列，agent 又写一行 6 列，表头对不上，挑 top-3 时很难看
- **原因**：gate.py 与 agent.py 各写各的日志
- **解决**：删掉 agent 的 `append_results`，统一让 gate.py 成为唯一正常写入方（每轮一行：run / mAP50-95 / verdict / tag=假设 / reason）；agent 只在 gate 跑不到时用 `log_error` 兜底记一条同格式 ERROR

### 7.8 关掉 SSH 终端循环就停

- **现象**：直接 `python agent.py &` 放后台，终端一断就没了
- **原因**：后台进程收到 SIGHUP 被终止
- **解决**：`nohup python agent.py --rounds 100 > autoresearch.log 2>&1 &`，或 `tmux new -s ar` 前台跑（可 reattach）

### 7.9 换优化器族把模型练崩（⚠️ 2026.8.14 复核：此条是幻觉，优化器族从未真测过）

- **现象**：exp04 试 AdamW，mAP50-95 0.5931→0.1749，所有类 AP50 崩盘
- **复核（2026.8.14 实锤）**：三份 results.tsv（8.14早上 / 最新 / 有问题的）里 **没有任何 optimizer / SGD / AdamW 相关轮次**——exp04 在三份里分别是 box=8.0 / scale=0.3 / imgsz=640，全与优化器无关；0.1749 这个数字在全部日志里不存在。原因是模型**以为自己传了 --optimizer sgd，实际 auto 分支恒用 AdamW**，它把"换优化器"的幻觉写进了 tag/commit 和后续记忆。
- **现在（2026.8.14 修复）**：train.py --proxy 强制 `optimizer=sgd`（显式传 --optimizer 则不强制）。SGD↔AdamW 混续仍不建议（动量状态不兼容），但 sgd 内部的 lr0/momentum/weight_decay 从此真实可扫。详见 §7.15 问题三。

### 7.10 训练产物路径嵌套不一致（2026.8.14 定案：**双前缀是正确布局**）

- **现象**：产物有时在 `runs/detect/expX`，有时在 `runs/detect/runs/detect/expX`；模型以为嵌套是 bug，改乱路径导致 FileNotFoundError（exp19/20）
- **原因**：服务器 runs_dir 是 `project/name` 两层叠加——train.py 默认 `--project runs/detect`，ultralytics 在 project 里再套 `runs/detect/<name>`，所以嵌套前缀**本来就该是双份**。之前 `find_output` 按"单前缀优先"找，可能把单前缀路径写进 current_best.txt，下次该路径不存在就炸
- **解决（2026.8.14 实装）**：
  - `find_output` 改为**双前缀优先**，找不到再退单前缀——current_best.txt 从此只落真实存在的双前缀路径（退单前缀已于 2026.8.18 删：当前只查嵌套布局 `runs/detect/runs/detect/<name>/<rel>`）
  - train.py 加 `resolve_weights` 兜底：`--weights` 路径不存在时在双/单前缀两种布局间找真实 best.pt（harness 保护，模型别动）（2026.8.18 已删：agent.py 每轮强传的都是真实存在的嵌套路径，兜底是死代码）
  - program.md §3 标注"双前缀是正常布局，别当 bug 改路径"

### 7.11 两个 agent.py 同时跑（循环撞车）

- **现象**：results.tsv 里每个 `expNN` 编号出现两次（两个进程都从 state.round=0 开始，各自出假设，编号撞车）；同时伴随 CUDA `out of memory` / `unknown error`（两张训练同抢一张卡）
- **原因**：tmux 里跑了一个 + nohup 又跑一个（或重复启动），两个循环并发
- **解决**：
  - （2026.8.18 已删锁）当时 agent.py 内置**单实例锁**（agent.lock + PID 探测）：启动时发现有活着的 agent.py 直接退出，正常退出自动清锁；残留锁自动接管。现在不装锁，只靠启动前确认没有重复进程这一个动作防重
  - 平时先确认没有重复进程：`ps aux | grep agent.py | grep -v grep`
  - 手动强杀：`pkill -9 -f agent.py`

### 7.12 重跑时从旧轮次继续（state.json 没清）

- **现象**：杀掉旧循环后想"重新再来一遍"，`python agent.py --rounds 50` 一启动却从 `第 33 轮` 开始，weights 还指向上次最优 `runs/detect/runs/detect/exp01____lr0/weights/best.pt`
- **原因**：只跑了启动命令，没跑 §4.2 的清状态那行 `rm -f state.json`。`state.json` 还记着 `round: 32`，启动逻辑是 `start = state["round"] + 1 = 33`；`current_best.txt` 没清，所以初始权重也延续旧最优。**杀掉进程 ≠ 重置轮次计数**，断点续跑是设计行为
- **判别**：启动首行见 `==== 第 1 轮 ====` + `weights: ...FiveClassesV4...` = 真·全新；见 `第 33 轮` + `weights: ...exp01____lr0...` = 在续跑旧状态
- **解决**：Ctrl+C 停掉当前循环 → 跑 §4.2 的清理行（`rm -f results.tsv state.json current_best.txt` + `git checkout -- train.py`）→ 重新启动。想连 baseline 也重训，再加 `rm -f baseline_proxy.txt`（见 §4.2 备注）

### 7.13 34 轮全 REVERT：无效改动（no-op）+ 重复假设（搜索空转）

- **现象**：2026.8.13下午重启后跑 34 轮，仅第 1 轮 KEEP，其后 33 轮全 REVERT。完整明细见 **`D:\CodeBase\helmet_detection\autoresearch\有问题的results.tsv`**（本轮问题数据留档，含每轮 tag 假设与逐类 AP50）。
- **问题一（no-op 无效改动，最严重）**：33 个 REVERT 里至少有 **13 轮指标逐字节完全相同**（0.5932 簇：exp02/06/09/13/16/17/20/21/25/27/29/30/33）——声称改了 lrf / lr0 / label_smoothing / close_mosaic 等完全不同的超参，却给出 4 位小数全等的指标。种子固定 + 训练确定性 → 只有配置完全相同才可能全等 → **这些轮次的改动根本没传进训练**。
  - **原因**：模型每轮要输出"整个 train.py"，为通过"必须至少改 1 行"的检查，它改的是注释 / docstring / 空白这类**不生效的行**；diff 行数照样 ≤20 放行，实际超参一行没动，每轮都在用同一份默认配置跑 → 同一个 0.5932。
  - **判别**：同一 mAP + 每类 AP50 完全一致且反复出现 = 在跑无效改动。铁证：exp19 声称"hsv_s=0.8"，结果却与 hsv_s=0.3 的四轮逐字节相同（声称和实际改的对不上）。
  - **解决（已落实到代码/议程）**：
    - agent.py 新增 `save_proposal()`：每轮把模型产出的 train_py 存到 `proposals/expNN.py`，REVERT 后仍可人肉核对真实改动；
    - agent.py 的 prompt 加硬性警告"改超参必须真的改 argparse 里该参数的 default 行；只改注释 / docstring / 空白 = 无效改动，本轮作废"；
    - program.md §3.1 同步这条协议。
- **问题二（重复假设，搜索空转）**：34 轮里 hsv_s 试了 7 次、lr0 试了 5 次、close_mosaic 试了 4 次、cls 3 次——同样的实验反复换措辞重跑。
  - **原因**：agent.py 给模型的 prompt 只喂**最近 3 行** results.tsv（`results_tail(3)`），模型记不住自己试过什么，只能重复。（results_tail 已于 2026.8.18 删；当前"全部已裁决实验"由 verdict_table 裁决表喂给模型，见 §9）
  - **解决（已落实到代码/议程）**：
    - `results_tail(3)` → `results_tail(15)`，并加指令"同一方向已 ≥2 次 REVERT 就换方向，别原样重试"；
    - program.md §6 换成**已穷尽清单**（lr0 / lrf / hsv_s / close_mosaic / label_smoothing / cls / warmup_epochs / mosaic / imgsz / degrees / cos_lr 全部划掉），并重新定向到未试方向：换模型规格（yolov8s / yolov8l.pt）→ 换初始权重 → momentum / weight_decay → box / dfl → mixup / flipud / dropout。
- **额外结论（当时：别放宽 gate；2026.8.17 已被人类决策覆盖，见 §10.7）**：33 个 REVERT 没有任何一轮净增 ≥ 0.002（最好的 imgsz=640 也只是 −0.0015，且同时踩 fire/no_vest 类回撤保护）。**gate 没有卡错**——是搜索质量的问题；放宽阈值只会把噪声放进单调改进链。~~此时该按终止条件收尾，而不是调低门槛~~（2026.8.17 v4 起：gate 已放宽、早停已禁用，此结论仅对当时成立）。

### 7.14 连续无 KEEP 不自动停（终止条件没写进代码 → 空烧一整晚）

- **现象**：2026.8.14 跑 100 轮，只有 exp01 一轮 KEEP，其后 99 轮全 REVERT + ERROR，程序却一直跑满 100 轮才停；program.md §7 白纸黑字写了"连续 10 次无一 KEEP 即停"，一次都没触发。
- **原因**：终止条件只是**写在议程里的文字**，agent.py 主循环从头到尾只受 `--rounds` 限制——**压根没把"连续无 KEEP"写进代码**，所以永远不触发。
- **解决（已落实到 agent.py / program.md §7）**：
  - `no_keep_streak()`：从 results.tsv 尾部数连续非 KEEP 轮（**REVERT 和 ERROR 都算**，ERROR 轮也没产出 KEEP；BASELINE 基线行跳过）；
  - 主循环**每轮开头**检查 `streak ≥ --no-keep-limit`（默认 20）→ 立即终止；`--rounds` 跑完（预算耗尽）同样终止；（⚠️ 2026.8.17 起默认改 None = 早停禁用，见 §10.7）
  - 终止时 `write_summary()` 自动生成 `summary.md`（统计 + top-3 改进 + 晋升全量复验建议 + 被否决但接近基线的尝试），并在 `state.json` 记 `terminated`；
  - 下次启动若 `state.json` 里还记着已终止，直接提示"先按 §4.2 删 state.json"，避免不清状态就重启、立刻又撞上终止条件。
- **判别**：终止后 `ls summary.md` 存在 + 日志尾部有"触发终止条件: 连续 N 轮无一 KEEP"；启动被拦在"上一轮已触发终止条件" = 没删 state.json。
- **注意**：ERROR 连片也会触发终止（API 抽风 / 模型输出坏 JSON 也算"无一 KEEP"），终止原因里会分别标出 REVERT×N / ERROR×N，便于区分是收敛还是故障。

### 7.15 100 轮全 REVERT：假 KEEP（weights 陷阱）+ 惰性参数簇 + 防重复失效 + 模型退化

- **现象**：2026.8.14 跑 100 轮，仅 exp01 一轮 KEEP，其后 99 轮全 REVERT + ERROR。完整明细见 **`D:\CodeBase\helmet_detection\autoresearch\results.tsv`**。注意：**exp01 的 KEEP 本身也是假的**（问题一），所以这 100 轮实际一个真 KEEP 都没有。五个问题叠加，逐条拆：

- **改动状态总览**（2026.8.14 更新）：五个问题里**代码层面一个都没修**，只有 §7.14 的终止条件是**硬性代码改动**（真会停，兜底"空烧一整晚"的后果）。其中**问题一/三/四**靠 program.md §6 的冻结清单做**软性抑制**（program.md 全文作为"研究议程"嵌入 agent.py 的系统提示词，agent.py:111 + 878，模型能看到），**问题二/五连软约束都没有**。逐条状态见下表，细说在各问题里：

  | 问题                              | 状态          | 抑制类型                                                                                      | 没改的原因                                                                                                     |
  | --------------------------------- | ------------- | --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
  | 一 weights 陷阱 / 假 KEEP         | 🟡 有改动     | **软性**：§6 冻结"换模型规格/换初始权重"                                                      | 正式解法 = agent.py 支持模型 JSON 传 `weights` 字段，涉及 JSON schema + run_experiment 改造，功能开发未落地    |
  | 二 warm-start 伪增益 / 0.002≈噪声 | ❌ 没改       | —                                                                                             | verify_noop 每轮 KEEP 前要多跑一次 no-op 对照训练，proxy 预算 ~翻倍，成本权衡未做                              |
  | 三 惰性参数簇                     | 🟡 根因已实锤 | **软性**：§6 列"惰性参数，别再当实验面"；根因 = auto 优化器硬覆盖 lr0/momentum/warmup_bias_lr | 硬修方案已定（proxy 强制 optimizer=sgd + §6 改写），待落代码；lrf/warmup/copy_paste 非死参数，代理模式效应微弱 |
  | 四 防重复失效                     | 🟡 有改动     | **软性**：§6 把 weight_decay/box/dfl/mixup 移入"已穷尽"                                       | 硬去重（agent.py 开工前扫 results.tsv 建 (参数,值) 集合）规则要设计，未实现；清单外的组合仍会重复              |
  | 五 ERROR 乱加参数                 | ❌ 没改       | —                                                                                             | 无参数白名单/未知参数校验；危害已被 §7.14 兜底（ERROR 连片计入"无一 KEEP"会早停），优先级低                    |

- **问题一（最严重）：exp01"yolov8l.pt"是假 KEEP——weights 被强传覆盖，"换模型规格"从来没跑过**。
  - **铁证**：本轮 exp01 的指标（0.5952 + 每类 AP50）与**上一轮 exp01"lr0=0.008"逐字节完全相同**。yolov8l 架构 + yolov8l 权重不可能和 yolov8m 微调跑出 4 位小数全等 → **两轮的超参改动其实都没生效**，跑的都是同一个东西：baseline_proxy 权重 + 默认配置 + 12 轮。
  - **原因**：`run_experiment` 每轮固定传 `--weights <current_best>`（CLI），argparse 命令行优先于 train.py 里的 default → 模型改 `--weights` 的 default 永远被覆盖。
  - **后果**：那 +0.0021 不是 yolov8l 的功劳，是"在同一个 256 张 proxy val 上再多训 12 轮"的白送增益（warm-start 伪增益）。单调改进链从第一环就锚在伪基线上，后面 99 轮都在跟这个假基线较劲。
  - **判别**：声称"换模型规格/换初始权重"的轮次，指标却与旧 KEEP 逐字节全等（本轮 exp06/11/12/27/29/34/45/50/61/67/77/83/93/99 全是 yolov8s/m/x/COCO，全落在 0.5932）。
  - **现状（🟡 软性抑制，代码未修）**：program.md §6 已把"换模型规格/换初始权重"标 ⚠️ 冻结（作为议程喂给模型，能约束它别再试）；**正式解法未落地**——agent.py 每轮仍强传 `--weights <current_best>`（agent.py:463），模型 JSON 无 `weights` 字段，模型真试了仍是静默 no-op。没改原因：动 JSON schema + run_experiment 是功能开发，暂以冻结清单软挡。

- **问题二：warm-start 伪增益 + 0.002 阈值≈噪声**。
  - no-op 微调 baseline_proxy（默认配置）就给 +0.0021（恰好 ≥0.002 过线 KEEP）；而 no-op 微调 exp01 权重又掉到 0.5932。0.002 在 256 张 proxy val 上≈噪声，gate 的 0.002 门槛在这种粒度下接近掷硬币。
  - **现状（❌ 没改）**：无 verify_noop 对照，gate 阈值仍 0.002，256 张 proxy val 上的 0.002 仍≈噪声。没改原因：每轮 KEEP 前多跑一次同 init 的 no-op 对照训练 ≈ proxy 预算从 ~5 分钟翻倍到 ~10 分钟/轮，成本权衡后未做。缓解：本次重启删 `baseline_proxy.txt` 重训，甩掉了 exp01 那个假基线锚点，但 warm-start 伪增益这个机制还在。

- **问题三：惰性参数簇（32 轮逐字节 0.5932）——根因已实锤：auto 优化器硬覆盖**。
  - momentum×6 / dropout×6 / warmup_bias_lr / lrf / copy_paste / yolov8s·m·x·COCO 权重轮全部落在 0.5932。
  - **铁证（2026.8.14 读 8.4.115 源码 `engine/trainer.py:1093` `build_optimizer`）**：train.py 的 `--optimizer` 默认 None → 交给 ultralytics **auto 模式**。auto 分支（trainer.py:1120-1121）硬编码：
    ```python
    name, lr, momentum = ("MuSGD", 0.01, 0.9) if iterations > 10000 else ("AdamW", lr_fit, 0.9)
    self.args.warmup_bias_lr = 0.0
    ```
    **lr0 / momentum / warmup_bias_lr 被无条件覆盖**，与模型改没改 train.py 的 default 无关。proxy 场景自动选 **AdamW**，真实 lr0 被重算成 `round(0.002*5/(4+nc), 6)`（nc=5 → **0.001111**），train.py 里 lr0=0.008 全程没生效；momentum 恒为 0.9，改 0.9 还是 0.95 是同一场训练。
  - **逐参数定性**：`momentum / lr0 / optimizer / warmup_bias_lr` = auto 覆盖，**结构性 no-op**；`dropout` = 检测模型 head 不接线（引用全在 SAM 系列），结构性 no-op（⚠️ 2026.8.17 更正：此定性只对 auto 时代成立；sgd 时代 exp25 实测 +0.0010 真实效应，见 §10.2，已重新开放）；`label_smoothing` = 8.4.115 已弃用，ultralytics 收下后打警告并丢弃（见问题六附注），结构性 no-op；`lrf / warmup_epochs / copy_paste` = 源码里确实被 `_setup_scheduler`（trainer.py:245-251）和数据增强消费，**不是死参数**，但代理模式（12 轮 + 从收敛权重续训 + 4 位小数报告）下效应在噪声以下。
  - **为什么另一半生效**：auto 只碰 lr0/momentum/warmup_bias_lr。weight_decay 走优化器权重组（trainer.py:1153）、box/dfl/cls 走损失函数、fliplr/scale/translate 走数据增强——全部绕开 auto，所以指标各不相同。
  - **顺带解开的旧账**：exp01"lr0=0.008 / 0.005 / 0"系列假 KEEP 不全是问题一 weights 陷阱的锅——lr0 在 auto 下改多少都无效。那条链是**两个陷阱叠加**（weights 强传 + auto 覆盖 lr0）。
  - **现状（✅ 2026.8.14 已实装）**：① train.py proxy 分支强制 `--optimizer sgd`（显式传 --optimizer 则不强制）——lr0/momentum 从此真实生效，学习率回到显式值（不再是隐藏的 0.001111）；② program.md §6 已按此机制改写：lr0/momentum 移出"惰性"、标为**新实验面**（此前从没真测过），dropout/copy_paste 保留惰性；③ 换优化器族仍不建议（§7.9 已更正为幻觉）。

- **问题四：防重复失效，重复比 34 轮更凶**。
  - weight_decay ×7、yolov8s/m/x/COCO ×9、box ×6、dfl ×6、mixup ×7、dropout ×6、momentum ×5。§7.13 的 results_tail(15) + prompt 防重复指令**没拦住**——它在"新方向"内部照样换措辞重复（weight_decay 每次换个说法但值都是 0.001）。
  - **现状（✅ 2026.8.14 已实装 progress.md 记忆）**：按 mentor 建议做轻量记忆——agent.py 每轮把模型自记的 note（JSON 新增 `note` 字段）+ 该轮 mAP/verdict 追加进 `progress.md`（已 gitignore，REVERT 的 git reset 不抹掉），build_user 每次先把 progress.md 尾部 120 行喂给模型 → 模型能看到"自己之前到底试过什么"，根治"只喂 3 轮记不住"的根因。results.tsv 原始日志只喂最近 3 行 + 议程"已穷尽"清单继续拦。**硬去重（(参数,值) 查重）仍未实现**——prompt 级抑制对"清单外新值换措辞"仍兜不住，优先级低。

- **问题五：ERROR 轮增多（模型输出退化）**：9 ERROR = diff 超限 ×2（28 / 124 行）、JSON 解析失败 ×6、无效参数 fl_gamma 训练失败 ×1。模型开始加 train.py 里**不存在的参数**（copy_paste / multi_scale / freeze / fl_gamma）：有效的生效了但全 REVERT（multi_scale / freeze）、无效的报错（fl_gamma）、惰性的无变化（copy_paste）。
  - **现状（✅ 2026.8.14 已实装，后经问题六修正）**：双保险。① 软性合法参数表——agent.py `valid_train_args()` 与 ultralytics DEFAULT_CFG 求交集后喂进 prompt，明令"只调白名单、严禁新增 argparse 参数"；② 硬兜底——train.py 转发给 `YOLO().train()` 前用 `hasattr(DEFAULT_CFG, k)` 过滤（⚠️ 原写法 `k in DEFAULT_CFG` 有 bug，见问题六），模型私自新增的参数（fl_gamma / anchor_t 类）直接丢弃、不再 ERROR，最多变 REVERT。

- **问题六：`k in DEFAULT_CFG` 在 8.4.115 上恒 False，把所有参数过滤光（2026.8.14 实装当场踩坑）**。
  - **现象**：baseline 训练"成功"退出却找不到产物，`runs/detect/train/args.yaml` 显示 `data: coco8.yaml / optimizer: auto / epochs: 100 / name: train / project: null`——**纯默认参数，连数据都变成 ultralytics 自带的 coco8 演示集**，全在默认目录 `runs/detect/train`。
  - **原因**：8.4.115 的 `DEFAULT_CFG` 是 `ultralytics.utils.IterableSimpleNamespace`，对它写 `'data' in DEFAULT_CFG` 永远返回 False（`in` 走的是它的迭代协议，不是键查询）。问题五新加的"硬兜底"过滤 `k in DEFAULT_CFG` 因此把 data/epochs/name/optimizer/sgd 强制……**全部**扔掉，`train()` 被以空参数调用 → coco8 默认训练。同一 bug 也悄悄把 agent.py `valid_train_args()` 的合法参数表清空。
  - **验证**：`python -c "from ultralytics.cfg import DEFAULT_CFG; print('data' in DEFAULT_CFG, hasattr(DEFAULT_CFG,'data'))"` → `False True`。
  - **修复（✅ 已实装）**：train.py 过滤与 agent.py `valid_train_args()` 全部改用 `hasattr(DEFAULT_CFG, k)`（对 SimpleNamespace 语义正确）。⚠️ 若仍要给 8.4.115 写"键在不在"的判断，一律用 `hasattr`，别用 `in`。
  - **附注（2026.8.14 服务器实测）：`label_smoothing` 是 8.4.115 的弃用即弃死参数**——它不在 `DEFAULT_CFG`（hasattr=False），也不在 `get_cfg(DEFAULT_CFG)` 的键集；手动 override 会打一条 `'label_smoothing' is deprecated` 警告后**不写入**结果 namespace（`get_cfg(...).label_smoothing` 直接 AttributeError）。即 ultralytics 收下它、发警告、然后丢掉，**训练完全不受影响**。老代码转发 `label_smoothing=0.1` 从未报错就是这个原因；exp05 的 +0.0021 KEEP（曾以为是它的功劳）实际是 warm-start 噪声。处置：已从 agent.py 白名单剔除（valid_train_args 的 hasattr 交集也会自动排除它）、train.py 删除 proxy 默认值（死代码）、保留 argparse 入口仅为"模型真传了 → 被过滤 → REVERT 而非 ERROR"。

- **附加结论（当时：别放宽 gate；2026.8.17 已被人类决策覆盖，见 §10.7）**：全场最高 0.5983（fliplr=0）也只是净增 +0.0031 且 no_vest 回撤 0.022 **差 0.002** 被否；weight_decay=0.001 是 0.5958（+0.0006 <0.002 且 no_vest 回撤 0.032）。**gate 没卡错**——真正值得晋升的方向就这两个（fliplr=0、weight_decay=0.001），走 §8 全量复验，~~而不是放宽阈值~~（v4 起 gate 已放宽，见 §10.7）。

- **问题七：同一个参数被预检连拦 20+ 轮的死循环（2026.8.17 v4 曝光，修复见 §10.8）**。
  - **现象**：weight_decay 一参数吃掉 v4 里 22 个 ERROR（1 diff + 5 去重 + 16 no-op，占全部 ERROR 38%）；日志里"已真跑过/没改到生效参数"反复出现，模型却一直换值重试。
  - **根因**：不是模型傻，是 harness 喂给它的长期记忆坏了——① `append_progress` 用 `==expNN` 匹配成功轮行名 `expNN_slug_eval`，永远落空，**progress.md 成功轮 verdict 全空**（模型误以为 exp03 的 weight_decay=0.001 没真测过，实际 REVERT 了）；② 提示词只喂 results.tsv 尾 3 行，历史裁决看不到；③ no-op 报错不点名"这值=默认值"；④ 去重只挡完全相同的 (参数,值)。
  - **修复（✅ 已实装 agent.py）**：progress.md 裁决镜像前缀匹配修复；新增 `verdict_table()` 喂全量裁决；`noop_diagnostic()` 点名默认值；`bump_blocked/is_blocked` 同参数族 ≥3 次预检拦截整族拉黑；声称-实际交叉核对升级为硬拦截。详见 §10.8。

---

### 7.16 旧版本同名 run 目录导致假评测（v5 事故，2026.8.18 定案）

- **现象**：v5 隔离扫描 8 个高分轮（0.5779~0.5932）全是假评测。冷 yolov8l 12 轮 proxy 的天花板 ~0.49（其余 88 轮全在 0.4221~0.4915），0.59 物理上不可能；且 6 个与历史版本**同名**轮次字节级完全一致（mAP50-95 + 5 类 AP50 全同），v5 内部还有 4 对字节级相同轮（proposals 证明配置确实只差一个参数，确定性训练不可能产出相同结果）。
- **原因**：不同版本 slug 同名 → 服务器 runs/ 残留 v1~v4 的 `expNN_slug/`；v5 训同 slug 时 ultralytics 自增写出 `<name>-2`，而 agent.py `find_output`（agent.py:41）**精确查名**返回**旧目录** `expNN_slug/weights/best.pt` → 评测旧暖模型 → 假 KEEP；v5 真训的冷模型（~0.47）被晾在 `-2` 目录里从没被评测。eval 目录同理（`expNN_slug_eval-2` 存在时读到旧 `eval_metrics.txt`）——**weights 和 metrics 两层同时污染**。
- **同一物理暖模型在多版本间流转**：签名 `fire 0.9143 / helmet 0.9917 / no_helmet 0.9349 / no_vest 0.9279 / vest 0.9826`（mAP 0.5932）出现在 v1 exp03/exp59、v3 exp25、v4 exp70、有问题的 exp02、v5 exp59，且各版本基线还不同（0.5952/0.5961/0.5997）——热启动链"同一模型反复评测"的老毛病（§4.4 机制拆解）与残留目录同根。
- **服务器实测（2026.8.18）**：`ls` 见 `exp59_dropout_0` 与 `exp59_dropout_0-2` 成对；`md5sum` 两者 best.pt 不同（73d5b0bb vs 22edf18c），被评测的是 base（旧暖模型 0.5932），`-2` 才是 v5 真训的冷模型。
- **解决（v6 已实施，§10.10）**：换 init / 换版本前归档并 `rm -rf runs/`；删干净 `results.tsv / state.json / progress.md / current_best.txt / baseline_proxy.txt`。
- **预防（待办，未落地）**：`find_output` 发现 `<name>-2` 兄弟目录应直接 ERROR 而非静默读旧模型（人类决定 v6 先正常跑，靠"换版本前清 runs"纪律兜底）。

**白话版：exp59 到底发生了什么（2026.8.18 补）**

agent 每轮 = 训练一个模型 → 按名字找它的文件 → 评测它。"假评测" = 第二步找错了名字：

1. 服务器上本就留着 v1 的同名目录（v5 开跑前没清 runs/）：`runs/detect/runs/detect/exp59_dropout_0/weights/best.pt` ← v1 旧暖模型（成绩 0.5932）
2. v5 第 59 轮（dropout=0.3）也用 `--name exp59_dropout_0` 训练。ultralytics 见同名已存在，自动把新目录改名为 `exp59_dropout_0-2`：`runs/detect/runs/detect/exp59_dropout_0-2/weights/best.pt` ← v5 本轮真训的冷模型（~0.47）
3. 训练完 `find_output("exp59_dropout_0")` **精确查名**命中第一个 → 返回 `exp59_dropout_0/weights/best.pt`（v1 旧模型），从不返回 `-2`
4. evaluate.py 拿这个 v1 旧模型跑同一套评测 → 0.5932 写进 results.tsv → gate KEEP

结论：0.5932 是 v1 那个旧模型的老成绩，不是本轮训练的产出；v5 真训的冷模型（~0.47）从没被评测过。
服务器实测：`md5sum` 两者 best.pt 不同（73d5b0bb vs 22edf18c），被评测的是 base（旧暖模型）。
字节级铁证：v5 exp59 的 mAP+5 类 AP50 与 v1 exp59 完全一致——种子 0 确定性下，同一评测输出 ⟺ 同一个模型文件。

---

## 8. 晋升流程（实验 → 全量 → holdout 终审）

1. 早上从 `results.tsv` 挑 mAP50-95 最高的 **top-3**，看 tag 列的假设是否站得住、diff 是否干净
2. **全量复验**：用对应实验的权重跑全量训练（不传 `--proxy`，约 1.6h/次）
3. **holdout test 终审**：用 `holdout.py` 割出的 test 集（162 张）评测，循环全程没见过它，防过拟合
4. 人拍板后落盘

> proxy 指标只用于排序；proxy 上赢、全量上输是常态，所以晋升复验不可省。

---

## 9. 下一步（未决）

- ✅ 已落地（§7.14）：`agent.py --no-keep-limit 20`（默认 20）——连续 20 轮无一 KEEP（REVERT/ERROR 都算）自动停 + 自动写 `summary.md`。§7.13 的 34 轮全 REVERT（连续 33 次无 KEEP）和 100 轮全 REVERT 都是因为它没写进代码、只能人工停（⚠️ 2026.8.17 v4 起默认改 None = 禁用早停，仅显式传参才启用，见 §10.7）
- ✅ 已落地（2026.8.14 §7.15 问题三）：train.py proxy 分支强制 `--optimizer sgd`——lr0/momentum 真实生效（学习率从隐藏的 0.001111 回到显式值）；program.md §6 惰性清单已改写，lr0/momentum 变新实验面。**⚠️ 部署时要删 baseline_proxy 相关文件、强制用 sgd 重训 baseline**，否则新旧基线（AdamW vs sgd）不可比
- ✅ 已落地（2026.8.14 §7.15 问题四）：progress.md 模型自记记忆——agent.py 每轮追加一行（note + mAP + verdict），prompt 每次先喂 progress.md 尾部 120 行。
- ✅ 已落地（2026.8.14 §7.15 问题五）：fl_gamma 类 ERROR 双保险——agent.py 软性合法参数表（DEFAULT_CFG ∩ 白名单喂 prompt）+ train.py 转发前 `DEFAULT_CFG` 过滤兜底
- ✅ 已落地（2026.8.14 §7.10）：双前缀定案为正确布局——find_output 双前缀优先 + train.py `resolve_weights` 路径兜底，exp19/20 类 FileNotFoundError 不再复现（`resolve_weights` 兜底 2026.8.18 已删；双前缀定案仍有效，find_output 现只查嵌套布局）
- ✅ 已落地（2026.8.17 v4）：硬去重——agent.py 在 apply 前比对 proposals/ 里本轮已真跑过的 (参数,值)，重复直接拦下记 ERROR（能抓 warmup_bias_lr=0.05×3 / lr0=0.012×2 / scale=0.9×2 这类换措辞重复）；progress.md 的"清单外新值换措辞"漏洞已堵。细则 §10.6
- ✅ 已落地（2026.8.17 v4）：weight_decay 死循环四层修复——append_progress 前缀匹配 bug / verdict_table 全量裁决表 / noop 报错点名默认值 / 参数族 ≥3 次整族拉黑（§10.8）
- ✅ 已落地（2026.8.17 v5）：**隔离扫描 `--sweep` + `--init-weights yolov8l.pt`**——每轮固定 init 起跑、对比基线全程冻结（KEEP 不前移），从机制上绕开 warm-start 伪增益（§10.9 / §4.4）
- ⏳ **运行中**：v5 隔离扫描正在服务器跑（`--rounds 100 --sweep --init-weights yolov8l.pt`）。**看效果盯三件事**：① 每轮净增（相对固定 init 基线）KEEP 数是否明显比 v4 健康；② 是否扫出 mAP50-95 超过 0.5997 的配置（yolov8l 起跑后潜力未知）；③ mAP50-95 数值（~0.4）别跟旧 run 比。
- 🟡 部分解决（§7.15 问题一）：换初始权重实验已由 `--sweep`（operator 级）接管；**模型级**改 weights 仍未修（JSON 加 `weights` 字段未落地）——模型照样别碰 weights，换 init 找 operator
- 🟡 降级（§7.15 问题二）：verify_noop 对照没做，但隔离扫描从机制上消除了 warm-start 混淆（每轮固定 init）；若 v5 想进一步排除"代理随机性"，再考虑 verify_noop
- 晋升候选（v4 结论，§10.8）：**scale=0.9**（v4 exp05 KEEP，干净基线复现 +0.0064）是当前最强候选 → §8 全量复验；**hsv_h=0.01**（exp87，0.6003，+0.0006 差 0.0004 没过线）也可复验。~~fliplr=0 / weight_decay=0.001~~ 已由 v4 裁决关闭（fliplr=0 在 sgd 下 0.5941 REVERT；weight_decay=0.001 no_vest 回撤 0.030 超限 REVERT，且 0.0005 = 默认值属 no-op）
- top-3 晋升是否自动化（目前人肉跑全量）
- ~~是否把 `label_smoothing=0.1`（exp05，曾 KEEP）作为新循环首选候选~~ **已否决（2026.8.14）**：8.4.115 弃用即弃，该 KEEP 是 warm-start 噪声，见 §7.15 问题六附注
- ⚠️ 待补：v5 跑完后，隔离扫描的 KEEP 配置是否仍按 §8 走全量复验（yolov8l 起跑的代理增益要在全量数据上复核）

---

## 10. 版本管理（版本历史 · 变更 · 结果 · 问题归档）

> 定位：把**每一次投入运行的版本**记成 changelog——「这一版改了啥 / 上一版跑出啥结果 / 上一版暴露了哪些问题」，接手人一眼看到"当前在哪个版本、上次死在哪个坑"。每投入一个里程碑就在 §10 加一条，改动手册/议程/文档本身不算开新版本。
>
> 开新版本判据（与 §4.3 对齐）：动过 `agent.py` / `train.py` 默认行为 / `gate.py` / `evaluate.py` / 数据口径（proxy 采样 / 类别编号 / 评测方式）。只加文档、只加实验、只调议程文字 → 仍算当前版本。

### 10.1 版本速查表

| 版本             | 日期       | 本次改动（相对上一版）                                                                                                                                                                                                                                                                                                                                                                                                                         | 本版一轮结果                                                          | 本版暴露的问题                                                                                                                     | 状态               |
| ---------------- | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------ |
| v1               | 2026-08-13 | autoresearch 循环初版上线（baseline + 34 轮）                                                                                                                                                                                                                                                                                                                                                                                                  | 34 轮：仅第 1 轮 KEEP，其后 33 轮全 REVERT                            | no-op 无效改动 + 重复假设（§7.13）                                                                                                 | 已归档             |
| v2               | 2026-08-14 | §7.13 修复落地（results_tail(15) / save_proposal / §6 已穷尽清单）                                                                                                                                                                                                                                                                                                                                                                             | 100 轮：exp01 一轮 KEEP（实为假），90 REVERT + 9 ERROR                | §7.14 终止条件没写进代码 + §7.15 五问题 + §7.9 幻觉更正 + §7.10 双前缀定案 + §7.15 问题六 `in` vs `hasattr` bug                    | 已归档             |
| v3               | 2026-08-14 | ① §7.14/§7.15 修复落地（auto-stop / optimizer=sgd / progress.md / valid_train_args+hasattr / 双前缀路径兜底）② §6.1 补全 `--box/--cls/--dfl` 三项损失权重定义 ③ 新增本节 §10                                                                                                                                                                                                                                                                   | 29 轮：1 KEEP（exp09 perspective=0.0005→0.5961）+ 26 REVERT + 2 ERROR | §10.6：exp12 假设与代码脱节（改默认值 no-op）、exp01/06 格式化噪音撑爆 diff、warm-start 伪增益（scale 初始依赖）、proposals 混 run | 已跑完             |
| v4               | 2026-08-17 | ① agent.py：proposals 归档（每 run 开始只留本轮 exp）+ no-op 预检 + 硬去重（(参数,值) 查重拦重复）② §3 补两条纪律（假设与代码必须一致 / 只动目标参数那行）③ §6 修正：dropout 非死参数、scale 家族证伪、weight_decay=0.001 为 sgd 下唯一未测方向 ④ 人类决策：放弃 exp09 KEEP、从五类初始权重全新开跑（perspective 回 None）⑤ 本节 §10.6 ⑥ gate 放宽（min-gain→0.001、ap50-floor→0.03）⑦ 禁用无 KEEP 早停（--no-keep-limit 默认 None）｜见 §10.7 | 100 轮 = 2 KEEP / 41 REVERT / 57 ERROR（§10.8）                       | §10.8：weight_decay 死循环（一参数 22 ERROR，根因 A-D 四层）、假设与代码脱节、模型违背 agenda、议程文本过期                        | 已跑完             |
| **v5（已归档）** | 2026-08-17 | ① 隔离扫描模式 `--sweep` + `--init-weights yolov8l.pt`（每轮固定 init，不走 current_best 热启动链）② 对比基线全程【冻结】（KEEP 不前移，每轮跟同一个固定参考比）③ `resolve_init_weights` 修静默 FiveClassesV4 兜底 bug ④ `ensure_baseline` 增 force_rebuild（换 init 自动重建基线）⑤ program.md §6 顶部加"mAP50-95 ~0.4 不可比"硬提示 ｜见 §10.9                                                                                               | 100 轮 = 49/44/7；8 个高分轮全假（§10.10）                            | 旧 run 目录残留→假评测（§10.10/§7.16）                                                                                             | 已归档（结果作废） |
| **v6（已归档）** | 2026-08-18 | ① agent.py `--rounds` 默认 100→50 ② train.py defaults 重置为 ultralytics 默认（全 None，清 v5 假 KEEP 攒出的 dropout=0.35 等）③ 换基线：归档并删除 runs/ + 全部状态文件，baseline 从 yolov8l.pt 重建 ｜§10.10                                                                                                                                                                                                                                  | 50 轮 = 4 KEEP / 18 REVERT / 28 ERROR（24 轮 = API 重试耗尽，exp26-50 全灭）；基线 0.4601→最终 exp12_shear_5 = 0.4644             | API 故障截断 + exp01 dropout=0.1 与基线逐字节全等（检测头无接线，死参数再次实锤）                                              | 已归档（旧任务收官） |
| **v7（当前）**   | 2026-08-24 | ① **任务切换**：5 类安全帽 → 4 类结构损伤（merged_yolo_zh，301 张按视频分组切分 70/15/15）② 新预算锚点（50ep / 640 / batch32 / patience10；baseline 120ep 训透）③ 初始权重改 yolov8n.pt 官方预训练（热启动链——用户指定模式）④ gate 重定标 0.005 / 0.05 ⑤ API 重试 3→8 次 ⑥ program.md 整体重写 ｜见 §11 / `autoresearch新周期执行方案.md`                                                                                                                        | 未开跑                                                                | —                                                                                                                                  | 待启动             |

### 10.2 v2（上一版）一轮结果：100 轮，真 KEEP = 0

数据源：`results.tsv`（100 轮，现已被 §4.2 清理；明细归档见 §7.15 与 `有问题的results.tsv`）。

- **100 轮 = 1 KEEP + 90 REVERT + 9 ERROR**。唯一 KEEP 的 exp01（0.5952）是**假 KEEP**（§7.15 问题一：weights 被 CLI 强传覆盖，跑的是 baseline 默认配置），**实际真 KEEP = 0**。
- **32 轮逐字节 0.5932**（惰性/no-op 簇，§7.15 问题三）：momentum / dropout / warmup_bias_lr / lrf / copy_paste / yolov8s·m·x·COCO 权重轮全部落在同一份 4 位小数全等数字——根因是 auto 优化器硬覆盖 lr0/momentum/warmup_bias_lr，改动根本没进训练。
- **成簇重复**（§7.15 问题四）：weight_decay / box / dfl / mixup / dropout / momentum / 模型规格各被反复重试 5~9 次，results_tail(15) + 防重复指令没拦住。
- **9 ERROR**（§7.15 问题五）：diff 超限 ×2、JSON 解析失败 ×6、无效参数 fl_gamma 训练失败 ×1。
- **唯二接近 KEEP 的晋升候选**（§7.15 附加结论）：`fliplr=0`（0.5983，净增 +0.0031 过①但 no_vest 回撤 0.022 差 0.002 被否）、`weight_decay=0.001`（0.5958，+0.0006 <0.002 且 no_vest 回撤 0.032 被否）——走 §8 全量复验，**别放宽 gate**。

### 10.3 v2（上一版）暴露的问题（细说见 §7.x）

| 出处         | 问题一句话                                                                                           | 落地状态                                                                                                                       |
| ------------ | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| §7.14        | 终止条件只写在议程文字里、代码没实现 → 100 轮空烧一整晚                                              | ✅ 已修：`--no-keep-limit 20` auto-stop + 自动写 `summary.md`                                                                  |
| §7.15 问题一 | exp01"yolov8l"假 KEEP：run_experiment 每轮 CLI 强传 `--weights current_best`，"换模型规格"从没真跑过 | 🟡 软性冻结（§6 标注 ⚠️）；正式解法（JSON 加 `weights` 字段）未落地                                                            |
| §7.15 问题二 | warm-start 伪增益：no-op 微调白送 +0.0021 ≈ 0.002 阈值 ≈ 256 张 proxy val 上的噪声                   | ❌ verify_noop 对照未做（proxy 预算 ~翻倍，成本权衡未做）                                                                      |
| §7.15 问题三 | auto 优化器硬覆盖 lr0/momentum/warmup_bias_lr → 惰性参数簇（真实 lr0 恒为隐藏的 0.001111）           | ✅ 已修：train.py proxy 强制 `optimizer=sgd`                                                                                   |
| §7.15 问题四 | 防重复失效，重复比 34 轮更凶（results_tail(15) 拦不住清单外换措辞）                                  | ✅ 已修：progress.md 模型自记记忆 + agent.py 硬去重（proposals/ 里本轮已真跑过且 (参数,值) 相同的提案直接拦下记 ERROR，§10.6） |
| §7.15 问题五 | 模型乱加 train.py 里不存在的参数（copy_paste / multi_scale / freeze / fl_gamma）→ 9 ERROR            | ✅ 已修：valid_train_args 白名单 + 转发前 `hasattr` 过滤兜底                                                                   |
| §7.15 问题六 | `k in DEFAULT_CFG` 恒 False，把 data/epochs/name/optimizer 全过滤 → 实际跑成 coco8 默认训练          | ✅ 已修：全部改用 `hasattr(DEFAULT_CFG, k)`（对 IterableSimpleNamespace 语义正确）                                             |
| §7.9 更正    | "换优化器族必崩 0.593→0.175" 是幻觉，三份日志里从无 optimizer 相关轮次                               | ✅ 已更正为幻觉；且 proxy 已强制 sgd，换族仍不建议                                                                             |
| §7.10 定案   | 训练产物双前缀 `runs/detect/runs/detect/` 是正确布局，不是 bug                                       | ✅ find_output 双前缀优先 + train.py `resolve_weights` 路径兜底（`resolve_weights` 2026.8.18 已删，定案仍成立）                |

### 10.4 v3（这一次的改动）变更明细

1. **§6.1 补全 `--box / --cls / --dfl` 三项损失权重定义**（本会话）：一行拆成三行，写明各自主加权损失（CIoU / BCE / DFL）、默认值（7.5 / 0.5 / 1.5）、管的什么事（框准 / 类对 / 边紧）、所属路线（定位 / 分类），并加"总损失 = `box·L_CIoU + cls·L_BCE + dfl·L_DFL`"说明；实测列按 100 轮 results.tsv 更新——box / dfl 从"未试"改为"已穷尽 ★"。
2. **根目录镜像**：根目录 `D:\CodeBase\helmet_detection\autoresearch运维手册.md` 已同步同一 §6.1 改动；**建议以本子目录这份为准，根目录那份只做镜像**。
3. **新增本节 §10 版本管理**（本会话）。
4. **v2 问题修复的代码落地**（§7.14 / §7.15，随 v3 一并生效）：auto-stop、optimizer=sgd、progress.md、valid_train_args+hasattr、双前缀路径兜底。

### 10.5 v3 部署提醒（强制 sgd 之后）

- **新旧基线不可比**：v2 的 baseline 是 auto→AdamW 时代训的，v3 强制 sgd 后必须**删 `baseline_proxy.txt` 等 baseline 相关文件、用 sgd 重训 baseline**（§9 备注），再开新一轮，否则 gate 拿 AdamW 基线比 sgd 实验，全部失真。
- **未落地待办继续挂 §9**：`weights` 字段（问题一）、verify_noop（问题二）。（硬去重已在 v4 落地，§10.6）
- **晋升候选不受本轮影响但需复核**：`fliplr=0` / `weight_decay=0.001` 都是 auto→AdamW 时代测的，换 sgd 后如需代理复核再确认（§9）。

### 10.6 v3（上一版）29 轮结果（proposal 逐份核验）

数据源：`results.tsv` + `proposals/exp01-29.py`（本轮 agent 每轮真实编辑的存档，与服务器一致）。核验方式是"**文件说了算**"：不认 tag / hypothesis 的文字，只认 expNN.py 里 argparse default 到底改了什么。

> ⚠️ **2026.8.17 人类决策：exp09 的 KEEP 已放弃**，v4 改为从 FiveClassesV4 重训基线、轮次从 exp01 重计（train.py 回 perspective=None、`baseline_proxy.txt` 重建）。
> 放弃原因：本轮所有数字都在 12 轮 warm-start 轨迹上测得，0.002 阈值≈256 张 proxy val 的噪声（§7.15 问题二），
> 需要从干净基线重测确认 perspective=0.0005 是否复现；v4 议程已把 perspective 改回"待验证候选"（program.md §6 顶部注）。

- **29 轮 = 1 KEEP + 26 REVERT + 2 ERROR**。唯一 KEEP = **exp09 `perspective=0.0005` → 0.5961**（净增 +0.0038），本轮基线 0.5923，全场最高是 exp05 `scale=0.9` → 0.5987（+0.0064，但 no_vest 回撤 0.020 卡在浮点边界被否，且见下 scale 假象）。
- **0.5922 簇的本质（核验后修正）**：不是"4 轮 no-op"，而是 **exp12（no-op）+ exp17 / exp19（真改但零效应）+ exp20（no-op）** 三色混合：
  - exp12 tag 声称"momentum=0.95"，代码实际只把 `warmup_bias_lr` 改成默认值 0.1 → **假设与代码脱节**，整轮白烧（新失败模式 A）。
  - exp17 `cos_lr=True`、exp19 `lrf=0.05` 是真改动，结果却与"不改"逐字节全等 → 这两个参数在 12 轮 warm-start 代理下**零效应**，已并入 §6 惰性清单。
  - exp20 `warmup_epochs=3` = ultralytics 默认 3.0 → 铁 no-op。
- **0.5928 簇**（exp14/18/23，`warmup_bias_lr=0.05`×3）：三次可复现的 +0.0006，是这批里唯一真实小效应，但远低于门控阈值。
- **dropout 不是死参数**（修正 §6 旧结论）：exp25 `dropout=0.1` → 0.5932，与同 init 的 0.5922 参考逐类不同（+0.0010 真实效应），只是太小。旧版"检测头没接线"作废。
- **scale=0.9 增益是 warm-start 依赖的假象**：从原始基线 +0.0064（exp05）、从 perspective 基线却 −0.0084（exp15）——同一参数换基线就翻盘，**不再作为晋升候选依据**（可全量复验但期望低）。
- **2 ERROR = 格式化噪音**（新失败模式 B）：exp01 / exp06 都是"改一个小参数 + 顺手删 docstring / 删 `# ----` 注释 / 挪 import"，diff 被撑到 31 / 46 行 → gate 判 ERROR，整轮报废。§3 已加纪律：只动目标参数那一行。
- **proposals 混 run 问题**（用户报告）：服务器 proposals/ 里混着上一轮 100 epoch 的 exp30-100 遗留 + 本轮 exp01-29 覆盖。根因：轮次号全局递增、跨 run 复用，`save_proposal` 每次覆写同名文件。

**v4 对应修复（随 agent.py 一并部署）**：

- **proposals 归档**：新 run（round==1）开始时，`archive_old_proposals()` 把 proposals/ 顶层所有 `exp*.py` 挪进 `proposals/archive/<时间戳>/`，之后顶层**只会有本轮产生的 exp**——"exp 数 = 本轮轮数"成立。
- **no-op 预检**：apply 前用 AST 解析 train_py 的 argparse default，None→DEFAULT_CFG 解析成实际生效值，与当前基线比对；**改不到任何实际生效参数直接拦下记 ERROR，不烧 GPU**（能抓 exp12 / exp20 这种"改成默认值"）。⚠️ 依赖服务器装有 ultralytics 才能取到 DEFAULT_CFG。
- **硬去重**：同一 (参数,值) 组合（且 ≠ ultralytics 默认、≠当前基线）在本轮已真跑过（results.tsv 里 KEEP/REVERT）→ 直接拦下记 ERROR。exp12/15/18/23/27/28 这 6 轮若发生在 v4 会被拦，29 轮可省 6 轮 GPU。
- **部署前核对**：服务器上 agent.py 若与本机 8.14 版有出入，先 diff 再覆盖（覆盖前可留备份）；train.py / program.md / 手册同步上传。

### 10.7 v4 运行前改动：gate 放宽 + 禁用无 KEEP 早停（2026.8.17）

**人类决策**（显式覆盖 §7.13 / §7.15 附加结论里"别放宽 gate"的建议）：

1. **gate 阈值放宽（温和档）**：`--min-gain` 0.002 → **0.001**，`--ap50-floor` 0.02 → **0.03**，`--max-diff-lines` 保持 20（gate.py 默认值已改；program.md §5 / 托管方案 §2.2 同步）。
   - 动机：v3 的 29 轮只有 1 次 KEEP，体验是"跑一晚没几次 KEEP"；放宽后 dropout（+0.0010）、scale（+0.0064 但 no_vest 回撤 0.020 曾被 0.02 边界否）这类真实小增益能过线。
   - 代价（心里有数）：§7.15 问题二分析过——256 张 proxy val 上 0.002≈噪声，**0.001 更贴近噪声水平**；放宽会把更多边缘改动放进单调改进链，**v3 旧数字与新阈值不可比**（v4 从干净基线重开，正好规避）。若后续 KEEP 全是 +0.001 量级，说明在追噪，应回调阈值，或靠 §8 全量复验兜底。
2. **禁用"连续 N 轮无一 KEEP"早停**：`--no-keep-limit` 默认 None（原来 20），循环只被 `--rounds` 上限约束（agent.py 已改；program.md §7 同步）。
   - 动机：上一代"连续 20 轮无 KEEP 就停"（§7.14 落地）在 v3 跑满预算前就掐断搜索，用户想让它整晚跑完。
   - 代价：如果搜索真收敛/真退化，会空烧到 `--rounds` 跑完（ERROR 连片也照跑）；想恢复早停，启动时显式传 `--no-keep-limit N`。
   - ⚠️ **与终止状态联动**：`--rounds` 跑完后 agent.py 仍会记 `state.json["terminated"]` 并写 `summary.md`；下次重开前记得按 §4.2 删 `state.json`。

### 10.8 v4（这一次）100 轮结果 + 暴露问题 + 已落地修复（2026.8.17）

**结果总览**：100 轮 = **2 KEEP / 41 REVERT / 57 ERROR**（上一代 29 轮 = 1 KEEP）。
当前基线 `exp28_scale_0_eval`，mAP50-95 = **0.5997**；git 已提交 train.py = **scale=0.9 + fliplr=0**。

- **KEEP #1 exp05（scale=0.9，+0.0064）**：从干净基线复现了 v3 exp05 的**同一个数字 0.5987** → 推翻 program.md §6 里"scale 家族已证伪 / +0.0064 是 warm-start 假象"的结论。此前"证伪"是拿 perspective=0.0005 基线做对照的**混淆比较**；干净基线上 scale=0.9 是真实可复现增益。
- **KEEP #2 exp28（实际改动 = fliplr=0，+0.0010 压线）**：⚠️ exp28.py 只比 exp05 多一行 `fliplr: None→0`，scale 两边都是 0.9（exp05 已提交）→ **净改动是 fliplr=0，不是 tag 里写的 scale 叙事**。summary / run 名 `exp28_scale_0` 因此有误导性。这是"假设与代码脱节"的活例（见下问题 2）。
- **全场最高分 exp87（hsv_h=0.01，0.6003）反而被 REVERT**（+0.0006 < 0.001）——高于当前基线但没过线，建议晋升 §8 全量复验。

**暴露的问题（57 ERROR 解剖：31 去重 / 25 no-op / 1 diff>20）**

1. **weight_decay 死循环——一个参数吃掉 22 个 ERROR（1 diff + 5 去重 + 16 no-op，占 ERROR 38%）**。
   四层根因叠出来的：
   - 根因 A（**代码 bug**）：`append_progress` 镜像裁决用 `parts[0] == "exp03"` 精确匹配，但成功轮行名是 `exp03_weight_decay_eval`（带后缀）→ **永远匹配不上** → progress.md 里成功轮 verdict/mAP 全空 → 模型长期记忆里只有自己写的无结论 note + 一串 ERROR 行，误以为"weight_decay 从没真测过"。而 exp03 其实真跑完并 REVERT 了（mAP +0.0010 通过、no_vest AP50 掉 0.030 超上限被否）。
   - 根因 B：提示词只喂 results.tsv **尾 3 行**，weight_decay 历史横跨 3~98 轮看不到。
   - 根因 C：no-op 报错不点名原因，模型每次以为是自己没改对 default 行（实际是 weight_decay=0.0005 **本身就是默认值**）。
   - 根因 D：去重只挡"完全相同 (参数,值)"，换个值就能无限重试（0.001 被去重后试 0.0005，0.0005 再被 no-op 拦）。
2. **假设与代码脱节（no-op 预检盲区）**：预检只拦"没改到任何生效参数"，**拦不住"声称改 A、实际改 B"**。exp28（声称 scale、实改 fliplr 还 KEEP）、exp12（声称 dropout=0.1、proposal 实为 0.2）两例现成。
3. **模型违背 agenda 指令**：program.md 明写"代理搜索已收敛，转 §8 全量复验，别再无脑扫"，模型仍拿 40+ 轮重扫已穷尽家族的新值（hsv*\*/warmup*\*/lrf/momentum/close_mosaic/mixup/cos_lr/translate/scale/degrees/shear）；其中 **shear=5/10 → 0.5696/0.5080、degrees=15 → 0.5166** 崩盘，全是 agenda 已标记的雷。
4. **议程文本过期 + 模型只读**：weight_decay"sgd 下从没真测过"这句在 exp03 真测完后就该失效，但 program.md 对模型只读、无人中途更新，成了永久鱼饵。

**已落地修复（agent.py，随本次部署上传）**：

- ① **append_progress 前缀匹配修复**：`==expNN` → 兼容 `expNN_*`，progress.md 成功轮从此带真实裁决（治根因 A）。
- ② **新增 `verdict_table()`**：提示词喂**本轮全部已裁决实验**（expNN→verdict→tag，权威来自 results.tsv），杜绝"换措辞重试已裁决参数"（治根因 B / 问题 4）。
- ③ **no-op 报错诊断化**：`noop_diagnostic()` 点名"weight_decay=0.0005 等于 ultralytics 默认值（改它=没改）"（治根因 C）。
- ④ **参数族黑名单**：`bump_blocked/is_blocked`，同参数族被预检拦截累计 **≥3 次 → 整族拉黑**（写入 state.json 持久化，提示词明示"再提直接作废"；治根因 D）。
- ⑤ **声称-实际交叉核对升级为硬拦截**：声称参数名与实际生效集合**零交集 → ERROR**（逼模型重写假设再交），同名不同值仅 log 警告（治问题 2）。已在 exp28/exp12/合法轮/中文无参数名 6 个场景冒烟验证，无误伤。

**program.md 同步**：weight_decay=0.0005 补入"常见默认值"清单；weight_decay=0.001 标记 v4 已裁决 REVERT；scale 家族"已证伪"结论翻案。

**遗留 / 下一步**：

- 代理确定性已确认（train.py `--seed 0`），0.001 门槛衡量的是**真实微小效应**而非噪声；但 KEEP 全是 +0.001 量级，**注意追噪风险**（§10.7 第 1 点预警），若后续 KEEP 全是 +0.001 应回调阈值或靠 §8 兜底。
- 新开 run 前按 §4.2 删 `state.json`（黑名单随 state.json 清除）。
- 遗留 harness 活：weights 透传（模型规格实验面，§7.15 问题一）；"隔离扫描"模式已在本 v5 落地（每轮固定 yolov8l.pt init 而非 current_best，见 §10.9）。

### 10.9 v5 运行前改动：隔离扫描模式 + yolov8l.pt init（2026.8.17）

**人类决策**：先做"隔离扫描 + yolov8l.pt 初始权重"**单独一项**，不动 data（避免与"加大数据"混在一起、归因不清）。v4 已证实热启动链的 warm-start 混淆是误差主源，隔离扫描每轮固定 init，效应更干净。

**agent.py 改动**（单文件，已 py_compile + 冒烟通过。测试覆盖：`resolve_init_weights('yolov8l.pt')` 不兜底回 FiveClassesV4（该函数已于 2026.8.18 删，测试随代码一并移除）/ `force_rebuild` 清旧 baseline 产物且不误删无关 run / **冻结基线 gate 行为**——隔离扫描 gate 调用不带 `--save-baseline`（基线不移动）、热启动链带（KEEP 前移））：

- `--sweep` 布尔开关：开启后每轮训练都用 `--init-weights` 做**固定**初始权重，不走 current_best 热启动链。
- `run_experiment(round_no, hypothesis, diff_lines, init_weights=None)`：`init_weights=None`（默认）保持原热启动链（每轮从 current_best 起跑 + KEEP 时基线前移）；非 None（sweep）每轮固定 init，且**不传 `--save-baseline` → 对比基线全程冻结**为首次建的 baseline_proxy.txt（每轮都跟同一个参考比、KEEP 不前移），current_best 也不更新（仍指向 init 基线，作为热启动链的起点语义保持清晰）。
- `ensure_baseline(init_weights, force_rebuild=False)`：sweep 时 force_rebuild，删掉旧 baseline 产物（baseline_proxy / baseline_proxy_eval / baseline_proxy.txt）重建——**防止用 yolov8l.pt 起跑的实验对比 FiveClassesV4 起跑的基线**（基准不同、净增失真）。复用路径只删 baseline 相关目录，不动其它 run。
- `resolve_init_weights` 修掉一个**静默兜底 bug**：原来传 `--init-weights yolov8l.pt`（本地无此文件）会被悄悄换成 FiveClassesV4 路径；现在只有缺省值（含 FiveClassesV4 字样）才走嵌套布局兜底，yolov8l.pt 原样返回（由 ultralytics 首次用时自动下载）。（该函数已于 2026.8.18 删——缺省 FiveClassesV4 路径实测存在、兜底纯死代码；当前 `init_weights` 直接取 `--init-weights` 原值）
- 启动日志新增"模式=隔离扫描/热启动链"。

**program.md 同步**：§6 顶部加"本 run = 隔离扫描，mAP50-95 ~0.4，与旧 0.5997 不可比，只看相对本 run 基线净增"硬提示；§6 第 3 项注明换初始权重实验已由 `--sweep` 接管、模型照样别碰 weights。

**使用方式（详见 §4.4）**：

```bash
rm -f results.tsv state.json current_best.txt baseline_proxy.txt progress.md
git checkout -- train.py
python agent.py --rounds 100 --sweep --init-weights yolov8l.pt
```

**预期**：代理 mAP50-95 ~0.4（yolov8l 起跑 + 固定 init），但每轮相对本 run 基线的**净增**才是 gate 判据，不受影响。**警告**：yolov8l 起跑的扫描里，yolov8l 已含大量通用特征，代理小数据集上配置效应可能与 FiveClassesV4 起跑时代不同——这是本实验要回答的问题，不是 bug。

### 10.10 v5（隔离扫描）100 轮结果 + 假评测事故 + v6 应对（2026.8.18）

**结果总览**：100 轮 = **49 KEEP / 44 REVERT / 7 ERROR**。基线全程冻结 0.4636（yolov8l.pt 冷启动 + 12 轮 proxy，首次建的 baseline_proxy 即唯一参考，gate 全部带 `0.4636 -> X`）。**结论先行：这轮整体不可信——8 个高分轮（mAP>0.50，0.5779~0.5932）全是读旧模型权重的假评测，49 个 KEEP 里 ≥12 个无效，其余需在干净环境重验。**

**隔离扫描机制本身跑对了**：基线冻结（KEEP 不前移）、每轮固定 yolov8l.pt、KEEP 不更新 current_best（agent.py:735）——归因框架是干净的，坏在"评测读的不是本轮训出的权重"。

**8 个高分轮全是假评测（字节级证据）**：

- 冷 yolov8l 12 轮 proxy 的天花板 ~0.49：其余 88 轮全在 0.4221~0.4915，0.59 物理上不可能。
- 6 个与历史版本**同名**轮次字节级完全一致（mAP50-95 + 5 类 AP50 四位小数全同）：exp01→v4 exp01、exp14→v3 exp14、exp22→v3 exp22、exp38→v1 exp38、exp59→v1 exp59、exp88→v1 exp88。
- 同一暖模型签名（fire 0.9143 / helmet 0.9917 / no_helmet 0.9349 / no_vest 0.9279 / vest 0.9826，mAP 0.5932）在多版本间流转：v1 exp03/exp59、v3 exp25、v4 exp70、有问题的 exp02、v5 exp59，各版本基线还不同（0.5952/0.5961/0.5997）。
- v5 内部 4 对字节级相同（exp25/26、29/30、51/52、85/86）：proposals 逐份 diff 证明两轮配置确实只差一个参数（确定性训练不可能产出相同结果）→ 第二轮复读第一轮评测。
- exp18（0.5925）/ exp78（0.5779）虽没找到历史同名，但暖模型指纹（helmet 0.974/0.982、vest 0.987/0.975、fire 0.912/0.873）冷启动达不到。

**暴露的问题（根因 = 旧 run 目录残留 + find_output 精确查名 + 目录自增）**：

- 机制：v5 训 `exp01_dropout_0` 时服务器还留着 v4 同名 `runs/detect/runs/detect/exp01_dropout_0/` → ultralytics 自增写出 `exp01_dropout_0-2` → `find_output("exp01_dropout_0")` 精确查名命中**旧目录** → 评测旧暖模型 → 假 KEEP；v5 真训的冷模型（~0.47）在 `-2` 里从没被评测。
- eval 目录同样自增：`exp01_dropout_0_eval-2` 存在时读到旧 `eval_metrics.txt`——weights 和 metrics 两层同时污染。
- 服务器实测（2026.8.18）：`ls` 见 `exp01_dropout_0` 与 `exp01_dropout_0-2` 成对；`md5sum` 两者 best.pt 不同（73d5b0bb vs 22edf18c），被评测的是 base（旧暖模型）。
- §4.2"同版本不需要 rm -rf runs"在此场景失效：**跨版本 / 换 init 时旧 run 目录是地雷**（v5 是第一次换 init 换版本还留旧 run 目录的版本）。详见 §7.16。

**v6 应对（2026.8.18 已实施）**：

1. 归档并删除服务器 `runs/`（连同全部 v1~v4 旧 run 目录）；`rm -f results.tsv state.json progress.md current_best.txt baseline_proxy.txt summary*.md`——results.tsv（`name_in_results` 会 SKIP 同名轮）、state.json（terminated/round 会拒启或从 101 起跑）是必删项。
2. **train.py defaults 重置为 ultralytics 默认（全 None）**：本地 None 版上传覆盖服务器 v5-final 版（dropout=0.35 / hsv_h=0.02 / translate=0.3 / scale=0.45 / warmup_bias_lr=0.05 等是 v5 假 KEEP 攒出来的，不能当起点）。
3. **`--rounds` 默认 100 → 50**（agent.py）。
4. 基线由 ensure_baseline 从 yolov8l.pt 重建（~6 分钟，干净起点）。
5. 不要求重测 v5 声称 KEEP 的参数家族，正常跑。

**遗留 / 待办**：

- `find_output` 碰撞守卫（发现 `<name>-2` 兄弟目录应 ERROR 而非静默读旧模型）未落地——人类决定 v6 先正常跑，靠"换版本前清 runs"纪律兜底。

**数据源**：`D:\CodeBase\helmet_detection\autoresearch\8.17晚上用yolov8l始终作为基线results.tsv`（v5 全量，本地存档）；`新一轮的训练结果\proposals\exp01-100.py`；各历史版本 results.tsv。

---

## 11. v7：任务切换（2026-08-24，当前版本）

### 11.1 一句话

旧循环（三峡 5 类安全帽 + 代理集）收官；新任务 = **4 类结构损伤检测**（构件错位 / 可见冲刷裂口 /
水下冲刷破损 / 可见结构破损），数据集 `data/merged_yolo_zh`（301 张），以 **yolov8n.pt 官方预训练为
初始权重、热启动链**开跑（每轮改参数 → KEEP 成为新基线 → 下一轮从新基线续跑，用户指定的模式）。

### 11.2 新数据集体检（实读验证）

- manifest 记录 307 张 / 281 框；**磁盘实有 301 张 / 277 框**（201 正 + 100 负；缺 6 张"丁坝"图=4 框，
  源 zip 本机无 → 人类决定按 301 张跑）。
- 类别框数：构件错位 60 / 可见冲刷裂口 97 / 水下冲刷破损 77 / 可见结构破损 43（cls3 最稀缺且
  几乎全在旧 sample_* 照片里）。
- **分组 235 个**（`vid_*` 同视频整组 + 其余独立照片各自成组）；多图组 19 个（最大 vid_0006=20、
  vid_0051=18）；README 要求按视频/事件分组切分，禁止随机拆相邻帧。
- 分辨率混杂：240 张 1920×1080、34 张 24MP、8 张 42MP；总 506.5 MB → 训练 `--cache` 值得。
- `all.txt` 原文件 mojibake + 6 行悬空，已重写（301 行全 UTF-8 可解析）；`data/__MACOSX/` 已删。

### 11.3 切分（split_data.py 已执行，70/15/15，分组+按类分层）

| split | 图 | 背景/正 | 框（0/1/2/3） |
| --- | --- | --- | --- |
| train | 211 | 70 / 141 | 39 / 55 / 50 / 31 |
| val | 45 | 15 / 30 | 12 / 25 / 13 / 6 |
| test | 45 | 15 / 30 | 9 / 17 / 14 / 6 |

- 大视频组整组分配：vid_0006(20)→test、vid_0051(18)→val、vid_0005(5)→train、vid_0042(4)→test。
- 输出：`images/{train,val,test}` + `labels/...`（复制，`images/all` 母本保留）+
  `data.yaml`（path/train/val/test/names 0-3）+ `reports/split_report.json` + `split_manifest.csv`。
- 校验通过：1:1 标签全、组内完整、无重复、每类在 val/test ≥6 框。
- **test 只做终审，循环全程禁用**（program.md §8 已写死）。

### 11.4 代码改动清单（v7）

| 文件 | 改动 |
| --- | --- |
| `split_data.py` | 新增（一次性切分脚本，只读基础设施，agent 禁改） |
| `train.py` | `PROXY_DATA = data/merged_yolo_zh/data.yaml`；锚点：epochs 100→50、batch 14→32、patience 50→10、**imgsz 保持 640（416 时代结束）**；`lr0` 默认 0.008→None（旧任务链遗产作废）；`--weights` default → yolov8n.pt（仍被 agent CLI 强传覆盖，只是文案） |
| `agent.py` | `PROXY_YAML` → 新 yaml；`BEST_INIT` → `yolov8n.pt`；`ensure_baseline` 训练加显式 `--epochs 120`（链头训透，防白送增益）；`call_deepseek` max_retry 3→8 + 退避封顶 120s（v6 24 轮 API 全灭的教训）；`--init-weights`/`--sweep` help 文案更新 |
| `gate.py` | **裁决尺子重定标**（核弹级，随 v7 一次性）：min-gain 0.001→**0.005**、ap50-floor 0.03→**0.05**。理由：val 仅 45 张/~40 框，单框误检 ≈ mAP ±0.02、少数类一框波动 ≈ AP50 ±0.1，旧阈值=追噪 |
| `program.md` | 整体重写：4 类结构损伤议程；旧"已穷尽/晋升候选"作废；保留跨任务死参数物理知识（dropout/label_smoothing/copy_paste）；新增"val 噪声 ±0.02，净增 <0.005 一律当噪声"；test 终审纪律 |
| `.gitignore` | 追加 `data/merged_yolo_zh/`、`data/__MACOSX/`（506MB 数据绝不进 git）、`progress.md`（对齐 §4.3 设计：REVERT 的 reset 不能抹掉实验记忆） |
| `运维手册` | 本节 §11 + §10.1 版本表 v6 归档 / v7 新增 |

未动：`evaluate.py`（通用）；v4-v6 的 harness 加固（verdict_table / 硬去重 / 族黑名单 /
noop 诊断 / proposals 归档）**全部保留**。
（2026-08-25 瘦身：`proxy.py` 已删除——旧任务采样器，无任何代码引用，git 历史可捞；
`.gitignore` 改为 `*.pt` 规则统一挡权重文件、去掉 `agent.lock` 残留项。）

### 11.5 启动（服务器）

```bash
cd ~/kube-user/CodeBase_YangJunjie/helmet_detection/autoresearch
# ① 清场（§4.3 核弹级；旧 runs 如果有残留必须先归档再删——v5 假评测的教训）
tar czf runs_backup_$(date +%Y%m%d).tar.gz runs/ 2>/dev/null; rm -rf runs
rm -f results.tsv state.json current_best.txt baseline_proxy.txt progress.md summary*.md
# ② 上传：data/merged_yolo_zh/（images+labels 的 train/val/test + data.yaml + reports）+ 五个脚本
#    （split_data.py / train.py / agent.py / gate.py / program.md）
# ③ 上传后立即提交（否则 REVERT 的 git reset --hard 吃回旧版，§4.2 ⚠️）
git add -A && git commit -m "v7: task switch to merged_yolo_zh (4cls) + split + new anchors/gate"
git status   # 必须 clean
# ④ 启动（热启动链 = 不加 --sweep；官方权重 = --init-weights yolov8n.pt）
tmux new -s ar
python agent.py --rounds 50 --init-weights yolov8n.pt
```

⚠️ 三步验证（第 1 轮开跑前）：① 服务器 `ls data/merged_yolo_zh/images/` 应有 train/val/test；
② baseline 训练日志里 `data=...merged_yolo_zh/data.yaml`、`epochs=120`、`names` 4 类——**绝不能像
v2 那样实际跑成 coco8 默认**（§7.15 问题六）；③ `cat results.tsv` 首行 baseline 的 mAP 合理
（yolov8n 冷启动 + 120ep，**实测 mAP50-95 = 0.0996**（2026-08-25）：小目标+小数据+冷启动，
0.05~0.15 都属正常，别拿旧任务的 0.46 硬比——低起点正是需要搜索的空间）。
⚠️ **data.yaml 的 `path` 必须是绝对路径**（2026-08-24 实测坑，开跑前必查）：ultralytics 把 path 按
**当前工作目录**解析——写 `path: .` 它会去找 `<启动 CWD>/images/val` 而不是 yaml 所在目录，直接
FileNotFound（旧 proxy.py 一直写绝对路径 `abs_out` 就是防这个）。迁移/换机后执行：
`sed -i 's|^path: .*|path: <新绝对路径>|' data/merged_yolo_zh/data.yaml`；
split_data.py v7.1 已改为输出绝对路径（换机后仍需改这一行）。

### 11.6 已知风险 / 待办

- **yolo26n.pt 是 TorchScript 导出文件**（zip 容器 + best/data.pkl），**不能当训练初始权重**，只能推理；
  新周期初始权重用官方 pickle 版 `yolov8n.pt`（服务器无则 ultralytics 自动下载）。
- **val 噪声 ±0.02**（§11.4 gate 重定标）+ **热启动链白送增益**（§4.4）——净增 <0.005 别当事，
  KEEP 的最终裁决 = test 终审（§8 纪律）。
- `find_output` 碰撞守卫（`<name>-2` 兄弟目录应 ERROR）仍未落地（§9 待办）；本次已清理 runs/，
  靠纪律兜底。若将来跑出奇怪的"高分轮"，先查同名 run 目录残留。
- **2026-08-25 实测：runs 布局与本环境 ultralytics 版本有关**——v7 首建 baseline 时训练产物落在
  **单前缀** `runs/detect/<name>/...`（v1-v6 是双前缀），导致 find_output 双前缀唯一匹配返回 None。
  已修：find_output 改为**双前缀 → 单前缀 → runs/<name> → runs/runs/detect/<name>** 依次尝试；
  **开新 run 前务必清空 runs/**（残留同名目录会命中旧的 → 假评测，§7.16），备份在 helmet_detection/ 根
  （authorsearch_backup_*.tar.gz）。
- 服务器终端中文显示 `____`（§7.5）：纯显示问题；新任务类别名用中文（与 label_mapping 一致），
  阅日志时别被 `____` 吓到。
