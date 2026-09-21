# autoresearch 新周期执行方案：merged_yolo_zh 正式训练（任务切换版）

> 日期：2026-08-24
> 一句话结论：**旧循环（安全帽 5 类 + 代理集）已收官；新任务是 4 类**结构损伤检测**（构件错位 / 可见冲刷裂口 / 水下冲刷破损 / 可见结构破损），要用同一套 harness 以"热启动链 + YOLO 官方预训练权重"重新开跑。当前唯一缺件 = **train/val/test 分组切分\*\*（尚未做），另外还有 6 张图缺失、all.txt 乱码、类别数从 5→4 等一连串必须一次性处理干净的事。

---

## 1. 现状盘点（本次实读验证，2026.8.24）v

### 1.1 项目文件夹结构（D:\CodeBase\helmet_detection\autoresearch\）

| 文件                         | 状态                       | 说明                                                                                                                                                                  |
| ---------------------------- | -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `autoresearch运维手册.md`    | ✅ 读到 §10.10（v6）       | 操作/排障手册；v6 运行结束后尚未补记结果                                                                                                                              |
| `autoresearch托管方案.md`    | ✅ 设计文档                | 设计意图：固定预算 / 单一指标 / 只改 train.py / git 裁决                                                                                                              |
| `program.md`                 | ✅ v6 版                   | 议程仍写"三峡 5 类（vest/no_vest/helmet/no_helmet/fire）"，**必须整体重写**                                                                                           |
| `agent.py`                   | ✅ v6（978 行）            | 循环驱动；**数据路径仍指向 `data/proxy/proxy.yaml`；BEST_INIT 指向 FiveClassesV4**                                                                                    |
| `train.py`                   | ✅ v6                      | `--proxy` 强制：data→proxy.yaml、epochs 100→12、imgsz 640→416、batch 14→64、patience 50→5、optimizer None→sgd                                                         |
| `gate.py`                    | ✅ 只读                    | min-gain=0.001、ap50-floor=0.03、max-diff=20（为 256 张代理 val 调的）                                                                                                |
| `evaluate.py`                | ✅ 只读                    | 通用评测，无需改                                                                                                                                                      |
| `proxy.py`                   | ✅ 已删（2026-08-25 瘦身） | 从 `../../two`（**旧 5 类安全帽全量集**）采样 1024/256 代理集 —— 新周期不再需要，git 历史可捞                                                                         |
| `data/merged_yolo_zh/`       | ⚠️ **新数据集，未切分**    | 明细见 §2                                                                                                                                                             |
| `data/proxy/`                | 旧代理集（1024/256，5 类） | 新周期作废，保留存档即可                                                                                                                                              |
| `runs/`                      | 旧产物（本地留档）         | 服务器侧 v6 前的 runs 已在 v6 启动时清空；换任务前服务器需再清一次                                                                                                    |
| `新一轮的训练结果/`          | ✅ = **v6 运行的完整结果** | 见 §1.2                                                                                                                                                               |
| `yolo26n.pt`                 | ⚠️ **坑**                  | **是 TorchScript 导出文件（zip 容器，best/data.pkl），不是可当训练初始权重的 pickle .pt**——不能用作 `--init-weights` 训练起点，只能推理。别被 5.5MB 的"nano 体积"骗了 |
| `8.14/8.17 各 results_*.tsv` | 历史归档                   | 旧任务权威日志，保留                                                                                                                                                  |

### 1.2 v6（上一代最后一轮）结果 —— 旧任务收官，指标全部作废

- 来源：`新一轮的训练结果/`（results.tsv + state.json + summary.md + progress.md + train.py）
- **50 轮 = 4 KEEP / 18 REVERT / 28 ERROR**；ERROR 里 **24 轮是"API 重试耗尽"**（exp26~exp50 全灭，DeepSeek API 故障，模型一次都没拿到）。
- 有效结果：基线 0.4601（yolov8l.pt 冷启动）；KEEP：fliplr=0（+0.0032）、hsv_v=0.3（+0.0018）、mixup=0.2（+0.0035）、shear=5（+0.0043）；**最终基线 exp12_shear_5 = 0.4644**。
- 仍犯的旧错：exp05/exp06 diff 91/90 行（格式化噪音撑爆 diff）；exp01 dropout=0.1 → **与基线 0.4601 逐字节全等**（再次证明检测模型上 dropout 无接线，纯浪费一轮）；exp08 重复假设被拦。
- 结论：**v6 停在"旧任务 + 旧代理 + API 故障"上，与将要开跑的新任务没有任何可延续的关系**（类别、数据、指标全部换掉），按手册 §4.3 判据属"核弹级"切换。

### 1.3 你没提到的但必须知道的三件事

1. **本地 git 工作区是脏的**：`git status` 显示 agent.py / gate.py / program.md / train.py 均已修改未提交（这是 v6 版本的内容，尚未入库）。上传到服务器前**必须先 `git add && git commit`**（否则服务器 REVERT 的 `git reset --hard` 会把新文件打回旧版，§4.2 踩过的坑）。
2. **`data/` 整个目录没进 .gitignore**：当前 .gitignore 只忽略 `data/proxy/`。新数据集 506MB 必须加 `data/merged_yolo_zh/` 进 .gitignore，否则 `git add -A` 会把数据集提交进历史。
3. **服务器上没有 `two/` 全量集对应物也没关系**：新周期不再用 `../../two`。

---

## 2. 新数据集体检（merged_yolo_zh，2026.8.24 实读）

### 2.1 基本盘

- **manifest（reports/manifest.csv）记录 307 张**（205 正样本 + 102 负样本，281 框）；**磁盘实际 301 张**（201 正 + 100 负，277 框），共 506.5 MB。
- **缺 6 张**（manifest 有、磁盘无，全部是"丁坝"图）：`1号丁坝2.jpg`（负）、`1号丁坝3.jpg`（cls1）、`2号丁坝1.jpg`（负）、`3号丁坝1.png`（cls1）、`3号丁坝2.jpg`（cls1）、`4号丁坝3.jpg`（cls2）→ 缺 4 框（cls1×3、cls2×1）。源压缩包本机没有（D:\CodeBase\helmet_detection 下无 annotation/），暂时只能二选一：**就用 301 张** / 回服务器或原数据源重新导出这 6 张。
- **类别（与 label_mapping.json 一致，数字编号 0-3 与旧英文/新中文数据一致）**：

  | id  | 中文         | english                   | 框数（磁盘） | 含该类图片数 |
  | --- | ------------ | ------------------------- | ------------ | ------------ |
  | 0   | 构件错位     | misalignment              | 60           | 46           |
  | 1   | 可见冲刷裂口 | visible_scour_damage      | 97           | 69           |
  | 2   | 水下冲刷破损 | submerged_scour           | 77           | 62           |
  | 3   | 可见结构破损 | visible_structural_damage | 43           | 41           |

- **类别不平衡**：cls3（可见结构破损）最弱，且其 43 框里 41 框集中在旧数据 `sample_*` 图（新数据里几乎没有 cls3）→ 切分时必须按类别分层，val/test 里 cls3 不能缺失。
- **负样本 100 张**：yolo 训练中负样本图（空 label）必须保留（进训练集当背景），val/test 也要按比例带少量负样本，否则测出的 mAP 会虚高。

### 2.2 分组结构（切分的核心依据 —— README 已警告"不能随机拆相邻视频帧"）

- 命名规则：`vid_NNNN__frame_MMMM.jpg`（视频帧）、`DJI_nnnn.jpg` / `DSCnnnnn.jpg`（航拍/相机单张）、`sample_nnnn.jpg`（旧数据独立照片）。
- **分组**：以"来源视频/独立照片"为组 = **235 个组**；其中**多图组 19 个**（vid*0006=20 张、vid_0051=18 张、vid_0005=5、vid_0042=4，其余 ≤3），**单图组 216 个**（DJI/DSC/sample*\*）。
- 因此：**vid\_\* 必须整组进同一个 split；其余单图组自由分配**（它们之间没有帧间泄漏）。
- 尺寸：240 张 1920×1080、34 张 5472×3648（24MP）、8 张 7952×5304（42MP）、其余混杂 → 训练 imgsz 建议 640（大图下行采样，ultralytics 自动处理），且这批大文件让 `--cache`（RAM 缓存）更值钱。

### 2.3 数据文件本身的坑

- **`all.txt` 已损坏**：307 行 = 306 唯一，但**编码是 mojibake（"1号丁坝"变乱码）**，且其中 6 行指向磁盘不存在的文件、开头 2 行重复 —— **不要用它做切分依据，以 `labels/all` + `manifest.csv` 为准**。
- `data.yaml` 是占位版（`train: all.txt`，注释还写着"create a group-aware validation split"）—— 新切分后要重建。
- `data/__MACOSX/` 是 Mac zip 残留垃圾，删掉。
- 图片与 label 一一对应（无孤儿/无缺配），负样本是 0 字节空 txt，正常。

---

## 3. 运行模式确认（你说的模式 = harness 的哪个开关）

| 你的要求                        | harness 对应                                                                   | 说明                                                    |
| ------------------------------- | ------------------------------------------------------------------------------ | ------------------------------------------------------- |
| yolo 官方预训练权重作为初始权重 | `agent.py --init-weights yolov8n.pt`（不再用 FiveClassesV4，也不加 `--sweep`） | 每轮训练前的"起点"由 current_best.txt 决定              |
| 每轮改参数训练                  | 默认热启动链（`agent.py` 不带 `--sweep` 即热启动链）                           | agent 每轮改 train.py default → train → evaluate → gate |
| 满足条件 → 作为新基线           | gate KEEP → `git commit` + `current_best.txt`/`baseline_proxy.txt` 前移        | 下一轮自动从新基线续跑（agent.py:676-738）              |

⚠️ 已知且必须心里有数的机制性代价（手册 §4.4 拆解过）：**热启动链的"白送增益 + 基线前移"会让每轮效果读不准**。v4 当年因此发明了 `--sweep` 隔离扫描。你现在明确要热启动链 —— 可以跑，但建议：

1. **基线训练要训透**（新数据上 100 epoch 起，而不是代理的 12 epoch），这样后续每轮"白送"空间小；
2. **别把 +0.005 以下的 KEEP 当真理**，晋升前必须过 test 集终审（§6）；
3. 每轮只改一个参数、diff ≤ 20 行的铁律保持。

---

## 4. 方法论：小数据集（301 张）对 gate 的冲击（必须重新定标）

旧 gate（min-gain 0.001 / ap50-floor 0.03）是在 **256 张代理 val（~1200 框）** 上定的。新数据集若按 70/15/15 切分：

- val ≈ 45 张、~40 框（平均每框对 mAP50-95 的影响 ≈ 1/40 量级 ≈ **±0.02~0.03/框**）；
- **单张框的误检/漏检就能让 mAP50-95 抖动 ±0.02**，旧阈值 0.001 会把纯噪声判成 KEEP；
- 同理 ap50-floor=0.03：cls3 在 val 里仅有 ~6 框，一个框丢/错 → AP50 掉 0.1+，旧阈值会把多数轮都打成 REVERT。

**建议新阈值（可在首轮后按实际 val 规模微调）**：`--min-gain 0.005`、`--ap50-floor 0.05`、diff ≤ 20 不变。并在 program.md 里写明："val 只有 ~40 框，±0.02 是噪声水平，净增 ≥0.005 才入围，晋升必须 test。"

**另一层对冲（强烈建议做）**：热启动链下 KEEP 会前移基线，噪声也会前移 —— 所以**跑完一轮后，把最终 config 用 train+val 重新训练，再在 test 上终审**（即旧"晋升流程"的退化版，因为现在没有 proxy/全量之分了）。test 从始至终不动，这就是防过拟合的尺子。

---

## 5. 需要改动/新增的文件清单（全部是"人"改的，agent 只改 train.py）

| 文件                                           | 改动                                                                                                                                                                            | 说明                                                                                                                                                                |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **新建** `split_data.py`（或直接执行切分脚本） | 按 §2.2 分组 + 按类别分层 70/15/15                                                                                                                                              | 输出 `data/merged_yolo_zh/images/{train,val,test}` + `labels/...` + 切分报告（含每 split 的类框数、组数、正负样本数）；以磁盘 301 张为准（若你先补回 6 张就按 307） |
| **重建** `data/merged_yolo_zh/data.yaml`       | `path` + `train/val/test` 指到 split 目录 + 4 类名称                                                                                                                            | 类别编号 0-3 冻结；名称建议中英对照按 label_mapping.json                                                                                                            |
| `.gitignore`                                   | 追加 `data/merged_yolo_zh/`（以及 `data/__MACOSX/`）                                                                                                                            | 506MB 数据绝不进 git                                                                                                                                                |
| `train.py`                                     | `PROXY_DATA` 指向新 data.yaml；`--proxy` 预算锚点重设：epochs 100→（建议 50，baseline 用 100）、imgsz 640→640、batch 14→32、patience 50→10                                      | 保留 `--proxy` 开关名（agent.py 每轮强传），只是"代理数据 = 训练集本身"了。**一次性改动，agent 严禁再碰这些锚点**；`optimizer None→sgd` 强制保留                    |
| `agent.py`                                     | `PROXY_YAML` 指向新 data.yaml；`BEST_INIT` 改为官方权重路径（或启动时传 `--init-weights`）；`call_deepseek` max_retry 3→8~10 + 指数退避上限加大（防 v6 的 24 轮 API 重试耗尽）  | 其余（verdict_table / 硬去重 / 族黑名单 / progress.md）**全部保留**，它们是 v4-v6 的遗产，直接复用                                                                  |
| `gate.py`                                      | **默认值改**为新阈值（min-gain 0.005 / ap50-floor 0.05）                                                                                                                        | 属"裁决尺子"改动，按 §4.3 属核弹级，新周期正好是一次性的                                                                                                            |
| `program.md`                                   | 整体重写：目标（4 类结构损伤）、预算锚点、gate 规则、议程改为全新家族（旧"已穷尽"清单作废，但 `dropout`/`label_smoothing`/`copy_paste` 这类死参数经验保留）、提醒"val 小噪声大" | agent 的系统提示词直接吃这个文件                                                                                                                                    |
| `evaluate.py`                                  | **不动**                                                                                                                                                                        | 通用评测                                                                                                                                                            |
| `proxy.py`                                     | **删除**（2026-08-25）                                                                                                                                                          | 旧任务采样器，无任何引用；git 历史可捞                                                                                                                              |
| `运维手册`                                     | 追加 v7 一节 + §4.4 迁移说明                                                                                                                                                    | 换任务 = 核弹级操作，手册要记"2026.8.24 从 5 类安全帽切到 4 类结构损伤"                                                                                             |

## 6. 启动步骤（服务器，核弹级清场）

```bash
cd ~/kube-user/CodeBase_YangJunjie/helmet_detection/autoresearch

# ① 归档旧产物（留档后可删 runs）
tar czf runs_backup_$(date +%Y%m%d).tar.gz runs/   # 若有残留
rm -rf runs
rm -f results.tsv state.json current_best.txt baseline_proxy.txt progress.md summary*.md

# ② 上传新数据（images/labels 的 train/val/test + 新 data.yaml）与新脚本（train.py/agent.py/program.md/gate.py）
#    ⚠️ 上传后必须立即提交，否则 REVERT 的 git reset --hard 会吃回旧版
git add -A
git commit -m "v7: task switch to merged_yolo_zh (4cls damage) + group-aware split + new gate thresholds"
git status   # 必须显示 clean

# ③ 确认官方权重可用（服务器无 yolov8n.pt 时 ultralytics 自动联网下载，或先传上去）
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# ④ 启动（热启动链 = 不加 --sweep；官方权重 = --init-weights）
tmux new -s ar
python agent.py --rounds 50 --init-weights yolov8n.pt
```

启动后首件任务：agent.py 会用新官方权重自动建 baseline（新语义：用 train 切分训 default 配置，appx 5-10 分钟，val 切分评测），确认 baseline 训练日志里 `data` 指向新 yaml、`epochs=100`、类别数 4 —— **这步别跳过，v2 出过"实际跑了 coco8"的事故**（手册 §7.15 问题六）。

## 7. 风险清单

1. **yolo26n.pt 是 TorchScript，不能当训练 init**（§1.1）。官方权重用 `yolov8n.pt`/`yolov8s.pt`（pickle 版）。
2. **6 张丁坝图缺失** → 要么补、要么按 301 张跑（推荐后者，影响 ~2%）。
3. **val 噪声大**（§4）→ 阈值放宽是"不得不"，但会带进噪声 KEEP；test 终审是最后的防线。
4. **热启动链白送增益**（§3）→ 靠"基线训透 + test 终审"对冲；想要干净归因再开 `--sweep` 版（第二晚）。
5. **API 故障**（v6 教训）→ 建议顺手把 agent.py `call_deepseek` 的重试拉长（3 次 → 8 次、退避 5s→2n s），不然重演 24 轮全灭。
6. **find_output 碰撞守卫仍未落地**（手册 §9 待办）→ 本次已清 runs/，靠纪律兜底；若跑过 v5 又没有同名残留，问题不大。
7. **中文类别名在服务器终端显示为 `____`**（手册 §7.5）→ 纯显示问题；若嫌难看，data.yaml 可用英文名（编号 0-3 不变）。
8. **负样本进训练**：ultralytics 对空 label 图正常当作背景，没问题；但 val/test 若全负样本，mAP 会异常，切分时保证每个 split 的正负比例 ≈ 2:1。

---

## 8. 决策记录（2026-08-24 已拍板）

| 问题           | 决定                                                           |
| -------------- | -------------------------------------------------------------- |
| 官方预训练权重 | **yolov8n.pt**（推荐项）                                       |
| 6 张丁坝缺失图 | **按当前 301 张跑**                                            |
| 切分比例       | **70/15/15**（train 211 / val 45 / test 45，已执行并通过校验） |
| gate 阈值      | **min-gain 0.005 / ap50-floor 0.05**（已写入 gate.py 默认值）  |

## 9. 已完成清单（2026-08-24 实做，本地）

- ✅ `split_data.py` 新增并执行：分组+按类分层切分 70/15/15；
  输出 `data/merged_yolo_zh/images|labels/{train,val,test}` + `data.yaml` +
  `reports/split_report.json` + `reports/split_manifest.csv`；校验全过（1:1 标签、组内完整、
  301 张无重复、val/test 每类 ≥6 框、背景 15/15/70）。
- ✅ `all.txt` 重写（301 行全 UTF-8 可解析）；`data/__MACOSX/` 删除；`README.md` 更新切分现状。
- ✅ `train.py`：PROXY_DATA → 新 yaml；锚点 epochs 100→50 / batch 14→32 / patience 50→10 /
  imgsz 保持 640；lr0 默认 0.008→None（旧链遗产作废）；`--weights` default → yolov8n.pt。
- ✅ `agent.py`：PROXY_YAML → 新 yaml；BEST_INIT → yolov8n.pt；baseline 显式 `--epochs 120`（链头训透）；
  API 重试 3→8 次 + 退避封顶 120s（v6 的 24 轮 API 全灭教训）；帮助文案更新。
- ✅ `gate.py`：默认 min-gain 0.005 / ap50-floor 0.05（含理由注释）。
- ✅ `program.md`：整体重写（4 类结构损伤议程 + val 噪声警告 + test 终审纪律 + 死参数物理知识）。
- ✅ `.gitignore`：追加 `data/merged_yolo_zh/`、`data/__MACOSX/`、`progress.md`。
- ✅ `autoresearch运维手册.md`：§10.1 版本表 v6 归档 / v7 新增；新增 §11（v7 任务切换详录）。
- ✅ 全部脚本 `py_compile` 通过；data.yaml 可被 pyyaml 正常解析。
- ✅ **2026-08-24 上机实测坑已修**：ultralytics 把 data.yaml 的 `path` 按当前工作目录解析，
  `path: .` 会找 `<CWD>/images/val` 报 FileNotFound → split_data.py 已改为输出**绝对路径**；
  服务器上现有 data.yaml 需手动改一行（sed 命令见 `autoresearch运维手册.md` §11.5）。
- ✅ **2026-08-25 低风险瘦身**：`proxy.py` 删除（旧任务死代码，git 历史可捞）；`.gitignore`
  改为 `*.pt` 统一挡权重文件（yolov8n.pt/yolo26n.pt/yolov8l.pt 出 git）、去掉 `agent.lock` 残留项。

**下一步（你来做，按 §6 启动）**：上传 → 提交 → `python agent.py --rounds 50 --init-weights yolov8n.pt`
（服务器上 `yolov8n.pt` 会自动下载或提前上传；**先确认 data.yaml 的 path 是绝对路径**）。

---

## 10. 伪标注扩数据 + 组合重训（2026-08-28 下午）

### 10.1 数据流水线

| 步骤               | 说明                                                           | 数量                         |
| ------------------ | -------------------------------------------------------------- | ---------------------------- |
| 原始证据帧         | `raw_evidence_frames`（71 视频 / 2068 帧，干净原图，稀疏采样） | 2068                         |
| 带教 conf=0.1 检出 | `labels` 5 列未存 conf，误报多                                 | 2481 框                      |
| 本机 conf=0.3 重检 | `clean_pseudo_labels.py`                                       | 362 框                       |
| 二次筛选           | `apply_second_filter.py`，73 张误报/坏帧转背景（0 框）         | → 288 张（215 正 + 73 背景） |
| 转 5 列            | `to5col.py`，正样本去掉 conf                                   | 215 正样本                   |

### 10.2 组合数据集（并列，不切分）

- `data/` 下并列两目录：`merged_yolo_zh/`（301 张全量）+ `AllOriginal0.3_kept/`（288 张）。
- `data_combined.yaml`：train = val = `[merged_yolo_zh 全部 + AllOriginal0.3_kept]`，共 **589 张**（刻意 train=val，过拟合目标）。

### 10.3 组合重训（retrain_combined_full）

配置：adamw / lr0=0.003 / 250 epochs / imgsz 1792 / batch 8 / patience 0（关早停，跑满）。

结果（best.pt 在 val=train 集上验证，589 图 / 560 实例）：

| 类                   | P     | R     | mAP50 | mAP50-95 |
| -------------------- | ----- | ----- | ----- | -------- |
| 全部                 | 0.802 | 0.851 | 0.909 | 0.705    |
| 构件错位 (n=95)      | 0.831 | 0.914 | 0.944 | 0.748    |
| 可见冲刷裂口 (n=165) | 0.785 | 0.848 | 0.902 | 0.702    |
| 水下冲刷破损 (n=127) | 0.758 | 0.799 | 0.849 | 0.677    |
| 可见结构破损 (n=49)  | 0.832 | 0.843 | 0.949 | 0.694    |

耗时：250 epochs / 1.428 h。

### 10.4 备注

- train.py 加 `patience 0` 锚点（v7.6.1，指纹 `6bca848bd780788f`）。
- train=val，反映"记忆/拟合"水平；泛化能力未测（需另留没见过的新帧）。

---

## 11. 数据增强对比：保守 vs 常规增强 vs 增强KEEP版（2026-08-28）

> 其余训练策略不变（adamw / lr0=0.003 / 250ep / imgsz 1792 / batch 8 / patience 0），只改**数据增强**。

### 11.1 参数对比

| 参数         | 默认（保守） | 常规增强版（试过） | **增强KEEP版（推荐）** |
| ------------ | ------------ | ------------------ | ---------------------- |
| hsv_h        | 0.01         | 0.015              | 0.01                   |
| hsv_s        | 0.25         | 0.30               | **0.30**               |
| hsv_v        | 0.20         | 0.20               | 0.20                   |
| degrees      | 0.0          | 10                 | 0.0                    |
| translate    | 0.03         | 0.10               | 0.03                   |
| scale        | 0.10         | 0.50               | 0.10                   |
| shear        | None         | 5                  | **5**                  |
| perspective  | 0.0          | 0.0005             | 0.0                    |
| flipud       | None         | None               | None                   |
| fliplr       | 0.5          | 0.5                | 0.5                    |
| mosaic       | 0.0          | 0.6                | **0.6**                |
| mixup        | 0.0          | 0.05               | **0.05**               |
| close_mosaic | None         | None               | None                   |
| erasing      | 0.0          | 0.2                | 0.0                    |

### 11.2 依据

- **常规增强版**（degrees/scale/translate/perspective/erasing 拉高）：实测 **0.594**，低于保守版 0.705 —— 泛化向增强与"过拟合/伪标注"目标相悖（打乱训练分布 → 记忆分下降），弃用。
- **增强KEEP版（推荐）**= 保守版 + 3个已验证 KEEP（hsv_s=0.30、mosaic=0.6、shear=5）+ mixup 0.05；其余全部回保守值（degrees 0 / scale 0.10 / translate 0.03 / erasing 0）。既不伤记忆分，又保留已验证的正向增强。

### 11.3 结果对比（best.pt 在 val=train 集上验证）

**整体：**

| 版           | mAP50-95  | mAP50     | P         | R     | 备注                   |
| ------------ | --------- | --------- | --------- | ----- | ---------------------- |
| 默认（保守） | 0.705     | 0.909     | 0.802     | 0.851 | retrain_combined_full  |
| 常规增强版   | 0.594     | 0.911     | 0.875     | 0.833 | 效果不佳               |
| 增强KEEP版   | **0.707** | **0.937** | **0.888** | 0.869 | retrain_proven（推荐） |

**逐类（mAP50-95）：**

| 类           | 默认（保守） | 常规增强版 | 增强KEEP版 |
| ------------ | ------------ | ---------- | ---------- |
| 构件错位     | 0.748        | 0.595      | 0.743      |
| 可见冲刷裂口 | 0.702        | 0.567      | 0.716      |
| 水下冲刷破损 | 0.677        | 0.582      | 0.620      |
| 可见结构破损 | 0.694        | 0.631      | **0.751**  |

**逐类明细（增强KEEP版 retrain_proven）：**

| 类                   | P     | R     | mAP50 | mAP50-95 |
| -------------------- | ----- | ----- | ----- | -------- |
| 全部 (589/560)       | 0.888 | 0.869 | 0.937 | 0.707    |
| 构件错位 (n=95)      | 0.952 | 0.873 | 0.974 | 0.743    |
| 可见冲刷裂口 (n=165) | 0.859 | 0.831 | 0.903 | 0.716    |
| 水下冲刷破损 (n=127) | 0.798 | 0.797 | 0.892 | 0.620    |
| 可见结构破损 (n=49)  | 0.798 | 0.976 | 0.979 | 0.751    |

**结论**：增强KEEP版整体最优（mAP50-95 0.707、mAP50 0.937、P 0.888），**可见结构破损提升最明显**（0.694→0.751）；唯一下降的是**水下冲刷破损**（0.677→0.620，mAP50-95）——其余类持平或提升。

> 注：上图"增强KEEP版"对应实际 run 名 **`retrain_proven0831`**（best.pt = 589/560、0.707）。

---

## 12. 伪标注污染问题（发现与修正，2026-08-31）

### 12.1 现象

用 retrain_proven0831 对 `raw_evidence_frames` 做伪标注（conif-class 0.35/0.45/0.55/0.4）后，`pseudo_clean_retrain_proven0831_boxed` 里出现**大量"干净水面/堤坝帧被高置信框出损伤"的误报**（conf 中位高达 0.72-0.76，错位/裂口多为 0.04-0.05 宽的**水波/纹理小框**）。

### 12.2 根因：伪标注自污染

1. conf=0.3 生成伪标注时，把**水波/堤坝边缘/光影等纹理小框当成了"裂口/错位"**，混进 `AllOriginal0.3_kept` 的"正样本"（只做几何/置信过滤，未人工核）；
2. train=val 过拟合，模型把这些**"干净区域=损伤"的误报标签记进去**；
3. 过拟合模型泛化差，用于**新帧**时把学到误报pattern到处套 → 高置信(FPs)。**训练标签本身错 → 模型学错 → 反馈到新帧**。

### 12.3 修正

- 人工核对，清空点名误报帧的 label（074 一批 + 026/027_7193 + 067_002998 + 066_001506 + 016_0006294/0006445 等），转背景（正样本 215→205，背景 73→83）。
- **加负样本**：从 `AllOriginal0.3` 空标签帧分层抽 **200 张**（`AllOriginal_neg`，跨 71 视频、seed=0），提升背景占比。
- **data_combined.yaml 扩为三数据集**：merged_yolo_zh + AllOriginal0.3_kept + AllOriginal_neg（train=val 三者，共 789 张，正:背景 ≈ 416:373 ≈ 1.1:1）。

### 12.4 结论

伪标注**不能直接当监督**（尤其低置信/小框误报）；需①人工/更严清洗，②补足背景样本防"见啥都框"，③后续尽量用**干净人工标注**打底 + 伪标注作高置信补充。

---

## 13. 三数据集 + 负样本扩充重训

- 数据集：`merged_yolo_zh`(301) + `AllOriginal0.3_kept`(205正/83背) + `AllOriginal_neg`(200背) = **789**；train=val 三者合并。
- 配置：adamw / lr0=0.003 / 250ep / imgsz 1792 / batch 8 / patience 0。
- run 名：`retrain_0831_3set`。

**结果（best.pt 在 val=train 集验证，786/557）：**

| 类                   | P     | R     | mAP50 | mAP50-95 |
| -------------------- | ----- | ----- | ----- | -------- |
| 全部                 | 0.805 | 0.859 | 0.909 | 0.673    |
| 构件错位 (n=93)      | 0.819 | 0.906 | 0.944 | 0.708    |
| 可见冲刷裂口 (n=165) | 0.783 | 0.791 | 0.874 | 0.672    |
| 水下冲刷破损 (n=127) | 0.750 | 0.799 | 0.861 | 0.578    |
| 可见结构破损 (n=49)  | 0.866 | 0.941 | 0.956 | 0.733    |

> 评估：整体 0.673 略低于 2 集 KEEP 版（0.707），但这是"加背景稀释"的正常现象。**带教满意**——重点在本版对真实视频误报明显减少（负样本起效）。水下冲刷破损仍最弱（0.578）。

---

## 14. 召回强化版（数据固定，提召回率，已训练，效果不佳，废弃）

> 目标：数据固定，把模型调成**更"贪"（召回高、漏检少）**，用于伪标注多捞框。代价是误报/精确度上升。
> 思路：① 更多 epochs 拟合更深；② 强化定位弱化分类；③ **推理时降 conf**（最直接提召回）。

### 14.1 训练配置

```bash
python train.py --proxy --weights yolov26s.pt \
    --data data/data_combined.yaml --name retrain_recall \
    --epochs 500 --cos_lr \
    --box 5.0 --cls 0.4 --lr0 0.005
```

- `--epochs 500`（原 250 翻倍）+ `--cos_lr`（晚期学习率平滑下降，收敛更稳）；
- `--box 5.0`（默认 7.5 降一点，避免过度追求框准而漏检——先找得到再谈准）；
- `--cls 0.4`（默认 0.5，分类惩罚略降，少"判太苛而不敢框"，利稀有类结构破损）；
- `--lr0 0.005`（AdamW 稍高，配 cos_lr，收敛更充分）。

### 14.2 推理（关键：降 conf）

```bash
yolo predict model=runs/detect/runs/detect/retrain_recall/weights/best.pt \
    source="data/长航对内建筑物/xxx.mp4" imgsz=1792 conf=0.2 save=True
```

### 14.3 诚实的代价

- 数据固定 → 堆 epochs 只提升"对现有数据的拟合/召回"，不会让模型见过"新损伤类型"（召回天花板由标注量决定）；
- 提召回 = 更贪：框多、漏检少，但**误报↑、精确↓、对新帧更过拟合**；
- 若误报太多 → 回调：conf 0.2→0.3、或 cls 回 0.5、或 epochs 回 350。

### 14.4 结果（实测：召回未升，方向有误）

| 版           | P     | R         | mAP50 | mAP50-95 | 备注                        |
| ------------ | ----- | --------- | ----- | -------- | --------------------------- |
| 三数据集基线 | 0.805 | **0.859** | 0.909 | 0.673    | retrain_0831_3set           |
| 召回强化版   | 0.848 | **0.825** | 0.920 | 0.665    | retrain_recallStrength_0903 |

**结论：本版召回反而下降（0.859→0.825）、精确率上升（0.805→0.848），方向有误。**

原因：YOLO 的召回主要由**推理阶段的置信度阈值（conf）**控制，而非训练侧的 box / cls / lr0 超参。本版降低 box 权重、提高 lr0，使模型更偏保守（框少而准），与"提召回"目标相反。**提召回的正确做法是推理时降低 conf（如 0.2 至 0.15），而非调整上述训练超参。**

---

## 15. 数据集来源与规模汇总（2026-09-03）

> 明细见独立文档 `数据集汇总.md`。本节仅记录来源与规模，便于追溯。

| 数据集                  | 图片总数 | 带框（正） | 不带框（背景） | 框数 | 来源                                                          |
| ----------------------- | -------- | ---------- | -------------- | ---- | ------------------------------------------------------------- |
| merged_yolo_zh          | 301      | 201        | 100            | 277  | 项目原始人工标注数据集（manifest 307，缺 6 张丁坝图）         |
| raw_evidence_frames     | 2068     | —          | —              | —    | 带教提供视频抽取的证据帧（71 视频目录，无标注，另有索引 CSV） |
| AllOriginal0.3          | 2068     | 291        | 1777           | 362  | 模型对 raw_evidence_frames 的 conf=0.3 检测输出               |
| AllOriginal0.3_filtered | 249      | 249        | 0              | 312  | filter_pseudo.py 过滤中间产物（未直接用于训练）               |
| AllOriginal0.3_kept     | 288      | 205        | 83             | 272  | 由 AllOriginal0.3 抽正样本 + 人工筛选修正（清空 10 帧误报）   |
| AllOriginal_neg         | 199      | 0          | 199            | 0    | 由 AllOriginal0.3 空标签帧分层抽样（seed=0），背景扩充        |
| all_video_detect_yolo   | 2068     | 2068       | 0              | 2481 | 带教侧 conf=0.1 检测结果，误报多，未参与训练                  |

**训练组合：**

| 组合     | 组成                                 | 总数 | 带框 | 背景 | 正负比   | 对应版本                                       |
| -------- | ------------------------------------ | ---- | ---- | ---- | -------- | ---------------------------------------------- |
| 两数据集 | merged_yolo_zh + AllOriginal0.3_kept | 589  | 406  | 183  | 2.2 : 1  | retrain_combined_full、retrain_proven0831      |
| 三数据集 | 上述 + AllOriginal_neg               | 788  | 406  | 382  | 1.06 : 1 | retrain_0831_3set、retrain_recallStrength_0903 |

**类别分布（训练用，框数）：** 构件错位 103，可见冲刷裂口 236，水下冲刷破损 159，可见结构破损 51（最少，为当前短板）。

**生成链路：** 原始视频 → raw_evidence_frames（2068 帧）→ conf=0.3 检测 → AllOriginal0.3 → 抽正样本+人工修正 → AllOriginal0.3_kept（288）→ 空标签分层抽样 → AllOriginal_neg（199）→ 与 merged_yolo_zh 并列组合 → data_combined.yaml（589 / 788）。

---

## 16. 模型推理测试方法（2026-09-03）

用于拿训练好的权重做实际检测验证。当前推荐权重为 `retrain_0831_3set`（三数据集+负样本）。

可用权重一览（服务器 `runs/detect/runs/detect/` 下）：

| 模型                        | 路径                                                                | 说明                             |
| --------------------------- | ------------------------------------------------------------------- | -------------------------------- |
| retrain_0831_3set           | runs/detect/runs/detect/retrain_0831_3set/weights/best.pt           | 推荐（三数据集+负样本）          |
| retrain_recallStrength_0903 | runs/detect/runs/detect/retrain_recallStrength_0903/weights/best.pt | 召回强化版（实测召回未升）       |
| retrain_proven0831          | runs/detect/runs/detect/retrain_proven0831/weights/best.pt          | 两数据集 KEEP 版（真实误报偏多） |

### 16.1 测单张图片

```bash
cd ~/kube-user/CodeBase_YangJunjie/helmet_detection/autoresearch
yolo predict model=runs/detect/runs/detect/retrain_0831_3set/weights/best.pt \
    source="data/某张图.jpg" \
    imgsz=1792 conf=0.3 \
    save=True save_txt=True save_conf=True \
    project=runs/infer name=single_test
```

输出：`runs/infer/single_test/某张图.jpg`（带框）+ `labels/某张图.txt`（框坐标与置信度）。

### 16.2 测整个文件夹（一批图片）

```bash
yolo predict model=runs/detect/runs/detect/retrain_0831_3set/weights/best.pt \
    source="data/待测图片文件夹" \
    imgsz=1792 conf=0.3 \
    save=True save_txt=True save_conf=True \
    project=runs/infer name=folder_test
```

输出：`runs/infer/folder_test/` 下每张图的带框版本 + `labels/` 下每张图一个 txt。

注意：`source=文件夹` 不会递归子文件夹。若待测目录内还有子目录，改为遍历：

```bash
find data/待测图片文件夹 -iname "*.jpg" -o -iname "*.png" | while read f; do
  yolo predict model=runs/detect/runs/detect/retrain_0831_3set/weights/best.pt \
      source="$f" imgsz=1792 conf=0.3 save=True project=runs/infer name=each_test
done
```

### 16.3 参数说明

| 参数           | 建议值                           | 说明                                    |
| -------------- | -------------------------------- | --------------------------------------- |
| imgsz          | 1792                             | 必须与训练一致，否则性能下降            |
| conf           | 0.3（稳）/ 0.2（召回多、误报多） | 想少误报调高（0.4 至 0.5），想多框调低  |
| save           | 开                               | 输出带框图片                            |
| save_txt       | 开                               | 输出标签 txt                            |
| save_conf      | 开                               | 标签中包含置信度                        |
| project / name | runs/infer/<名称>                | 指定输出目录，避免落在默认 predict 目录 |

### 16.4 结果统计（可选）

```bash
python summarize_detect.py --dir runs/infer --out runs/infer_summary.csv
```

按模型与视频（或图片组）汇总框数、逐类框数、小框数，用于判断误报情况。

### 16.5 本地运行的说明

本地（Windows）未安装 ultralytics，如需本地运行需先安装：

```bash
pip install ultralytics
yolo predict model="D:\CodeBase\helmet_detection\autoresearch\runs\detect\runs\retrain_0831_3set\weights\best.pt" source="D:\Dataset\某图.jpg" imgsz=1792 conf=0.3 save=True
```

本地显卡为 GTX 1660 Ti（6GB），1792 推理偏紧且速度慢，建议仍在服务器执行，本地仅用于查看结果。
