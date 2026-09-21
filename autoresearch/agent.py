"""agent.py —— 直调 DeepSeek API 的自治研究循环（服务器版）

流程：组装 prompt → DeepSeek 返回"改后的整个 train.py + 假设"(JSON) →
driver 校验并落盘 → 代理训练 → 评测 → gate 裁决 → keep/revert → 下一轮

安全设计：模型拿不到 shell，只输出 JSON 建议；driver 负责校验（py_compile、
diff ≤ 20 行、预算超时）并执行，破坏最多被 git reset --hard 收回。
"""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

# ---------- 配置 ----------
# ⚠️ 换模型/换服务（如 Qwen/vLLM）只改环境变量，不用改代码：
#   export DEEPSEEK_API_KEY=dummy            # 任意非空字符串即可（vLLM 也不校验）
#   export DEEPSEEK_API_URL=http://<host>:<port>/v1/chat/completions   # base_url 需补 /chat/completions
#   export DEEPSEEK_MODEL=<模型的准确名字>    # 用 curl .../v1/models 查准
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "dummy")   # 默认 dummy：本地 vLLM 网关不校验 key；空串会被启动检查拦截
API_URL = os.environ.get("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")
MODEL   = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")
MAX_TOKENS = int(os.environ.get("DEEPSEEK_MAX_TOKENS", "8192"))   # train.py≈5k token + JSON 包裹≈7k；8192 足够；太大只会更慢
# Qwen/vLLM 单次请求（大输入 + 输出整个 train.py）可能 >180s；超时加大并做成可调。
# ⚠️ 实测（2026-08-25）服务端网关在 ~600s 处主动断连（RemoteDisconnected）→ 客户端超时调再大也没用，
#    只能靠“让请求更快”（关 guided-JSON、降 max_tokens、降并发/错峰）来让它在 600s 内完成。
API_TIMEOUT = int(os.environ.get("DEEPSEEK_TIMEOUT", "1200"))      # 单次请求超时（秒）
# vLLM 的 response_format=json_object 用 guided decoding 采样，比自由生成明显慢（并发下更甚）。
# 切 Qwen 且嫌慢 → export DEEPSEEK_JSON_MODE=free（不请求强制 JSON，靠 parse_json 兜底抠对象）。
JSON_MODE = os.environ.get("DEEPSEEK_JSON_MODE", "strict")         # strict=带 response_format(默认)；free=不带（Qwen 加速用）

TRAIN_PY      = "train.py"
AGENDA        = "program.md"
GATE          = "gate.py"
EVALUATE      = "evaluate.py"
RESULTS       = "results.tsv"
BASELINE      = "baseline_proxy.txt"
CURRENT_BEST  = "current_best.txt"
PROGRESS      = "progress.md"  # 模型自记的实验记忆：每轮一行概要，下次 prompt 先喂它的尾部
PROXY_YAML    = "data/merged_yolo_zh/data.yaml"  # v7：4 类结构损伤，分组切分后的 train/val/test
BEST_INIT     = "yolov26s.pt"  # v7.3：YOLO 官方预训练权重（带教诊断同款 yolo26s）；服务器无此文件时 ultralytics 自动联网下载
# ⚠️ 评测分辨率必须跟训练锚点一致（v7.3.1 修正）：evaluate.py 默认 640（老配置遗留），
# 不传会让 1792 训练的模型在 640 下评测 → 数值系统性偏低（v7.3 基线 0.0483 就是 640 下测的）。
# 与 train.py 的 --imgsz 锚点保持同步。
EVAL_IMGSZ    = "1792"
MAX_DIFF_LINES = 20
MAX_NO_KEEP    = None  # 默认禁用早停；显式传 --no-keep-limit N 才启用

HERE = os.path.dirname(os.path.abspath(__file__))

def find_output(name, rel):
    """在 runs/ 下找 <name>/<rel>，返回存在的路径，找不到返回 None。

    runs 布局随 ultralytics 版本/设置变化，历史出现过两种：
    双前缀 runs/detect/runs/detect/...（v1-v6 实测；project 被再套一层）
    与单前缀 runs/detect/...（v7 2026-08-25 实测；见运维手册 §11.6）。
    依次尝试：双前缀 → 单前缀 → runs/<name> → runs/runs/detect/<name>。
    ⚠️ 若 runs/ 残留同名旧目录（ultralytics 会自增成 <name>-2），这里会命中旧目录 → 假评测
    （v5 事故 §7.16）——所以每次开新 run 前必须清空 runs/。
    """
    for base in ("runs/detect/runs/detect", "runs/detect", "runs", "runs/runs/detect"):
        p = os.path.join(base, name, rel)
        if os.path.exists(os.path.join(HERE, p)):
            return p
    return None


def sh(cmd):
    """跑一条短命令（git / py_compile），失败即抛。"""
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"命令失败({p.returncode}): {' '.join(cmd)}\n{(p.stderr or p.stdout or '')[-1500:]}")
    return p.stdout.strip()


def run_cmd(cmd, timeout=600, desc="命令"):
    """跑训练/评测这种长命令：超时即抛（预算兜底）。"""
    try:
        p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{desc}超时({timeout}s): {' '.join(cmd)}")
    if p.returncode != 0:
        raise RuntimeError(f"{desc}失败({p.returncode}): {' '.join(cmd)}\n{(p.stderr or p.stdout or '')[-1500:]}")
    return p.stdout


# ---------- LLM API（DeepSeek / Qwen / 任何 OpenAI 兼容服务）----------
def call_deepseek(system, user, max_retry=8):
    """调 LLM。max_retry=8 + 退避封顶 120s（v7 加固：v6 曾因 API 故障
    连续 24 轮"API 重试耗尽"，重试太短一轮就报废）。
    v7.6 增强：Qwen/vLLM 若不支持 response_format（400），自动降级为纯文本重试。"""
    if not API_KEY:
        raise RuntimeError("未设置 DEEPSEEK_API_KEY（任何非空字符串即可，vLLM 网关不校验）")
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": 0.7,
        "max_tokens": MAX_TOKENS,
    }
    if JSON_MODE != "free" and "response_format" not in body:
        body["response_format"] = {"type": "json_object"}
    if not isinstance(API_URL, str) or not API_URL:
        raise RuntimeError("API_URL 未正确设置（需含 /chat/completions）")
    for attempt in range(max_retry):
        req = urllib.request.Request(API_URL, data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {API_KEY}",
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=API_TIMEOUT) as r:
                resp = json.loads(r.read().decode())
            return resp["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            if e.code == 400 and "response_format" in body:
                print("[driver] API 400（可能是 Qwen 端点不支持 response_format），降级为纯文本重试…")
                body.pop("response_format")
                continue
            if e.code in (429,) or e.code >= 500:
                wait = min(5 * (2 ** attempt), 120)
                print(f"[driver] API {e.code}，{wait}s 后重试…（第 {attempt+1}/{max_retry} 次）")
                time.sleep(wait)
                continue
            raise
        except Exception as e:
            print(f"[driver] API 异常: {e}，5s 后重试…（第 {attempt+1}/{max_retry} 次）")
            time.sleep(5)
    raise RuntimeError("API 重试耗尽")


def parse_json(text):
    """解析模型输出为 JSON：剥围栏 → 直接解析 → 兜底"提取文本中第一个 {...} 对象"。

    Qwen/vLLM 服务对 JSON 指令遵守度可能低于 DeepSeek（喜欢在外面包层解释文字），
    兜底能救回大多数坏输出；实在提不出对象才抛错（该轮作废，不烧 GPU）。
    """
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    raise ValueError("模型输出不是有效 JSON，且提取不到 JSON 对象：%s" % text[:200])


# ---------- prompt 组装 ----------
SYSTEM_TPL = """你是 YOLO 超参研究的自治 agent。必须逐条遵守以下协议：

## 研究议程
{agenda}

## 单轮协议
1. 每次只验证一个假设。看当前 train.py，围绕这条假设做一次最小改动。
2. 你输出的 train_py 字段必须是【改动后的整个 train.py 全文】，
   只允许改你要验证的那一两行，其余部分逐字保留，别动注释和格式。
   train_py 必须是纯 Python 代码字符串：严禁 ``` 代码围栏、Markdown、
   说明文字或任何前后缀，首行就必须是代码（import / 文档字符串 / 注释）。
3. 严禁改动：--proxy 相关逻辑、数据路径、类别编号、评测/gate 调用。
   diff 超过 20 行的改动会被直接拒绝。
4. hypothesis 必须一句话说清原理。

## 输出格式（严格 JSON，不要输出任何多余文字）
{{
  "hypothesis": "一句话假设，例：hsv_s=0.4 让橙红救生衣与火苗颜色更鲁棒",
  "note": "本轮一句话自记（做了什么 + 预期），会写入 progress.md 记忆，下次会先读它",
  "train_py": "改动后的整个 train.py 全文（必须给出完整文件）"
}}"""


def read_text(p):
    with open(os.path.join(HERE, p), encoding="utf-8") as f:
        return f.read()


def read_train_py():
    return read_text(TRAIN_PY)


def verdict_table():
    """本轮全部已裁决行的权威摘要（expNN → verdict → tag），喂给模型当"已测过"全量记忆。
    KEEP/REVERT/ERROR 全部按行压缩给模型，杜绝"换个措辞重试已裁决参数"
    （ERROR 是预检拦截没真训，保留但标记 ERROR）。见运维手册 §4.4。
    """
    p = os.path.join(HERE, RESULTS)
    if not os.path.exists(p):
        return ""
    out = []
    with open(p, encoding="utf-8") as f:
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) < 3 or not parts[0].startswith("exp"):
                continue
            verdict = parts[2].strip()
            if verdict not in ("KEEP", "REVERT", "ERROR"):
                continue
            tag = parts[3] if len(parts) > 3 else ""
            out.append(f"{parts[0]}\t{verdict}\t{tag[:70]}")
    return "\n".join(out)


# ---------- 软性合法参数表 ----------
TRAIN_ARG_WHITELIST = [
    # 训练策略
    "optimizer", "lr0", "lrf", "momentum", "weight_decay",
    "warmup_epochs", "warmup_momentum", "warmup_bias_lr", "cos_lr",
    "box", "cls", "dfl", "dropout",  # label_smoothing 8.4.115 弃用（死参数）
    # 数据增强
    "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
    "perspective", "flipud", "fliplr", "mosaic", "mixup", "close_mosaic",
    # 预算/数据（只读参考，模型不该乱动，但合法）
    "data", "epochs", "imgsz", "batch", "patience", "name", "device",
]


def valid_train_args():
    """与 ultralytics DEFAULT_CFG 求交集，只保留本环境确实合法的参数名。
    模型私自新增的参数会被 train.py 的 DEFAULT_CFG 过滤兜底；ultralytics 导入失败退回静态白名单。
    """
    try:
        from ultralytics.cfg import DEFAULT_CFG
        # ⚠️ 必须 hasattr，不能写 `k in DEFAULT_CFG`：其 `in` 恒返回 False，会清空整表
        return [k for k in TRAIN_ARG_WHITELIST if hasattr(DEFAULT_CFG, k)]
    except Exception:
        return list(TRAIN_ARG_WHITELIST)


# ---------- progress.md：模型自记的实验记忆 ----------
def progress_tail(n=120):
    """读 progress.md 尾部（默认 120 行），喂给模型当"之前试过什么"的记忆。"""
    p = os.path.join(HERE, PROGRESS)
    if not os.path.exists(p):
        return ""
    with open(p, encoding="utf-8") as f:
        return "".join(f.readlines()[-n:]).strip()


def append_progress(round_no, text):
    """把本轮结果追加到 progress.md，一行一条：expNN\t<概要>\t<mAP>\t<verdict>。

    text = 模型自记的 note（缺省退回 hypothesis / 错误信息）。mAP/verdict 从
    results.tsv 尾行镜像，保证与权威日志一致。progress.md 已 gitignore：
    REVERT 的 git reset 不会抹掉这份记忆。
    """
    mAP, verdict = "-", ""
    rp = os.path.join(HERE, RESULTS)
    if os.path.exists(rp):
        with open(rp, encoding="utf-8") as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        if lines:
            parts = lines[-1].split("\t")
            # ⚠️ 行名可能是 expNN_slug_eval（带 _eval 后缀），精确匹配会落空，用前缀匹配兜住
            if len(parts) >= 3 and (parts[0] == f"exp{round_no:02d}"
                                    or parts[0].startswith(f"exp{round_no:02d}_")):
                mAP = parts[1] if len(parts) > 1 and parts[1] else "-"
                verdict = parts[2]
    clean = lambda s: re.sub(r"[\t\n\r]+", " ", str(s))
    line = f"exp{round_no:02d}\t{clean(text)[:60]}\t{mAP}\t{verdict}"
    pp = os.path.join(HERE, PROGRESS)
    if not os.path.exists(pp):
        with open(pp, "w", encoding="utf-8") as f:
            f.write("run\t概要（模型自记，progress.md 自动追加）\tmAP50-95\tverdict\n")
    with open(pp, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_user(state):
    t = [f"## 上轮结果\n{state.get('last_summary', '（尚无）')}"]
    pt = progress_tail(120)
    if pt:
        t.append("## 实验记忆 progress.md（你之前每轮自记的概要，**先读它**：同一方向试过 ≥2 次就换方向）\n" + pt)
    vtab = verdict_table()
    if vtab:
        t.append("## 本轮全部已裁决实验（权威，来自 results.tsv，禁止原样重试——"
                 "参数已 REVERT 就换方向，别猜它「从没真测过」）\n" + vtab)
    bp = state.get("blocked_params", {})
    blocked = {k: v for k, v in bp.items() if v.get("n", 0) >= BLOCK_THRESHOLD}
    if blocked:
        t.append("## 本 run 硬黑名单参数（≥3 次 no-op/去重拦截，禁止再提，再提直接作废）\n"
                 + "、".join(f"{k}（已拦 {v['n']} 次：{v.get('reason', '')}）"
                             for k, v in sorted(blocked.items())))
    valid = valid_train_args()
    if valid:
        t.append("## 本环境合法可调参数（软性白名单，与 ultralytics DEFAULT_CFG 求交集）\n"
                 + "、".join(valid)
                 + "\n⚠️ 只改上面列出的参数在 argparse 里的 default 行。"
                 "**严禁新增 argparse 参数**——新增参数 ultralytics 不认，转发给 YOLO().train() 会直接 ERROR"
                 "（历史 exp62 --fl_gamma 已炸过；现在 train.py 里有 DEFAULT_CFG 兜底，私自新增 = 白改一轮）。")
    t.append("## 当前 train.py 全文\n```python\n" + read_train_py() + "\n```")
    t.append("本轮请围绕一条**新的**假设：先看上面 progress.md 与 results.tsv 的 tag/note 列，"
             "同一方向已出现 ≥2 次 REVERT 就换方向，别原样重试；只改 train.py 里需要验证的那一两行，"
             "然后输出 JSON（记得带 note 自记）。\n"
             "⚠️ 改超参必须真的改 argparse 里该参数的 default 行（如 default=None → default=0.005）；"
             "只改注释 / docstring / 空白 = 无效改动，本轮作废。")
    return "\n\n".join(t)


# ---------- 编辑校验与落地 ----------
def diff_lines():
    r = subprocess.run(["git", "diff", "--numstat", "--", TRAIN_PY],
                       cwd=HERE, capture_output=True, text=True)
    total = 0
    for ln in r.stdout.splitlines():
        parts = ln.split("\t")
        if len(parts) >= 2:
            for x in parts[:2]:
                if x != "-":
                    total += int(x)
    return total


def strip_fences(code):
    """容忍模型在 train_py 里误加 ```python 围栏：剥掉首尾围栏行。"""
    code = code.strip()
    if code.startswith("```"):
        lines = code.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        code = "\n".join(lines)
    return code


def apply_edit(new_train_py):
    if not isinstance(new_train_py, str) or len(new_train_py) < 50:
        raise ValueError("train_py 缺失或内容过短")
    new_train_py = strip_fences(new_train_py)
    if new_train_py == read_train_py():
        raise ValueError("模型未给出任何改动")
    with open(os.path.join(HERE, TRAIN_PY), "w", encoding="utf-8") as f:
        f.write(new_train_py)
    try:
        sh([sys.executable, "-m", "py_compile", TRAIN_PY])
    except Exception as exc:
        # 报错带原文，方便看清模型到底输出了什么
        head = "\n".join(new_train_py.splitlines()[:5])
        sh(["git", "checkout", "--", TRAIN_PY])
        raise ValueError(f"train.py 语法错误({exc}); 文件开头:\n{head}\n——已还原")
    total = diff_lines()
    print(f"[driver] diff {total} 行（上限 {MAX_DIFF_LINES}）")
    if total > MAX_DIFF_LINES:
        sh(["git", "checkout", "--", TRAIN_PY])
        raise ValueError(f"diff {total} 行超过上限 {MAX_DIFF_LINES}，已还原")
    return total


def save_proposal(round_no, code):
    """每轮把模型产出的 train_py 存到 proposals/expNN.py，REVERT 后仍可回查真实改动。"""
    d = os.path.join(HERE, "proposals")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"exp{round_no:02d}.py"), "w", encoding="utf-8") as f:
        f.write(code or "")


def archive_old_proposals():
    """新 run（start==1）开始时，把上一轮 run 的 proposals/exp*.py 归档到
    proposals/archive/<时间戳>/，让顶层只留本轮实验（轮次号全局递增会覆盖同名文件）。
    """
    d = os.path.join(HERE, "proposals")
    # ⚠️ 目录被清理（rm -rf proposals）时不能崩：2026-08-25 曾因此 FileNotFoundError 卡死启动
    os.makedirs(d, exist_ok=True)
    olds = sorted(fn for fn in os.listdir(d) if fn.startswith("exp") and fn.endswith(".py"))
    if not olds:
        return
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    adir = os.path.join(d, "archive", stamp)
    os.makedirs(adir, exist_ok=True)
    for fn in olds:
        shutil.move(os.path.join(d, fn), os.path.join(adir, fn))
    print(f"[driver] 归档旧 proposals {len(olds)} 个 → proposals/archive/{stamp}/")


def _default_cfg():
    """ultralytics 的 DEFAULT_CFG（懒加载）；拿不到返回 None（降级为只比非 None）。"""
    try:
        from ultralytics.cfg import DEFAULT_CFG
        return DEFAULT_CFG
    except Exception:
        return None


def _effective_config(code):
    """把 train_py 的 argparse 默认值解析成"实际生效的训练配置"。

    None = ultralytics 默认；改成默认值也算没改（no-op）。
    """
    import ast
    cfg = _default_cfg()

    def parse_defaults(src):
        tree = ast.parse(src)
        out = {}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument"):
                names = [a.value for a in node.args
                         if isinstance(a, ast.Constant) and isinstance(a.value, str)
                         and a.value.startswith("--")]
                if not names:
                    continue
                default = None
                for kw in node.keywords:
                    if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                        default = kw.value.value
                out[names[0][2:]] = default
        return out

    def resolve(d):
        resolved = {}
        for k, v in d.items():
            if v is None:
                if cfg is not None and hasattr(cfg, k):
                    resolved[k] = getattr(cfg, k)
                # cfg 拿不到时丢弃（None 不参与比较）
            else:
                resolved[k] = v
        return resolved

    return resolve(parse_defaults(code))


def effective_experiment(code):
    """提取模型产出 train_py 里"相对当前已提交 baseline"的真实实验参数集。

    只保留解析后与 baseline 不同的 (参数, 值)；注释 / 空白 / 文档字符串改动不影响
    default，不会计入。空集合 = 无效改动（no-op），应直接拦截不烧 GPU。
    """
    base = _effective_config(read_text(TRAIN_PY))
    prop = _effective_config(code)
    return set((k, v) for k, v in prop.items() if v != base.get(k))


def dedup_key(code):
    """给提案算一个"跨基线稳定"的重复检测键。

    只保留"既不是 ultralytics 默认、也不等于当前基线"的 (参数, 值)，避免基线漂移误判。
    """
    cfg = _default_cfg()
    base = _effective_config(read_text(TRAIN_PY))
    prop = _effective_config(code)
    key = set()
    for k, v in prop.items():
        if cfg is not None and hasattr(cfg, k) and v == getattr(cfg, k):
            continue            # = ultralytics 默认，没改
        if v == base.get(k):
            continue            # = 当前基线，没改（继承参数）
        key.add((k, v))
    return key


def tried_round_nos():
    """results.tsv 里真正跑过训练并出了裁决的轮次号（KEEP/REVERT）。

    ERROR 轮（gate 没跑到）的配置从没真训过，不算"已试过"，重复检测要跳过它们。
    """
    tried = set()
    p = os.path.join(HERE, RESULTS)
    if not os.path.exists(p):
        return tried
    with open(p, encoding="utf-8") as f:
        for ln in f:
            parts = ln.split("\t")
            if len(parts) < 3:
                continue
            m = re.match(r"exp(\d+)", parts[0].strip())
            if m and parts[2].strip() in ("KEEP", "REVERT"):
                tried.add(int(m.group(1)))
    return tried


def find_duplicate(round_no, key):
    """在 proposals/ 里找本轮之前"真跑过且实验参数相同"的轮次，返回其文件名或 None。

    只跟本轮 run 的 proposals 比（归档后顶层只剩本轮）；ERROR 轮没真训，跳过。
    """
    tried = tried_round_nos()
    d = os.path.join(HERE, "proposals")
    for fn in sorted(os.listdir(d)):
        if not fn.startswith("exp") or not fn.endswith(".py"):
            continue
        m = re.match(r"exp(\d+)", fn)
        if not m or int(m.group(1)) == round_no:
            continue
        if int(m.group(1)) not in tried:
            continue
        with open(os.path.join(d, fn), encoding="utf-8") as f:
            old_key = dedup_key(f.read())
        if old_key and old_key == key:
            return fn
    return None


# ---------- 参数族级防呆：预检拦截按族累计，≥阈值整族拉黑（写进 state 持久化） ----------
# dedup 只挡"完全相同 (参数,值)"，模型换个值就能无限重试；这里按族累计拦截次数
BLOCK_THRESHOLD = 3

# 预算/数据类是"只读参考"，不该因 no-op/去重被拉黑
_SKIP_PARAMS = {"data", "epochs", "imgsz", "batch", "patience", "name", "device"}


def extract_params(text):
    """从模型假设 / 错误消息里粗提取本环境参数名（白名单内，排除预算数据类）。"""
    if not text:
        return []
    return [k for k in TRAIN_ARG_WHITELIST
            if k not in _SKIP_PARAMS and re.search(rf"\b{k}\b", str(text))]


def bump_blocked(state, params, reason=""):
    """某参数再次被 no-op/去重拦截时记一次；累计 ≥ BLOCK_THRESHOLD 就整族拉黑。"""
    bp = state.setdefault("blocked_params", {})
    for k in set(params):
        e = bp.setdefault(k, {"n": 0, "reason": ""})
        e["n"] += 1
        if e["n"] >= BLOCK_THRESHOLD:
            e["reason"] = reason[:120] or f"本 run 已 {e['n']} 次被 no-op/重复拦截"


def is_blocked(state, param):
    bp = state.get("blocked_params", {})
    return bp.get(param, {}).get("n", 0) >= BLOCK_THRESHOLD


def noop_diagnostic(code, hypothesis):
    """给出 no-op 的具体原因：模型写了 default=X，但解析后等于基线/默认值 → 白改。

    只报告"写了非 None default 但解析后与基线相同"的参数，上限 3 条防刷屏。
    """
    base = _effective_config(read_text(TRAIN_PY))
    prop = _effective_config(code)
    cfg = _default_cfg()
    notes = []
    for k, v in prop.items():
        if len(notes) >= 3:
            break
        if v is None or v != base.get(k):
            continue  # 要么没写 default，要么确实改了 → 不是 no-op 的来源
        if cfg is not None and hasattr(cfg, k) and v == getattr(cfg, k):
            notes.append(f"{k}={v} 等于 ultralytics 默认值（改它=没改）")
        else:
            notes.append(f"{k}={v} 等于当前基线值（改它=没改）")
    claimed = extract_params(hypothesis)
    if claimed:
        notes.append(f"假设声称改 {claimed}")
    return "；".join(notes)


# ---------- 实验与裁决 ----------
def exp_slug(hypothesis):
    words = re.findall(r"[a-zA-Z0-9一-鿿]+", hypothesis)[:2]
    s = "_".join(words)
    return s[:24] if s else "exp"


def name_in_results(name):
    p = os.path.join(HERE, RESULTS)
    if not os.path.exists(p):
        return False
    with open(p, encoding="utf-8") as f:
        return any(name in ln for ln in f)


def log_error(name, err):
    """gate 无法运行的轮次（API/编辑/训练失败），按 gate 同款格式记一条 ERROR。

    gate.py 是 results.tsv 的唯一正常写入方；这里只在 gate 没跑到时兜底，保证日志不丢轮次。
    """
    clean = lambda s: re.sub(r"[\t\n\r]+", " ", str(s))
    p = os.path.join(HERE, RESULTS)
    if not os.path.exists(p):
        with open(p, "w", encoding="utf-8") as f:
            f.write("run\tmAP50-95\tverdict\ttag\treason\n")
    with open(p, "a", encoding="utf-8") as f:
        f.write(f"{name}\t-\tERROR\t\t{clean(err)}\n")


def no_keep_streak():
    """从 results.tsv 尾部数连续"无一 KEEP"的轮次（REVERT/ERROR 都算，BASELINE 跳过）。

    返回 (连续无 KEEP 数, REVERT 数, ERROR 数)。
    """
    p = os.path.join(HERE, RESULTS)
    if not os.path.exists(p):
        return 0, 0, 0
    with open(p, encoding="utf-8") as f:
        lines = f.read().splitlines()
    n = rev = err = 0
    for ln in reversed(lines):
        parts = ln.split("\t")
        if len(parts) < 3 or parts[0].strip() == "run":
            continue
        verdict = parts[2].strip()
        if verdict == "KEEP":
            break
        if verdict == "REVERT":
            n += 1
            rev += 1
        elif verdict == "ERROR":
            n += 1
            err += 1
    return n, rev, err


def keep_commit_short(round_no):
    """KEEP 轮的短 commit hash（commit message 以 expNN 开头）。"""
    try:
        return sh(["git", "log", "--format=%h", "--grep", f"^exp{round_no:02d} ", "-1"])
    except Exception:
        return ""


def write_summary(reason):
    """终止时自动生成 summary.md：统计 + top-3 改进 + 晋升全量复验建议 + 被否决但接近基线的尝试。

    已有手写 summary.md 时改写 summary-auto.md，不覆盖人工结论。
    """
    rows = []
    p = os.path.join(HERE, RESULTS)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            lines = f.read().splitlines()
        for ln in lines:
            parts = ln.split("\t")
            if len(parts) < 3 or parts[0].strip() == "run":
                continue
            score = None
            if len(parts) > 1 and parts[1].strip() != "-":
                try:
                    score = float(parts[1])
                except ValueError:
                    pass
            rows.append({"run": parts[0].strip(), "score": score, "verdict": parts[2].strip(),
                         "tag": parts[3].strip() if len(parts) > 3 else "",
                         "reason": parts[4].strip() if len(parts) > 4 else ""})

    total = sum(1 for r in rows if r["verdict"] in ("KEEP", "REVERT", "ERROR"))
    keeps = [r for r in rows if r["verdict"] == "KEEP"]
    reverts = [r for r in rows if r["verdict"] == "REVERT"]
    errors = [r for r in rows if r["verdict"] == "ERROR"]
    scored = [r for r in rows if r["score"] is not None]
    # 当前基线 = 最后一个 KEEP 的指标（gate 每 KEEP 都更新 baseline_proxy.txt）；
    # 一个 KEEP 都没有才退回 BASELINE 行，否则净增 vs 最初基线会虚高
    base = None
    for r in rows:
        if r["verdict"] == "KEEP":
            base = r
    if base is None:
        base = next((r for r in rows if r["verdict"] == "BASELINE"), None)

    L = []
    L.append("# autoresearch 终止报告（agent.py 自动生成）")
    L.append("")
    L.append(f"- **终止原因**：{reason}")
    L.append(f"- 总轮次（KEEP / REVERT / ERROR）：{total} = {len(keeps)} / {len(reverts)} / {len(errors)}")
    if base and base["score"] is not None:
        L.append(f"- 当前基线：{base['run']}，mAP50-95 = {base['score']:.4f}")
    L.append("")

    L.append("## Top-3 改进（按 mAP50-95）")
    L.append("")
    top = sorted(scored, key=lambda r: -r["score"])[:3]
    if top:
        L.append("| run | mAP50-95 | verdict | 假设 tag | 改动存档 |")
        L.append("|---|---|---|---|---|")
        for r in top:
            m = re.match(r"^exp(\d{2})", r["run"])
            archive = f"proposals/exp{m.group(1)}.py" if m else "（无存档）"
            if m and r["verdict"] == "KEEP":
                c = keep_commit_short(int(m.group(1)))
                if c:
                    archive += f"（git commit {c}）"
            L.append(f"| {r['run']} | {r['score']:.4f} | {r['verdict']} | {r['tag'][:50]} | {archive} |")
        L.append("")
        L.append("> 全量 diff：KEEP 轮 `git show <commit>`；其他轮见 `proposals/expNN.py`。")
    else:
        L.append("（无有效轮次）")
    L.append("")

    L.append("## 建议晋升全量复验（mAP50-95 高于基线）")
    L.append("")
    above = []
    if base and base["score"] is not None:
        above = sorted((r for r in scored if r["score"] > base["score"]),
                       key=lambda r: -r["score"])
    if above:
        for r in above:
            L.append(f"- **{r['run']}** {r['score']:.4f}（净增 {r['score'] - base['score']:+.4f}），"
                     f"verdict={r['verdict']}；tag：{r['tag'][:70]}")
            if r["reason"]:
                L.append(f"  - 裁决明细：{r['reason'][:220]}")
    else:
        L.append("（无 —— 没有任何轮次高于基线）")
    L.append("")

    L.append("## 被否决但接近基线（供人类复盘）")
    L.append("")
    near = sorted((r for r in scored if r["verdict"] == "REVERT"), key=lambda r: -r["score"])[:5]
    if near and base and base["score"] is not None:
        for r in near:
            L.append(f"- {r['run']} {r['score']:.4f}（差基线 {r['score'] - base['score']:+.4f}）：{r['tag'][:60]}")
    else:
        L.append("（无）")
    L.append("")

    target = "summary.md"
    if os.path.exists(os.path.join(HERE, target)):
        target = "summary-auto.md"  # 已有手写 summary 就不覆盖
    with open(os.path.join(HERE, target), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"[driver] 终止报告已写 {target}")


def run_experiment(round_no, hypothesis, diff_lines, init_weights=None):
    """跑一轮实验并裁决。

    init_weights 为 None = 默认热启动链：每轮从 current_best.txt（上一个 KEEP）起跑，
    KEEP 时基线前移（gate --save-baseline），与上一个 KEEP 比——爬坡语义。
    非 None（隔离扫描 --sweep）= 每轮都用同一固定 init 起跑，且【不】传 --save-baseline
    → 基线冻结为首次从固定 init 建的 baseline_proxy.txt，每轮跟同一参考比，归因才干净。
    """
    name = f"exp{round_no:02d}_{exp_slug(hypothesis)}"
    if name_in_results(name):
        print(f"[driver] {name} 已跑过，跳过（断点续跑）")
        return "SKIP", "", name

    best = init_weights if init_weights else read_text(CURRENT_BEST).strip()
    print(f"[driver] {round_no} 训练 {name}\n  假设: {hypothesis}\n  weights: {best}"
          + ("  [隔离扫描] 固定 init，不走 current_best" if init_weights else ""))
    run_cmd([sys.executable, "train.py", "--proxy", "--weights", best, "--name", name],
            timeout=14400, desc="训练")   # v7.4：1792+yolo26s/batch8/200ep 单轮约 1.5-3 小时，2 小时超时不够

    weights = find_output(name, "weights/best.pt")
    if not weights:
        raise RuntimeError(f"找不到 {name} 的训练产物（runs_dir 布局？）")

    eval_name = f"{name}_eval"
    run_cmd([sys.executable, EVALUATE, "--data", PROXY_YAML,
             "--weights", weights, "--split", "val", "--name", eval_name,
             "--imgsz", EVAL_IMGSZ],
            timeout=900, desc="评测")

    metrics = find_output(eval_name, "eval_metrics.txt")
    if not metrics:
        raise RuntimeError(f"找不到 {eval_name} 的评测产物（runs_dir 布局？）")
    gate_args = [sys.executable, GATE, "--metrics", metrics, "--baseline", BASELINE,
                 "--diff-lines", str(diff_lines), "--tag", hypothesis[:80]]
    if not init_weights:
        # 热启动链：KEEP 时基线前移（gate --save-baseline 把本轮指标存为新基线），下一轮与上一个 KEEP 比
        gate_args += ["--save-baseline", BASELINE]
    else:
        # 隔离扫描：基线【冻结】为固定 init 建的 baseline_proxy.txt，每轮跟同一参考比，KEEP 不前移
        pass
    p = subprocess.run(gate_args, cwd=HERE, capture_output=True, text=True, timeout=60)
    print(p.stdout or p.stderr)
    verdict = "KEEP" if p.returncode == 0 else "REVERT"

    summary = ""
    mp = os.path.join(HERE, metrics)
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            summary = " / ".join(f.read().splitlines()[-8:]).replace("\t", " ").strip()

    if verdict == "REVERT":
        sh(["git", "reset", "--hard"])
        print("[driver] REVERT → git reset --hard（train.py 已还原到上一个 KEEP）")
    else:
        sh(["git", "add", TRAIN_PY])
        sh(["git", "commit", "-m", f"exp{round_no:02d} {hypothesis[:60]}"])
        if init_weights:
            # 隔离扫描：KEEP = 本轮配置胜过【固定】init 基线；current_best 不参与下一轮，别动它
            print("[driver] KEEP → 已提交（隔离扫描：相对固定 init 基线胜出；current_best 不更新）")
        else:
            with open(os.path.join(HERE, CURRENT_BEST), "w", encoding="utf-8") as f:
                f.write(weights)
            print(f"[driver] KEEP → 已提交；current_best.txt 更新为 {name}")
    return verdict, summary, name


# ---------- baseline 与工作区 ----------
def git_ok():
    r1 = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"],
                        cwd=HERE, capture_output=True, text=True)
    r2 = subprocess.run(["git", "rev-parse", "--verify", "HEAD"],
                        cwd=HERE, capture_output=True, text=True)
    return r1.returncode == 0 and r1.stdout.strip() == "true" and r2.returncode == 0


def ensure_gitignore():
    p = os.path.join(HERE, ".gitignore")
    entries = ["runs/", "data/proxy/", "results.tsv", "state.json",
               "current_best.txt", "baseline_proxy.txt",
               "proposals/", "progress.md", "__pycache__/"]
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            existing = set(f.read().splitlines())
        new = [e for e in entries if e not in existing]
        if not new:
            return
        with open(p, "a", encoding="utf-8") as f:
            f.write("\n" + "\n".join(new) + "\n")
        print(f"[driver] .gitignore 追加: {', '.join(new)}"
              "（progress.md 不入库，REVERT 的 git reset 才不会抹掉实验记忆）")
    else:
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(entries) + "\n")
        print("[driver] 已生成 .gitignore（runs/ 等不入库，git reset 才不丢日志）")


def ensure_baseline(init_weights, force_rebuild=False):
    """首次跑：用默认参数 + 初始权重建立 baseline，供 gate 对比。

    首个实验调 gate 时【不能传 --baseline】（文件还不存在），gate 会据此记为 BASELINE
    并存档；传了反而 FileNotFoundError。若上次中断过，训练/评测产物已存在则直接复用，
    只补 gate 一步。

    force_rebuild（--sweep）：换了初始权重必须重建 baseline，否则 gate 拿"yolov8l.pt 起跑的
    实验"对比"FiveClassesV4 起跑的基线"，净增失真。复用路径只删 baseline 相关产物。
    """
    if force_rebuild:
        print("[driver] --sweep 隔离扫描：清掉旧 baseline 产物，重建（init 已固定为每轮起点）…")
        bp = os.path.join(HERE, BASELINE)
        if os.path.exists(bp):
            os.remove(bp)
        w = find_output("baseline_proxy", "weights/best.pt")
        if w:
            shutil.rmtree(os.path.dirname(os.path.dirname(os.path.join(HERE, w))),
                          ignore_errors=True)
        m = find_output("baseline_proxy_eval", "eval_metrics.txt")
        if m:
            shutil.rmtree(os.path.dirname(os.path.join(HERE, m)), ignore_errors=True)
    if os.path.exists(os.path.join(HERE, BASELINE)):
        if not os.path.exists(os.path.join(HERE, CURRENT_BEST)):
            with open(os.path.join(HERE, CURRENT_BEST), "w", encoding="utf-8") as f:
                f.write(init_weights)
        return

    weights = find_output("baseline_proxy", "weights/best.pt")
    metrics = find_output("baseline_proxy_eval", "eval_metrics.txt")
    if not (weights and metrics):
        print("[driver] 未发现 baseline 产物，先训练 baseline_proxy（~2-3.5 小时）…")
        # v7.5：baseline 显式 --epochs 250（与轮次同价；锚点既已是 250，显式传参防"默认又被外部改乱"）
        # ——热启动链的链头必须训到和轮次一样充分，否则"从 baseline 继续训"的白送增益混进配置效应（§4.4）。
        run_cmd([sys.executable, "train.py", "--proxy", "--weights", init_weights,
                 "--epochs", "250", "--name", "baseline_proxy"],
                timeout=28800, desc="baseline 训练")   # v7.5：1792/yolo26s/b8/250ep 约 2-4 小时，8 小时兜底
        weights = find_output("baseline_proxy", "weights/best.pt")
        if not weights:
            raise RuntimeError("找不到 baseline_proxy 的训练产物（runs_dir 布局？）")
        run_cmd([sys.executable, EVALUATE, "--data", PROXY_YAML,
                 "--weights", weights, "--split", "val", "--name", "baseline_proxy_eval",
                 "--imgsz", EVAL_IMGSZ],
                timeout=900, desc="baseline 评测")
        metrics = find_output("baseline_proxy_eval", "eval_metrics.txt")
        if not metrics:
            raise RuntimeError("找不到 baseline_proxy_eval 的评测产物（runs_dir 布局？）")
    else:
        print("[driver] 复用已存在的 baseline_proxy 产物，只补 gate 一步")

    p = subprocess.run([sys.executable, GATE,
                        "--metrics", metrics,
                        "--save-baseline", BASELINE,
                        "--tag", "baseline 代理数据（首次运行）"],
                       cwd=HERE, capture_output=True, text=True, timeout=60)
    print(p.stdout or p.stderr)
    if not os.path.exists(os.path.join(HERE, BASELINE)):
        raise RuntimeError("gate 未生成 baseline_proxy.txt，检查上面的输出")
    with open(os.path.join(HERE, CURRENT_BEST), "w", encoding="utf-8") as f:
        f.write(weights)
    print("[driver] baseline 建立完成")


# ---------- 状态（断点续跑） ----------
def load_state():
    p = os.path.join(HERE, "state.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {"round": 0, "last_summary": "（尚无上一轮）"}


def save_state(state):
    with open(os.path.join(HERE, "state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)


# ---------- 主循环 ----------
def main():
    ap = argparse.ArgumentParser(description="直调 DeepSeek API 的 YOLO 超参自治研究循环")
    ap.add_argument("--rounds", type=int, default=50, help="一晚最多跑多少轮")
    ap.add_argument("--baseline-only", action="store_true", help="只建 baseline 不循环")
    ap.add_argument("--init-weights", default=BEST_INIT,
                    help="初始权重（默认 yolov26s.pt 官方预训练权重；隔离扫描时传固定官方权重文件）")
    ap.add_argument("--sweep", action="store_true",
                    help="隔离扫描：每轮都用 --init-weights 做【固定】初始权重，不走 current_best 热启动链。"
                         "效应更干净（消除 warm-start 混淆），但每轮从冷起点训，指标偏低，gate 只比净增。"
                         "示例：python agent.py --rounds 50 --sweep --init-weights yolov8n.pt")
    ap.add_argument("--no-keep-limit", type=int, default=MAX_NO_KEEP,
                    help="连续多少轮无一 KEEP 即终止（默认 None=禁用早停；传数字可重新启用）")
    args = ap.parse_args()

    if not API_KEY:
        sys.exit("[driver] 缺少 DEEPSEEK_API_KEY 环境变量\n"
                 "  先执行: export DEEPSEEK_API_KEY=sk-xxxx")
    if not git_ok():
        sys.exit("[driver] 当前目录不是已提交的 git 仓库。\n"
                 "  先执行: git init && git add -A && git commit -m baseline")

    init_weights = args.init_weights
    ensure_gitignore()
    ensure_baseline(init_weights, force_rebuild=args.sweep)
    mode = "隔离扫描（每轮固定 init）" if args.sweep else "热启动链（每轮从 current_best 续跑）"
    print(f"[driver] 模型={MODEL}，rounds={args.rounds}，init={init_weights}，模式={mode}")
    if args.baseline_only:
        print("[driver] baseline 就绪，可以开跑了。")
        return

    agenda = read_text(AGENDA)
    system = SYSTEM_TPL.format(agenda=agenda)
    state = load_state()
    if state.get("terminated"):
        sys.exit("[driver] 上一轮已触发终止条件并生成 summary.md。\n"
                 "  想重新开跑：先按运维手册 §4.2 删掉 state.json（否则会一直提示已终止）。")
    start = state.get("round", 0) + 1
    if start == 1:
        archive_old_proposals()  # 全新 run：把上一轮的 proposals 归档，顶层只留本轮

    stop_reason = ""
    for round_no in range(start, args.rounds + 1):
        # 终止条件①：连续 N 轮无一 KEEP（REVERT/ERROR 都算）→ 停（默认 None 禁用，显式传数才启用）
        if args.no_keep_limit is not None:
            streak, nrev, nerr = no_keep_streak()
            if streak >= args.no_keep_limit:
                stop_reason = (f"连续 {streak} 轮无一 KEEP（REVERT×{nrev} / ERROR×{nerr}），"
                               f"已达上限 {args.no_keep_limit}（program.md §7：搜索已收敛）")
                break

        print(f"\n{'='*20} 第 {round_no} 轮 {'='*20}")
        hypothesis = ""
        note = ""
        try:
            user = build_user(state)
            text = call_deepseek(system, user)
            obj = parse_json(text)
            hypothesis = str(obj.get("hypothesis", "?")).strip()
            note = str(obj.get("note", "")).strip()
            if len(hypothesis) < 4:
                raise ValueError("hypothesis 缺失或过短")
            code = strip_fences(obj.get("train_py", ""))
            save_proposal(round_no, code)
            # no-op 预检 + 族级黑名单 + 硬去重（在 apply_edit 之前，先别碰 train.py）
            eff = effective_experiment(code)
            if not eff:
                diag = noop_diagnostic(code, hypothesis)
                raise ValueError(
                    "本轮没改到任何实际生效的训练参数（假设与代码脱节/no-op）："
                    + (f"{diag}。" if diag else " ")
                    + "已拦截，不烧 GPU")
            blocked_hit = [k for k, _ in eff if is_blocked(state, k)]
            if blocked_hit:
                bp = state.get("blocked_params", {})
                why = "、".join(f"{k}（已拦 {bp[k]['n']} 次：{bp[k].get('reason', '')}）"
                                for k in blocked_hit)
                raise ValueError(f"参数 {blocked_hit} 已入本 run 黑名单（{why}），拒绝再跑，不烧 GPU")
            dup = find_duplicate(round_no, dedup_key(code))
            if dup:
                raise ValueError(
                    f"实验参数 {sorted(dedup_key(code))} 与本轮已真跑过的 {dup} 相同（重复假设，"
                    f"如 warmup_bias_lr=0.05×3 / lr0=0.012×2 / scale=0.9×2），拒绝再跑")
            # ⚠️ 一次一变量硬拦截（v8/v7.1 新增，2026-08-25）：实际生效改动必须正好 1 个参数。
            # v7 教训：模型重写 train.py 时把 warmup_epochs 默认值"补全"成 6.0（ultralytics 默认 3.0），
            # 该无声明改动混进每一轮 → 整晚 50 轮全部被 warmup=6.0 污染（proposals 逐字节可查）。
            # 多参数 = 违协议，直接作废并点名，逼模型只改声称的那一个。
            if len(eff) > 1:
                raise ValueError(
                    f"一次一变量违规：本轮实际生效改动 {len(eff)} 个参数 {sorted(eff)}"
                    "（只能改 1 个——重写 train.py 时严禁『补全/臆造』默认值，"
                    "如 v7 的 warmup_epochs=6.0 污染整轮；已拦截，不烧 GPU）")
            # 声称-实际交叉核对：声称参数与实际生效集合【零交集】→ 硬 ERROR（逼重写假设）；
            # 同名但值不同 → 仅 log 警告
            claimed = extract_params(hypothesis)
            actual = sorted({k for k, _ in eff})
            if claimed and not (set(claimed) & set(actual)):
                raise ValueError(
                    f"假设与代码脱节：假设声称改 {claimed}，实际生效改动是 {actual}"
                    "（改了但不是声称的参数，要求重写假设再交），已拦截，不烧 GPU")
            for k in (set(claimed) & set(actual)):
                m = re.search(rf"{k}\s*=\s*([0-9.]+)", hypothesis)
                if m:
                    eff_val = dict(eff).get(k)
                    if eff_val is not None and str(eff_val) != m.group(1):
                        print(f"[driver] ⚠️ 声称 {k}={m.group(1)}，实际生效 {k}={eff_val}"
                              "（同参不同值，tag 会误导复盘，请人工留意）")
            diff_lines = apply_edit(obj.get("train_py"))
            verdict, summary, _ = run_experiment(
                round_no, hypothesis, diff_lines,
                init_weights if args.sweep else None)
        except Exception as e:
            print(f"[driver] 本轮作废: {e}")
            try:
                sh(["git", "reset", "--hard"])  # 保证 train.py 回到干净状态
            except Exception:
                pass
            err_text = f"{hypothesis}: {e}" if hypothesis else str(e)
            log_error(f"exp{round_no:02d}", err_text)
            # 参数族防呆：预检拦截（no-op/去重/黑名单）累计 ≥3 次 → 整族拉黑
            if any(k in str(e) for k in ("no-op", "重复假设", "黑名单")):
                bump_blocked(state,
                             extract_params(hypothesis) or extract_params(str(e)),
                             str(e))
            append_progress(round_no, note or hypothesis or str(e))
            state["last_summary"] = f"[上轮作废] {e}"
        else:
            append_progress(round_no, note or hypothesis)
            state["last_summary"] = f"[上轮裁决 {verdict}] {summary}"
        state["round"] = round_no
        save_state(state)

    if not stop_reason:
        # 终止条件②（program.md §7）：一轮预算耗尽
        stop_reason = f"预算耗尽（--rounds {args.rounds} 轮已跑完）"
    print(f"\n[driver] 触发终止条件: {stop_reason}")
    state["terminated"] = True
    state["last_summary"] = f"[终止] {stop_reason}"
    save_state(state)
    write_summary(stop_reason)


if __name__ == "__main__":
    main()
