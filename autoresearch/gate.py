"""gate.py：autoresearch 循环的裁判。

输入一次代理实验的评测留档（evaluate.py 生成的 eval_metrics.txt），
与 baseline 对比裁决 keep/revert，并把结果追加进 results.tsv。

门控规则（与 program.md 保持一致）：
  ① 主指标 mAP50-95 净增 >= --min-gain（默认 0.005；v7 为 301 张小数据集重定标——
     val 仅 ~45 张/~40 框，单框误检即可让 mAP 抖 ±0.02，旧 0.001 会把噪声判成 KEEP）
  ② 任一类的 AP50 不得比 baseline 跌超过 --ap50-floor（默认 0.05；v7 同理放宽，
     否则 val 里少数类只有 6 框、一框波动即误杀）
  ③ 简单性：--diff-lines 超过 --max-diff-lines（默认 20）直接否决

用法：
  # 首个实验（无 baseline，记为基线）
  python gate.py --metrics runs/detect/baseline_proxy_eval/eval_metrics.txt \
      --save-baseline baseline_proxy.txt

  # 之后每个实验对比当前基线
  python gate.py --metrics runs/detect/exp01_xxx_proxy_eval/eval_metrics.txt \
      --baseline baseline_proxy.txt --diff-lines 6

退出码：0 = KEEP / BASELINE，1 = REVERT。agent 据此 git commit 或 reset。
"""
import argparse
import os
import re
import shutil
import sys


def parse_eval_metrics(path):
    """解析 evaluate.py 留档的 eval_metrics.txt，返回 {map50_95, map50, per_class:{name:{ap50,ap50_95}}}。"""
    m = {"map50_95": None, "map50": None, "per_class": {}}
    map50_95_re = re.compile(r"^\s*mAP50-95\s+([\d.]+)\s*$")
    map50_re = re.compile(r"^\s*mAP50\s+([\d.]+)\s*$")
    # 例：  No Helmet (n=12): P=0.900 R=0.928 AP50=0.978 AP50-95=0.786
    cls_re = re.compile(
        r"^\s*(.+?) \(n=\d+\): P=[\d.]+ R=[\d.]+ AP50=([\d.]+) AP50-95=([\d.]+)$"
    )
    with open(path, encoding="utf-8") as f:
        for line in f:
            if (mt := map50_95_re.match(line)):
                m["map50_95"] = float(mt.group(1))
            elif (mt := map50_re.match(line)):
                m["map50"] = float(mt.group(1))
            elif (mt := cls_re.match(line)):
                name, ap50, ap50_95 = mt.groups()
                m["per_class"][name.strip()] = {"ap50": float(ap50), "ap50_95": float(ap50_95)}
    if m["map50_95"] is None:
        sys.exit(f"[gate] 无法从 {path} 解析出 mAP50-95，确认这是 evaluate.py 生成的留档")
    return m


def main():
    p = argparse.ArgumentParser(description="代理实验结果裁决")
    p.add_argument("--metrics", required=True, help="本次实验的 eval_metrics.txt 路径")
    p.add_argument("--baseline", help="基线 eval_metrics.txt 路径（首个实验可省略）")
    p.add_argument("--min-gain", type=float, default=0.005, help="mAP50-95 净增阈值（v7 小数据集重定标：0.002→0.001→0.005）")
    p.add_argument("--ap50-floor", type=float, default=0.05, help="每类 AP50 允许回撤上限（v7 重定标：0.02→0.03→0.05）")
    p.add_argument("--diff-lines", type=int, default=None, help="本次 diff 行数（不传则不启用简单性裁决）")
    p.add_argument("--max-diff-lines", type=int, default=20, help="允许的最大 diff 行数")
    p.add_argument("--tsv", default="results.tsv", help="结果日志")
    p.add_argument("--save-baseline", help="KEEP 时把本次指标存为新的基线（拷贝 eval_metrics.txt）")
    p.add_argument("--tag", default="", help="实验假设一句话，追加进 results.tsv（agent 传）")
    args = p.parse_args()

    cur = parse_eval_metrics(args.metrics)
    run_name = os.path.basename(os.path.dirname(os.path.abspath(args.metrics)))

    # ---- 有 baseline 才比，没有就当基线录入 ----
    if args.baseline is None:
        verdict, reasons = "BASELINE", ["首个实验，记为基线"]
    else:
        base = parse_eval_metrics(args.baseline)
        ok, reasons = True, []
        gain = cur["map50_95"] - base["map50_95"]
        if gain >= args.min_gain:
            reasons.append(f"mAP50-95 {base['map50_95']:.4f} -> {cur['map50_95']:.4f} (净增 {gain:+.4f} ≥ {args.min_gain})")
        else:
            ok = False
            reasons.append(f"mAP50-95 {base['map50_95']:.4f} -> {cur['map50_95']:.4f} (净增 {gain:+.4f} < {args.min_gain})")

        # 每类 AP50 下限（并集，防新增/丢失类）
        all_cls = sorted(set(base["per_class"]) | set(cur["per_class"]))
        for c in all_cls:
            b = base["per_class"].get(c, {}).get("ap50", 0.0)
            n = cur["per_class"].get(c, {}).get("ap50", 0.0)
            drop = b - n
            if drop > args.ap50_floor:
                ok = False
                reasons.append(f"[否决] 类 '{c}' AP50 回撤 {drop:.3f} > {args.ap50_floor}")
            else:
                reasons.append(f"类 '{c}' AP50 {b:.4f} -> {n:.4f} (回撤 {drop:.3f} ≤ {args.ap50_floor})")

        # 简单性裁决
        if args.diff_lines is not None and args.diff_lines > args.max_diff_lines:
            ok = False
            reasons.append(f"[否决] diff 过大：{args.diff_lines} 行 > {args.max_diff_lines}")

        verdict = "KEEP" if ok else "REVERT"

    # ---- 追加 results.tsv（每轮一行：run / mAP50-95 / verdict / tag=假设 / reason）----
    header = "run\tmAP50-95\tverdict\ttag\treason"
    row = "\t".join([run_name, f"{cur['map50_95']:.4f}", verdict,
                     re.sub(r"[\t\n\r]+", " ", args.tag)[:80], " | ".join(reasons)])
    if not os.path.exists(args.tsv):
        with open(args.tsv, "w", encoding="utf-8") as f:
            f.write(header + "\n")
    with open(args.tsv, "a", encoding="utf-8") as f:
        f.write(row + "\n")

    # ---- KEEP / BASELINE 时更新基线 ----
    if verdict in ("KEEP", "BASELINE") and args.save_baseline:
        shutil.copyfile(args.metrics, args.save_baseline)

    print(f"VERDICT: {verdict}")
    for r in reasons:
        print(f"  {r}")
    print(f"[gate] 已追加 {args.tsv}")
    sys.exit(0 if verdict in ("KEEP", "BASELINE") else 1)


if __name__ == "__main__":
    main()
