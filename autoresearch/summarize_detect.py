# -*- coding: utf-8 -*-
"""summarize_detect.py —— 汇总不同模型对视频的检测结果，按(模型, 视频)统计，帮助判断效果/选视频。

用法（服务器，runs/infer 下有 A_2set_KEEP/ 和 B_3set_neg/ 两个模型的 labels/）：
  python summarize_detect.py --dir runs/infer
  python summarize_detect.py --dir runs/infer --out runs/infer_summary.csv
"""
import os, re, argparse, csv, collections, glob, statistics

def group_video(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"_frame\d+$", "", stem)

def read_boxes(path):
    boxes = []
    for l in open(path, encoding="utf-8"):
        t = l.split()
        if len(t) >= 5:
            try:
                boxes.append((int(float(t[0])), float(t[3]), float(t[4])))
            except ValueError:
                continue
    return boxes

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="labels 根目录（会递归扫描 *.txt）")
    ap.add_argument("--out", default=None, help="可选：CSV 输出")
    ap.add_argument("--tiny-w", type=float, default=0.05, help="判定小框的宽度阈值")
    args = ap.parse_args()

    txts = glob.glob(os.path.join(args.dir, "**", "*.txt"), recursive=True)
    if not txts:
        print("未找到任何 *.txt（确认 --dir 下有无 ultralytics 的 labels/ 输出）"); return

    # 数据： (model, video) -> 统计
    d = {}
    def get(model, vid):
        k = (model, vid)
        if k not in d:
            d[k] = {"frame": 0, "fbox": 0, "boxes": 0, "cls": collections.Counter(), "wn": [], "hn": [], "tiny": 0}
        return d[k]

    for p in txts:
        rel = os.path.relpath(p, args.dir)
        parts = rel.split(os.sep)
        model = parts[0] if len(parts) > 1 else "root"
        vid = group_video(p)
        boxes = read_boxes(p)
        s = get(model, vid)
        s["frame"] += 1
        if boxes:
            s["fbox"] += 1; s["boxes"] += len(boxes)
            for (c, w, h) in boxes:
                s["cls"][c] += 1
                s["wn"].append(abs(w)); s["hn"].append(abs(h))
                if abs(w) < args.tiny_w:
                    s["tiny"] += 1

    # 打印表
    print("%-26s %-20s %6s %7s %7s %7s  %s" % ("model", "video", "帧", "有框帧", "框", "小框", "逐类(错位/裂口/水下/结构)"))
    for (model, vid), s in sorted(d.items()):
        clsstr = "/".join(str(s["cls"][i]) for i in range(4))
        print("%-26s %-20s %6d %7d %7d %7d  %s" % (model, vid, s["frame"], s["fbox"], s["boxes"], s["tiny"], clsstr))

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["model", "video", "frames", "frames_with_box", "boxes", "tiny_boxes",
                        "cls0", "cls1", "cls2", "cls3", "mean_w", "mean_h"])
            for (model, vid), s in sorted(d.items()):
                mw = statistics.mean(s["wn"]) if s["wn"] else 0
                mh = statistics.mean(s["hn"]) if s["hn"] else 0
                w.writerow([model, vid, s["frame"], s["fbox"], s["boxes"], s["tiny"],
                            s["cls"][0], s["cls"][1], s["cls"][2], s["cls"][3],
                            "%.4f" % mw, "%.4f" % mh])
        print("\nCSV:", args.out)

if __name__ == "__main__":
    main()
