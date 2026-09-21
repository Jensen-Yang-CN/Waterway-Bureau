# -*- coding: utf-8 -*-
"""split_data.py —— merged_yolo_zh 分组分层切分（train/val/test，2026-08-24，一次性）

背景：merged_yolo_zh 是 4 类结构损伤检测数据集（构件错位/可见冲刷裂口/水下冲刷破损/可见结构破损），
图片来自多个视频（vid_NNNN__frame_MMMM.jpg）与独立照片（sample_*/DJI_*/DSC*/丁坝）。
README 明确要求：**按原始视频/坝体/破损事件分组切分，不能随机拆相邻视频帧**。

本脚本：
  1. 以磁盘实有文件为准（当前 301 张：201 正 + 100 负，277 框；manifest 记录中的
     6 张丁坝图磁盘缺失，按 301 张处理——2026.8.24 人类决定）；
  2. 组（group）定义：vid_* 按视频 id 为一组；其余每个文件自成一组（独立照片，无帧间泄漏）；
  3. 分组+按类分层：val/test 各目标 ~15%（45 张），背景图 ~33% 配比（与全局一致），
     每个类别在 val/test 都必须有代表性框（cls3 只有 43 框、集中在旧 sample_* 数据，最稀缺）；
  4. 输出：images/{train,val,test}/ + labels/...（复制，保留 images/all 母本）
           data.yaml（path/train/val/test/names 0-3）
           reports/split_report.json、reports/split_manifest.csv
  5. 全程确定性（不做随机抽样），可重复；任何分配问题会在报告中显式标出。

用法：python split_data.py            # 默认 70/15/15
      python split_data.py --val 0.2 --test 0.1
"""
import argparse
import collections
import csv
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "data", "merged_yolo_zh")
IMG_ALL = os.path.join(ROOT, "images", "all")
LBL_ALL = os.path.join(ROOT, "labels", "all")
NAMES = {0: "构件错位", 1: "可见冲刷裂口", 2: "水下冲刷破损", 3: "可见结构破损"}


def group_key(file_name):
    """组：vid_* 按视频 id；其余每个文件自成一组。"""
    m = re.match(r"^vid_(\d+)__frame_", file_name)
    if m:
        return "vid_%s" % m.group(1)
    return "single:" + file_name


def read_label(label_path):
    """读 label：返回 Counter(class_id -> box 数)；空文件 = 背景图。"""
    c = collections.Counter()
    if os.path.exists(label_path):
        with open(label_path, encoding="utf-8") as f:
            for ln in f:
                t = ln.split()
                if not t:
                    continue
                try:
                    cid = int(t[0])
                except ValueError:
                    continue
                if cid not in NAMES:
                    continue
                c[cid] += 1
    return c


def build_groups():
    """返回 {group_key: [ {file, classes(Counter), is_bg} ... ]}"""
    groups = collections.defaultdict(list)
    for fn in sorted(os.listdir(IMG_ALL)):
        stem = os.path.splitext(fn)[0]
        lbl = os.path.join(LBL_ALL, stem + ".txt")
        c = read_label(lbl)
        groups[group_key(fn)].append({
            "file": fn,
            "classes": c,
            "is_bg": not bool(c),
        })
    return groups


def group_profile(items):
    """一组的总量画像：imgs / bg / per-class boxes。"""
    imgs = len(items)
    bg = sum(1 for it in items if it["is_bg"])
    boxes = collections.Counter()
    for it in items:
        boxes.update(it["classes"])
    return {"imgs": imgs, "bg": bg, "boxes": boxes}


def main():
    p = argparse.ArgumentParser(description="merged_yolo_zh 分组分层切分")
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--min-class-val", type=int, default=3,
                   help="violate 才警：val/test 里每个类别最少框数（尽量满足）")
    args = p.parse_args()

    if os.path.isdir(os.path.join(ROOT, "images", "train")):
        sys.exit("[split] 检测到已存在的 images/train —— 请先删除该目录再重跑（保护母本）")

    groups = build_groups()
    n_imgs = sum(len(v) for v in groups.values())
    n_bg = sum(1 for v in groups.values() for it in v if it["is_bg"])
    tot_boxes = collections.Counter()
    for v in groups.values():
        for it in v:
            tot_boxes.update(it["classes"])
    print("[split] 文件总数 %d（背景 %d，正 %d）；框 %s" % (
        n_imgs, n_bg, n_imgs - n_bg, dict(sorted(tot_boxes.items()))))

    # ---- 目标配额（按图数与类别框数两个维度） ----
    def round_n(x):
        return int(round(x))
    val_img_t = round_n(n_imgs * args.val)
    test_img_t = round_n(n_imgs * args.test)
    bg_t = lambda t: round_n(n_bg * t)
    val_box_t = {c: round_n(tot_boxes[c] * args.val) for c in NAMES}
    test_box_t = {c: round_n(tot_boxes[c] * args.test) for c in NAMES}
    print("[split] 目标：val=%d 张/%d 背景 %s；test=%d 张/%d 背景 %s" % (
        val_img_t, bg_t(args.val), dict(sorted(val_box_t.items())),
        test_img_t, bg_t(args.test), dict(sorted(test_box_t.items()))))

    # ---- 确定性排序：大组优先安置（先占坑，避免后面放不下） ----
    order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    assigned = {}          # group -> split
    used_groups = set()
    counts = {
        "train": {"imgs": 0, "bg": 0, "boxes": collections.Counter()},
        "val": {"imgs": 0, "bg": 0, "boxes": collections.Counter()},
        "test": {"imgs": 0, "bg": 0, "boxes": collections.Counter()},
    }

    def need(c):
        return {s: max(0, t - counts[s]["imgs"]) for s, t in
                (("val", val_img_t), ("test", test_img_t))}

    def deficit_classes(s, box_t):
        return [c for c in NAMES if counts[s]["boxes"][c] < box_t[c]]

    def assign(grp_key, split):
        prof = group_profile(groups[grp_key])
        assigned[grp_key] = split
        used_groups.add(grp_key)
        counts[split]["imgs"] += prof["imgs"]
        counts[split]["bg"] += prof["bg"]
        counts[split]["boxes"].update(prof["boxes"])

    # ---- 阶段 1：类别覆盖保证（val/test 的每个类别至少有配额框） ----
    # 按"稀缺类别"优先：从最小可用组中选含该类别的组（宁可拆 singleton，不先动大视频组）
    for split, box_t in (("val", val_box_t), ("test", test_box_t)):
        for c in sorted(NAMES, key=lambda k: box_t[k]):   # 框少的类别先保（cls3 最危险）
            guard = 0
            while counts[split]["boxes"][c] < min(box_t[c], args.min_class_val) and guard < 500:
                guard += 1
                best = None
                for gk, items in order:
                    if gk in used_groups:
                        continue
                    prof = group_profile(items)
                    if prof["boxes"][c] <= 0:
                        continue
                    # 优先：大小最小；其次：这个组能同时补其他稀缺类；再次：背景占比小
                    extra = sum(1 for cc in deficit_classes(split, box_t) if prof["boxes"][cc] > 0)
                    score = (prof["imgs"], -extra, prof["bg"] / max(1, prof["imgs"]))
                    if best is None or score < best[0]:
                        best = (score, gk)
                if best is None:
                    break
                assign(best[1], split)

    # ---- 阶段 2：余量填充（大组优先，取"填得最准"的分配） ----
    def fill(split, img_t, box_t, bg_target):
        guard = 0
        while counts[split]["imgs"] < img_t and guard < 2000:
            guard += 1
            best = None
            for gk, items in order:
                if gk in used_groups:
                    continue
                prof = group_profile(items)
                remain = img_t - counts[split]["imgs"]
                if prof["imgs"] > remain and remain < 15:
                    # 大组会严重超量：只有在没有更小候选时才考虑
                    pass
                # 评分：优先低超量；同等看背景接近、类别缺口
                over = max(0, counts[split]["imgs"] + prof["imgs"] - img_t)
                bg_gain = min(max(0, bg_target - counts[split]["bg"]), prof["bg"])
                cls_gain = sum(min(max(0, box_t[c] - counts[split]["boxes"][c]), prof["boxes"][c])
                               for c in NAMES)
                score = (over * 1000 - cls_gain * 10 - bg_gain * 2, prof["imgs"])
                if best is None or score < best[0]:
                    best = (score, gk)
            if best is None:
                break
            assign(best[1], split)

    fill("val", val_img_t, val_box_t, bg_t(args.val))
    fill("test", test_img_t, test_box_t, bg_t(args.test))

    # ---- 阶段 3：其余全部进训练集 ----
    for gk, _ in order:
        if gk not in used_groups:
            assign(gk, "train")

    # ---- 校验 ----
    ok = True
    for split, t in (("val", val_img_t), ("test", test_img_t)):
        c = counts[split]
        if c["imgs"] < t - 2:
            ok = False
            print("[split][!] %s 只有 %d 张（目标 %d）" % (split, c["imgs"], t))
        for cls in NAMES:
            if c["boxes"][cls] < args.min_class_val:
                ok = False
                print("[split][!] %s 的类别 %s 只有 %d 框（要求 ≥%d）" % (
                    split, NAMES[cls], c["boxes"][cls], args.min_class_val))
    # 组完整性检查：一个组必须整体在同一个 split
    for gk in assigned:
        assert assigned[gk] in ("train", "val", "test")
    if len(assigned) != len(groups):
        ok = False
        print("[split][!] 有组未分配")
    # 无重复：全文件恰好一次
    all_files = [it["file"] for v in groups.values() for it in v]
    assert len(all_files) == len(set(all_files))
    print("[split] 分配完成：train=%d val=%d test=%d" % (
        counts["train"]["imgs"], counts["val"]["imgs"], counts["test"]["imgs"]))

    # ---- 落盘 ----
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(ROOT, "images", split), exist_ok=True)
        os.makedirs(os.path.join(ROOT, "labels", split), exist_ok=True)
    rows = []
    for gk, items in groups.items():
        sp = assigned[gk]
        for it in items:
            fn = it["file"]
            stem = os.path.splitext(fn)[0]
            shutil.copy2(os.path.join(IMG_ALL, fn), os.path.join(ROOT, "images", sp, fn))
            src_lbl = os.path.join(LBL_ALL, stem + ".txt")
            if os.path.exists(src_lbl):
                shutil.copy2(src_lbl, os.path.join(ROOT, "labels", sp, stem + ".txt"))
            rows.append({"file": fn, "split": sp, "group": gk, "is_bg": it["is_bg"],
                         "class_ids": ",".join(str(k) for k in sorted(it["classes"]))})

    # data.yaml
    # ⚠️ path 必须写【绝对路径】：ultralytics 把 data.yaml 的 path 按"当前工作目录"解析，
    #    写相对路径（如 path: .）会指向启动命令的 CWD 而非 yaml 所在目录
    #    （server 实测 2026-08-24：path: . → 找 <CWD>/images/val → FileNotFound）。
    #    旧 proxy.py 一直写 abs_out 就是这个原因。换机/换路径后需改这一行。
    with open(os.path.join(ROOT, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("# merged_yolo_zh：4 类结构损伤检测（2026-08-24 分组分层切分，70/15/15）\n")
        f.write("# 分组依据：vid_* 同视频整组切分，其余独立照片各自成组；类别编号 0-3 冻结。\n")
        f.write("# ⚠️ path 必须是绝对路径（ultralytics 按 CWD 解析），迁移服务器后改这一行。\n")
        f.write("path: %s\n" % os.path.abspath(ROOT).replace("\\", "/"))
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n")
        f.write("names:\n")
        for i in range(len(NAMES)):
            f.write("  %d: %s\n" % (i, NAMES[i]))

    # reports
    report = {
        "generated": "2026-08-24", "split_ratio": {"train": 1 - args.val - args.test,
                                                   "val": args.val, "test": args.test},
        "total_imgs": n_imgs, "total_bg": n_bg, "total_boxes": dict(sorted(tot_boxes.items())),
        "group_count": len(groups), "multi_image_groups": sum(1 for v in groups.values() if len(v) > 1),
        "per_split": {s: {"imgs": counts[s]["imgs"], "bg": counts[s]["bg"],
                          "boxes": dict(sorted(counts[s]["boxes"].items()))} for s in ("train", "val", "test")},
        "checks_ok": ok,
    }
    with open(os.path.join(ROOT, "reports", "split_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(os.path.join(ROOT, "reports", "split_manifest.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "split", "group", "is_bg", "class_ids"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # 摘要
    print("\n[split] ============ 切分报告 ============")
    for s in ("train", "val", "test"):
        c = counts[s]
        print("%-6s 图 %3d（背景 %3d / 正 %3d） 框 %s" % (
            s, c["imgs"], c["bg"], c["imgs"] - c["bg"],
            ", ".join("%s=%d" % (NAMES[k], c["boxes"][k]) for k in sorted(NAMES))))
    print("[split] 数据写入 %s（images+labels 的 train/val/test），母本 images/all 保留" % ROOT)
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
