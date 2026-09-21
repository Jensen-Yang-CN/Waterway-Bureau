import os, argparse, csv, shutil

def parse_label(p):
    boxes = []
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return boxes
    for ln in open(p, encoding="utf-8"):
        t = ln.split()
        if len(t) >= 5:
            try:
                boxes.append({"cls": int(float(t[0])), "x": float(t[1]), "y": float(t[2]),
                              "w": float(t[3]), "h": float(t[4]),
                              "conf": float(t[5]) if len(t) >= 6 else 1.0})
            except ValueError:
                continue
    return boxes

def main():
    ap = argparse.ArgumentParser(description="筛选带框伪标注图：输出合理的图+标签")
    ap.add_argument("--data", required=True, help="含 images/ labels/ 的目录")
    ap.add_argument("--out", required=True, help="筛选结果输出目录")
    ap.add_argument("--max-boxes", type=int, default=4, help="丢弃框数>该值的图(喷框)")
    ap.add_argument("--min-boxes", type=int, default=1, help="丢弃框数<该值的图(0框)")
    ap.add_argument("--drop-tall-h", type=float, default=0.6, help="删除高度比例>该值的框(巨型竖框)")
    ap.add_argument("--conf-class", default="0:0.6", help="按类最低置信,如 0:0.6(逗号分隔)")
    args = ap.parse_args()

    conf_c = {}
    if args.conf_class:
        for kv in args.conf_class.split(","):
            k, v = kv.split(":"); conf_c[int(k)] = float(v)

    img_dir = os.path.join(args.data, "images")
    lbl_dir = os.path.join(args.data, "labels")
    os.makedirs(args.out + "/images", exist_ok=True)
    os.makedirs(args.out + "/labels", exist_ok=True)

    kept = 0; dropped_img = 0; drop_boxes = {"tall": 0, "conf": 0}
    classes_kept = {}
    rows = []
    for fn in sorted(os.listdir(lbl_dir)):
        stem = os.path.splitext(fn)[0]
        img = os.path.join(img_dir, stem + ".jpg")
        if not os.path.exists(img):
            img = os.path.join(img_dir, stem + ".png")
        boxes = parse_label(os.path.join(lbl_dir, fn))
        keep = []
        for b in boxes:
            if b["h"] > args.drop_tall_h:
                drop_boxes["tall"] += 1; continue
            thr = conf_c.get(b["cls"])
            if thr is not None and b["conf"] < thr:
                drop_boxes["conf"] += 1; continue
            keep.append(b)
        if not (args.min_boxes <= len(keep) <= args.max_boxes):
            dropped_img += 1; continue
        shutil.copy2(img, os.path.join(args.out, "images", stem + ".jpg"))
        with open(os.path.join(args.out, "labels", stem + ".txt"), "w", encoding="utf-8") as out:
            for b in keep:
                out.write("%d %.6f %.6f %.6f %.6f %.3f\n" % (b["cls"], b["x"], b["y"], b["w"], b["h"], b["conf"]))
                classes_kept[b["cls"]] = classes_kept.get(b["cls"], 0) + 1
        kept += 1
        rows.append({"frame": stem, "kept_boxes": len(keep)})

    with open(os.path.join(args.out, "filtered_summary.csv"), "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=["frame", "kept_boxes"]); w.writeheader(); w.writerows(rows)
    print("保留图: %d 张 | 丢弃图: %d 张 | 删除框(巨型=%d, 低置信=%d)" % (kept, dropped_img, drop_boxes["tall"], drop_boxes["conf"]))
    print("保留框/类:", classes_kept)
    print("输出:", args.out)

if __name__ == "__main__":
    main()
