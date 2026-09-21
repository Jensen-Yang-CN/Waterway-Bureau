import os, argparse, csv
import cv2
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser(description="对证据帧重新检测，输出带框可视化图 + 干净 YOLO 标签")
    ap.add_argument("--data", required=True, help="raw_evidence_frames 目录")
    ap.add_argument("--model", required=True, help="best.pt")
    ap.add_argument("--conf", type=float, default=0.3, help="基础置信度阈值（各类的下限）")
    ap.add_argument("--conf-class", default="", help="逐类阈值，如 0:0.6,1:0.5,2:0.55,3:0.5（仅对列出的类生效）")
    ap.add_argument("--imgsz", type=int, default=1792)
    ap.add_argument("--out", default="runs/pseudo_clean")
    args = ap.parse_args()

    conf_c = {}
    if args.conf_class:
        for kv in args.conf_class.split(","):
            k, v = kv.split(":"); conf_c[int(k)] = float(v)

    model = YOLO(args.model)
    os.makedirs(args.out + "/images", exist_ok=True)
    os.makedirs(args.out + "/labels", exist_ok=True)

    frames = []
    for v in sorted(os.listdir(args.data)):
        vp = os.path.join(args.data, v)
        if os.path.isdir(vp):
            for f in sorted(os.listdir(vp)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    frames.append((v, f, os.path.join(vp, f)))

    total = 0
    rows = []
    for i, (v, f, fp) in enumerate(frames):
        res = model.predict(fp, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        W, H = res.orig_shape[1], res.orig_shape[0]
        stem = "%s_%s" % (v, os.path.splitext(f)[0])
        # 只用"通过 conf-class 门槛"的框（图和标签保持一致）
        kept_boxes = []
        for b in res.boxes:
            cls = int(b.cls[0]); conf = float(b.conf[0])
            thr = conf_c.get(cls, args.conf)
            if conf >= thr:
                kept_boxes.append((cls, conf, [float(t) for t in b.xyxy[0]]))
        img = cv2.imread(fp)
        for (cls, conf, (x1, y1, x2, y2)) in kept_boxes:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(img, "%s %.2f" % (model.names[cls], conf),
                        (int(x1), max(int(y1) - 8, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(os.path.join(args.out, "images", stem + ".jpg"), img)
        with open(os.path.join(args.out, "labels", stem + ".txt"), "w", encoding="utf-8") as out:
            for (cls, conf, (x1, y1, x2, y2)) in kept_boxes:
                x = (x1 + x2) / 2 / W; y = (y1 + y2) / 2 / H
                w = (x2 - x1) / W; h = (y2 - y1) / H
                out.write("%d %.6f %.6f %.6f %.6f %.3f\n" % (cls, x, y, w, h, conf))
                total += 1
        rows.append({"video": v, "frame": f, "kept": len(kept_boxes)})
        if (i + 1) % 200 == 0:
            print("已处理 %d/%d" % (i + 1, len(frames)))

    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=["video", "frame", "kept"])
        w.writeheader(); w.writerows(rows)
    print("完成，共保留 %d 框，输出 %s" % (total, args.out))

if __name__ == "__main__":
    main()
