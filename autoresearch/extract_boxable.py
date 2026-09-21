import os, shutil, argparse
# 在服务器上（对刚生成的 pseudo_clean_retrain_proven0831 抽正样本）
# python extract_boxable.py --data runs/pseudo_clean_retrain_proven0831 --out runs/pseudo_clean_retrain_proven0831_boxed
def main():
    ap = argparse.ArgumentParser(description="抽取能标出框（≥1 框）的图和标签到一个新目录")
    ap.add_argument("--data", required=True, help="含 images/ labels/ 的目录")
    ap.add_argument("--out", required=True, help="输出目录")
    args = ap.parse_args()
    os.makedirs(args.out + "/images", exist_ok=True)
    os.makedirs(args.out + "/labels", exist_ok=True)

    pos = bg = miss = 0
    for fn in sorted(os.listdir(os.path.join(args.data, "labels"))):
        p = os.path.join(args.data, "labels", fn)
        boxes = [l for l in open(p, encoding="utf-8") if l.strip()]
        stem = os.path.splitext(fn)[0]
        if not boxes:
            bg += 1; continue
        ip = os.path.join(args.data, "images", stem + ".jpg")
        if not os.path.exists(ip):
            ip = os.path.join(args.data, "images", stem + ".png")
        if not os.path.exists(ip):
            miss += 1; continue
        shutil.copy2(ip, os.path.join(args.out, "images", stem + ".jpg"))
        shutil.copy2(p, os.path.join(args.out, "labels", stem + ".txt"))
        pos += 1
    print("能标出框(正)图: %d | 背景(0框)图: %d | 缺图: %d | 输出: %s" % (pos, bg, miss, args.out))

if __name__ == "__main__":
    main()
