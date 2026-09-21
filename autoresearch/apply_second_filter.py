# -*- coding: utf-8 -*-
"""对伪标注集做二次处理：按名单删除 或 把图转成背景(负样本)。
用法：
  python apply_second_filter.py --folder D:/Dataset/AllOriginal0.3_kept \
      --list D:/Dataset/AllOriginal0.3_kept/要删除的图片名.txt --mode delete
  python apply_second_filter.py --folder D:/Dataset/AllOriginal0.3_kept \
      --list D:/Dataset/AllOriginal0.3_kept/要删除的图片名.txt --mode background
名单 txt：每行一个 图片名(如 074_frame_000...jpg) 或 stem(不带扩展名)。
delete：删除 image+label；background：把 label 清空(0框)、保留干净图当负样本。
"""
import os, argparse

def load_list(path):
    names = []
    for ln in open(path, encoding="utf-8"):
        ln = ln.strip()
        if not ln:
            continue
        base = os.path.basename(ln)
        names.append(os.path.splitext(base)[0] if base.endswith((".jpg", ".jpeg", ".png")) else base)
    return names

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True, help="含 images/ labels/ 的目录")
    ap.add_argument("--list", required=True, help="名单 txt")
    ap.add_argument("--mode", choices=["delete", "background"], required=True)
    args = ap.parse_args()

    img_dir = os.path.join(args.folder, "images")
    lbl_dir = os.path.join(args.folder, "labels")
    names = load_list(args.list)
    print("名单条目:", len(names))

    done = miss = 0
    for stem in names:
        ip = os.path.join(img_dir, stem + ".jpg")
        if not os.path.exists(ip):
            ip = os.path.join(img_dir, stem + ".png")
        lp = os.path.join(lbl_dir, stem + ".txt")
        if not (os.path.exists(ip) or os.path.exists(lp)):
            miss += 1; print("跳过(不存在):", stem); continue
        if args.mode == "delete":
            for p in (ip, lp):
                if os.path.exists(p): os.remove(p)
        else:  # background：清空标签为 0 框，图保留
            open(lp, "w", encoding="utf-8").close()
        done += 1
    print("处理完成: %d | 未命中: %d | 模式=%s" % (done, miss, args.mode))

if __name__ == "__main__":
    main()
