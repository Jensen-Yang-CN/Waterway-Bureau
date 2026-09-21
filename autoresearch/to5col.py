# -*- coding: utf-8 -*-
"""把 AllOriginal0.3_kept 里为正样本的 label 从 6 列转成 5 列（去掉 conf）；背景空文件不动。"""
import os
L = r"D:\Dataset\AllOriginal0.3_kept\labels"
converted = 0
for fn in os.listdir(L):
    p = os.path.join(L, fn)
    lines = [l for l in open(p, encoding="utf-8") if l.strip()]
    if not lines:
        continue
    out = []
    for l in lines:
        t = l.split()
        if len(t) >= 5:
            out.append("%s %s %s %s %s\n" % (t[0], t[1], t[2], t[3], t[4]))
    with open(p, "w", encoding="utf-8") as f:
        f.writelines(out)
    converted += 1
print("转 5 列的文件数:", converted)
n5 = sum(1 for f in os.listdir(L) if os.path.getsize(os.path.join(L, f)) > 0)
print("当前有框(正样本) label 数:", n5)
