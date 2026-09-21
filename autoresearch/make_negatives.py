# -*- coding: utf-8 -*-
"""从 AllOriginal0.3 的空标签帧里抽 ~N 张做负样本(背景)，按视频分层、放专门文件夹。"""
import os, random, shutil, re

SRC = r"D:\Dataset\AllOriginal0.3"          # 有 images/ + labels/
OUT = r"D:\Dataset\AllOriginal_neg"          # 负样本输出
N = 200
SEED = 0

def vid_of(stem):
    m = re.match(r"^(\d+)", stem)
    return m.group(1) if m else "other"

lbl_dir = os.path.join(SRC, "labels")
img_dir = os.path.join(SRC, "images")
os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
os.makedirs(os.path.join(OUT, "labels"), exist_ok=True)

# 空标签(背景)候选，按视频分组
cand = {}   # vid -> [stems]
for fn in os.listdir(lbl_dir):
    p = os.path.join(lbl_dir, fn)
    if os.path.getsize(p) == 0:               # 0 字节 = 空标签(背景)
        stem = os.path.splitext(fn)[0]
        cand.setdefault(vid_of(stem), []).append(stem)

print("空标签(背景)候选总数:", sum(len(v) for v in cand.values()), " 视频数:", len(cand))

rng = random.Random(SEED)
# 按视频分层抽 N 张（每视频按比例配额，避免全来自一个视频）
vids = sorted(cand, key=lambda v: -len(cand[v]))
total = sum(len(v) for v in cand.values())
quota = {}
remain = N
for vi, v in enumerate(vids):
    n = max(1, round(N * len(cand[v]) / total))
    quota[v] = n
# 修正总数到 N
diff = N - sum(quota.values())
if diff != 0 and vids:
    # 从最大的视频增减
    quota[vids[0]] = max(0, quota[vids[0]] + diff)

selected = []
for v in vids:
    pool = cand[v]
    rng.shuffle(pool)
    for s in pool[:max(0, quota[v])]:
        selected.append(s)
selected = selected[:N]
print("选中负样本:", len(selected))

copied = miss = 0
for s in selected:
    ip = os.path.join(img_dir, s + ".jpg")
    if not os.path.exists(ip):
        ip = os.path.join(img_dir, s + ".png")
    if not os.path.exists(ip):
        miss += 1; continue
    shutil.copy2(ip, os.path.join(OUT, "images", s + ".jpg"))
    open(os.path.join(OUT, "labels", s + ".txt"), "w", encoding="utf-8").close()  # 空标签
    copied += 1

print("拷入 %d 张负样本 → %s (images+空labels)" % (copied, OUT))
print("校验: images=%d labels=%d" % (len(os.listdir(OUT + "/images")), len(os.listdir(OUT + "/labels"))))
