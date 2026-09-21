# 项目简介（Description）

> 以下文本约 300 字，可直接用作 GitHub 仓库的 About 描述或交付说明。

面向航道及水工建筑物巡检影像的水工结构损伤智能检测系统，自动识别构件错位、可见冲刷裂口、
水下冲刷破损、可见结构破损四类典型病害。检测内核为 YOLO 系列模型，主力版本采用三数据集组合训练：
301 张人工标注主数据集，叠加伪标注正样本与背景负样本共 788 张，正负比约 1:1，在保持召回的同时
显著降低真实视频误报。项目另实现一套大模型驱动的自治超参搜索框架，以「提假设—改配置—训练—评测—裁决」
闭环在单卡上自动完成参数探索，并用 mAP50-95 净增与分类别 AP50 下限双重门控防止指标注水。
推荐权重 retrain_0831_3set 在训练口径下取得 mAP50 0.909、mAP50-95 0.673。
仓库完整收录代码、数据集、模型权重与实验记录，可直接复现训练与推理。

---

## 短版（约 100 字，用于列表页 / 汇报摘要）

面向航道水工建筑物巡检影像的 4 类结构损伤检测（构件错位 / 可见冲刷裂口 / 水下冲刷破损 / 可见结构破损）。
基于 YOLO 系列模型与三数据集组合训练，配套大模型驱动的自治超参搜索框架，仓库含完整代码、数据集与模型权重。

## 英文版（约 150 words，用于国际化场景）

A YOLO-based intelligent detection system for structural damage in waterway and hydraulic
infrastructure inspection imagery. It recognizes four damage types: component misalignment,
visible scour cracking, submerged scour damage, and visible structural damage. The recommended
model is trained on a three-dataset combination — 301 manually annotated images plus
pseudo-labelled positives and stratified background negatives, 788 images in total at roughly
1:1 positive-to-negative ratio — which markedly reduces false positives on real inspection video
while preserving recall. The repository also includes an LLM-driven autonomous hyperparameter
search framework that closes a propose-patch-train-evaluate-verdict loop on a single GPU, gated
by both a mAP50-95 net-gain threshold and a per-class AP50 floor to prevent metric gaming. The
recommended checkpoint (`retrain_0831_3set`) reaches mAP50 0.909 / mAP50-95 0.673 under the
training split protocol. Code, datasets, model weights, and full experiment logs are included for
direct reproduction of both training and inference.
