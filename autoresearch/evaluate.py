"""Evaluate a trained YOLO detector on a labelled dataset split."""
import argparse
import os

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a YOLO helmet detector")
    parser.add_argument("--weights", default="runs/detect/helmet/weights/best.pt")
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--split", choices=("val", "test", "train"), default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--device", default="0")
    parser.add_argument("--save-json", action="store_true")
    parser.add_argument("--no-plots", dest="plots", action="store_false")
    parser.set_defaults(plots=True)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="helmet_eval")
    return parser.parse_args()


def main():
    args = parse_args()
    # weights 单独取出，其余参数直接转发给 ultralytics
    val_args = vars(args).copy()
    val_args.pop("weights")
    metrics = YOLO(args.weights).val(**val_args)
    box = metrics.box

    # 汇总内容统一放进一个列表：既打印到终端，又写入文件留档
    lines = []
    lines.append(f"Evaluated split: {args.split}")
    lines.append(f"Weights: {args.weights}")
    lines.append(f"Data: {args.data}")

    # 宏平均指标（所有类别平均）
    lines.append("\nOverall (macro average)")
    lines.append(f"  Precision    {box.mp:.4f}")
    lines.append(f"  Recall       {box.mr:.4f}")
    lines.append(f"  mAP50        {box.map50:.4f}")
    lines.append(f"  mAP50-95     {box.map:.4f}")

    # 逐类别指标：P/R/AP50/AP50-95 及该类别样本数
    lines.append("\nPer class")
    for i, class_id in enumerate(box.ap_class_index):
        instances = int(metrics.nt_per_class[class_id])
        lines.append(
            f"  {metrics.names[class_id]} (n={instances}): "
            f"P={box.p[i]:.4f} R={box.r[i]:.4f} "
            f"AP50={box.ap50[i]:.4f} AP50-95={box.ap[i]:.4f}"
        )

    # 单图耗时（预处理/推理/后处理）
    speed = ", ".join(f"{key}={value:.1f}ms" for key, value in metrics.speed.items())
    lines.append(f"\nSpeed per image: {speed}")
    lines.append(f"Artifacts: {metrics.save_dir}")

    # 打印到终端（保持原有输出不变）
    print("\n".join(lines))

    # 写入留档文件：与曲线图保存在同一评测目录下，便于事后查阅
    summary_path = os.path.join(metrics.save_dir, "eval_metrics.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[留档] 评测汇总已保存: {summary_path}")


if __name__ == "__main__":
    main()
