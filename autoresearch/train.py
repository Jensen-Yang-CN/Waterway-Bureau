"""Train a YOLO detector（autoresearch 托管版）。

- 超参透传：训练策略 / 损失权重 / 数据增强全部暴露为命令行参数，给自治研究 agent
  一个可编辑的实验面。默认 None = 交给 ultralytics 默认值。
- --proxy 实验模式（v7 起）：数据集 = data/merged_yolo_zh（4 类结构损伤，已分组切分
  train/val/test），预算锚点 = **250 epochs / imgsz 1792 / batch 8** / patience 10（单轮 ~2-3.5 小时），
  优化器 = **adamw**（v7.5 带教定稿配方：AdamW + lr0=0.001 + 保守增强；显式 optimizer 下
  lr0/momentum(=beta1)/lrf/warmup 全部真实生效，无 auto 时代"改参数无效"问题）。
  不加 --proxy 就是普通全量训练（终审/晋升用，如 100+ epochs）。
  （带教配方全文：optimizer adamw / lr0 0.001 / hsv_h 0.01 / hsv_s 0.25 / hsv_v 0.20 / scale 0.10 /
   translate 0.03 / fliplr 0.5 / degrees 0.0 / perspective 0.0 / mosaic 0.0 / mixup 0.0 / erasing 0.0 /
   nbs 64 / amp true / rect true——后三者 = ultralytics 默认，无需显式。）
  ⚠️ 换优化器+换增强配方 = 换新尺子：本轮结论只与同配方链可比，别与 SGD 时代（640/1280 链）直接比。
  显存估算 ~20-28GB（55GB 可用内稳），再紧张传 --batch 4/2。）
"""
import argparse

from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG

PROXY_DATA = "data/merged_yolo_zh/data.yaml"  # v7：4 类结构损伤，分组切分后的训练数据


def parse_args():
    parser = argparse.ArgumentParser(description="Train a YOLO detector")
    # 标注图例（模型每轮读 train.py 全文，同样看得到；人读更直观）：
    #   ✅【实验面】= 大模型唯一能改的区域，改动会真传给 YOLO().train() 并影响训练
    #   [硬死]      = 改了也无效（被 pop / agent.py CLI 强传覆盖）
    #   [死参数]    = ultralytics 8.4.115 弃用，改了无效
    #   [有害]      = 改了会真生效，但绕过 --proxy 预算收紧 / 破坏确定性 / 改坏路径 → 严禁
    #   [勿动]      = 脚本开关 / 系统参数

    # ---------- 原有参数：默认值 = --proxy 收紧的锚点，agent 一律勿动 ----------
    # 三类结局：[硬死] 改了无效 → --weights --name --resume
    #          [有害] 改了会生效 → --data --epochs --imgsz --batch --patience（绕过 proxy 收紧）
    #                              → --seed --device --workers --project（破坏确定性/路径/设备）
    parser.add_argument("--data", default="data.yaml")          # [有害] proxy 依赖 ==data.yaml 才换新数据集，勿动
    parser.add_argument("--weights", default="yolov26s.pt")      # [硬死] 被 pop + agent.py 每轮 CLI 强传，改了无效
    parser.add_argument("--epochs", type=int, default=250)      # [有害] v7.5 锚点 = 250（带教配方；anchor 直连）；显式 --epochs N≠250 时用 N，勿动
    parser.add_argument("--imgsz", type=int, default=1792)      # [有害] v7.3 起 proxy 锚点 = 1792，勿动
    parser.add_argument("--batch", type=int, default=8)         # [有害] v7.4 锚点=8（约 20-28GB，共享 B200 稳）；显式 --batch N≠8 时用 N，勿动
    parser.add_argument("--device", default="0")                # [有害] 改了换设备，勿动
    parser.add_argument("--workers", type=int, default=8)       # [有害] 改了换 dataloader 线程，勿动
    parser.add_argument("--patience", type=int, default=0)      # [有害] 不要给我乱动
    parser.add_argument("--cache", action="store_true")         # [勿动] 脚本开关
    parser.add_argument("--project", default="runs/detect")     # [有害] 改了输出目录 find_output 找不到→ERROR
    parser.add_argument("--name", default="helmet")             # [硬死] agent.py 每轮 CLI 强传 --name，改了无效
    parser.add_argument("--resume", metavar="CHECKPOINT")       # [硬死] 被 pop，只在断点续训分支用
    parser.add_argument("--seed", type=int, default=0)          # [有害] 改了破坏确定性，gate 字节级对比失效

    # ---------- 训练策略超参（v7.5 起 default = 带教定稿配方，不再是 ultralytics 默认）----------
    # ✅【实验面】模型可改。例外：
    #   --optimizer [有害] 当前锚点 = adamw（带教指定 2026-08-25），default 勿动；
    #   ALERT：显式 optimizer=adamw 下 lr0/momentum(=beta1)/lrf/warmup 全部【真实生效】
    #   （auto 时代"改参数全无效"的病根是 auto 分支硬覆盖，显式指定后不存在）；
    #   --label_smoothing [死参数] 8.4.115 弃用，改了无效。
    parser.add_argument("--optimizer", default="adamw")  # [有害] 带教配方锚点=adamw；改 None→proxy 曾强转 sgd（该规则已退役），改其他=换基线，严禁
    parser.add_argument("--lr0", type=float, default=0.003)  # v7.6：0.001→0.003（v7.5 实测欠拟合：250ep×2 训练后 train 拟合只有 0.1774、R=0.41——0.001 步长走不动；0.003 是 AdamW+1792 微调的常规档位）
    parser.add_argument("--lrf", type=float, default=None)
    parser.add_argument("--momentum", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--warmup_epochs", type=float, default=None)
    parser.add_argument("--warmup_momentum", type=float, default=None)
    parser.add_argument("--warmup_bias_lr", type=float, default=None)
    parser.add_argument("--cos_lr", action="store_true", default=None)
    parser.add_argument("--box", type=float, default=None)  # box 损失权重
    parser.add_argument("--cls", type=float, default=None)  # cls 损失权重
    parser.add_argument("--dfl", type=float, default=None)  # dfl 损失权重
    parser.add_argument("--dropout", type=float, default=None)
    # [死参数] 8.4.115 弃用，ultralytics 收下后打警告并丢弃；保留入口 = 模型真传了
    # 会被 DEFAULT_CFG 过滤丢 → 变 REVERT 而不是 ERROR（见运维手册 §7.15 问题六附注）。
    parser.add_argument("--label_smoothing", type=float, default=None)

    # ---------- 数据增强超参（v7.5 起 default = 带教"保守增强"配方）----------
    # ✅【实验面】模型可改；⚠️ 这些值已在基线里，"原样重提"会被 no-op 预检拦截（改回 ultralytics
    #    默认值 = 真实改动，是合法实验，但注意别跟基线配方撞名混淆）。
    parser.add_argument("--hsv_h", type=float, default=0.01)     
    parser.add_argument("--hsv_s", type=float, default=0.30)    
    parser.add_argument("--hsv_v", type=float, default=0.20)    
    parser.add_argument("--degrees", type=float, default=0.0)     
    parser.add_argument("--translate", type=float, default=0.03) 
    parser.add_argument("--scale", type=float, default=0.10)     
    parser.add_argument("--shear", type=float, default=5)         
    parser.add_argument("--perspective", type=float, default=0.0)
    parser.add_argument("--flipud", type=float, default=None)
    parser.add_argument("--fliplr", type=float, default=0.5)
    parser.add_argument("--mosaic", type=float, default=0.6)     
    parser.add_argument("--mixup", type=float, default=0.05)     
    parser.add_argument("--close_mosaic", type=int, default=None)
    parser.add_argument("--erasing", type=float, default=0.0)   
    # ---------- 代理实验模式 ----------
    parser.add_argument("--proxy", action="store_true",  # [勿动] 脚本开关，agent.py 每轮都会传
                        help="实验模式：切 merged_yolo_zh 训练数据 + 收紧预算，单轮约 10 分钟")
    return parser.parse_args()


def main():
    args = parse_args()

    # 断点续训（原逻辑保留）
    if args.resume:
        YOLO(args.resume).train(resume=True)
        return

    train_args = vars(args).copy()
    train_args.pop("weights")
    train_args.pop("resume")
    train_args.pop("proxy")

    # 实验模式：换数据源 + 收紧预算（仅当该参数还是默认值时才覆盖，显式传入的优先）
    if args.proxy:
        if args.data == "data.yaml":
            train_args["data"] = PROXY_DATA
        if args.cache is False:
            train_args["cache"] = True        # 大图多（34 张 24MP + 8 张 42MP），RAM 缓存性价比高
        # epochs/batch/imgsz 全部 anchor 直连（argparse default 即实际值，v7.4 起不再做"哨兵+替换"，
        # 历史教训：哨兵值被外部改过导致替换永不触发，实际跑回错误值）
        if args.patience == 50:
            train_args["patience"] = 10
        if args.name == "helmet":
            train_args["name"] = "merged_run"
        # v7.5 起优化器锚点 = adamw（带教配方，argparse default 直连），不再强制 sgd——
        # 该 sgd 强制规则是 auto 时代产物（auto 硬覆盖 lr0/momentum 才需要绕）；显式 optimizer 无覆盖问题。
        train_args["project"] = args.project

    # 只转发非 None 的参数：None 表示"用 ultralytics 默认"，不覆盖
    train_args = {k: v for k, v in train_args.items()
                  if v is not None and hasattr(DEFAULT_CFG, k)}
    # ↑ 软性合法参数表的硬兜底（harness 保护，勿动）：模型若私自新增 argparse 参数
    #   （历史 exp62 --fl_gamma / exp18 anchor_t），会被丢弃 → 变 REVERT 而不是 ERROR。
    #   ⚠️ 判断必须用 hasattr，不能写 `k in DEFAULT_CFG`：8.4.115 的 DEFAULT_CFG 是
    #   IterableSimpleNamespace，`in` 对它的键永远返回 False，会把所有参数都丢掉
    #   （曾把 baseline 误训成 coco8 默认参数，见运维手册 §7.15 问题六）。

    YOLO(args.weights).train(**train_args)


if __name__ == "__main__":
    main()
