# ==================== 1. 导入依赖 ====================
# argparse 用于解析命令行参数，例如 --dropout 0.2。
import argparse
# 将每个 epoch 的训练和验证指标保存为 CSV 表格。
import csv
# 保存实验配置及最终评估结果，便于后续分析。
import json
# 操作工作目录、文件及原子替换。
import os
# Python 自带的随机数模块。
import random
# 用于检查浮点超参数是否为有限数值。
import math
# 记录 Python 运行环境版本。
import platform
# 计算源代码的 SHA-256 哈希值，识别文件内容是否发生改变。
import hashlib
# 使用正则表达式检查实验名称是否合法。
import re
# 以 Path 对象拼接和管理文件路径。
from pathlib import Path

# NumPy：随机采样（例如 MixUp 的 Beta 分布）及随机状态管理。
import numpy as np
# PyTorch：张量运算、自动求导、GPU 计算和模型保存。
import torch
# 神经网络组件和损失函数。
import torch.nn as nn
# 优化器及学习率调度器。
import torch.optim as optim


# ==================== 2. 设置随机种子 ====================
# 尽量保证相同配置和随机种子的实验可复现；不同硬件或版本仍可能产生差异。
# 注意：随机种子固定的是随机数序列，不是让每次随机操作都产生相同数字。
def set_seed(seed):
    # 固定 Python random 模块的随机数序列。
    random.seed(seed)
    # 固定 NumPy 随机数序列，包括本文件中的 MixUp 系数采样。
    np.random.seed(seed)
    # 设置 PyTorch 的随机种子，例如影响模型初始化和随机排列。
    torch.manual_seed(seed)
    # 判断是否可以使用 CUDA GPU。
    if torch.cuda.is_available():
        # 为所有 CUDA GPU 设置随机种子。
        torch.cuda.manual_seed_all(seed)
    # Aim for repeatability. This can reduce training speed slightly.
    # 要求 cuDNN 尽可能使用确定性的算法；可能牺牲部分训练速度。
    torch.backends.cudnn.deterministic = True
    # 关闭 cuDNN 的自动性能基准搜索，减少算法选择带来的不确定性。
    # 这两项设置不等于所有 PyTorch 操作都完全确定。
    torch.backends.cudnn.benchmark = False


# ==================== 3. MixUp 数据混合 ====================
# 输入 images 通常为 [B, C, H, W]，labels 为 [B] 的整数类别索引。
# alpha 控制 Beta 分布的形状；本函数只在 alpha > 0 时被调用。
# 返回混合图片、原标签、打乱后的标签以及混合比例 lam。
def mixup_batch(images, labels, alpha):
    """MixUp (Zhang et al., 2018): one Beta(alpha, alpha) coefficient per batch.
    Pair examples by random permutation. Reference: https://github.com/facebookresearch/mixup-cifar10
    """
    # 从 Beta(alpha, alpha) 分布中抽取一个 0~1 之间的混合系数。
    # 同一个 batch 共用该系数，而不是为每一张图片分别抽取。
    # alpha 较小时分布更偏向两端；alpha=1 时为均匀分布。
    lam = float(np.random.beta(alpha, alpha))
    # 生成 batch 内索引的随机排列，且索引位于与图片相同的设备。
    # 例如 B=4 时可能得到 [2, 0, 3, 1]，对应四张图片的配对对象。
    # 随机排列允许某张图片恰好与自身配对。
    index = torch.randperm(images.size(0), device=images.device)
    # 逐元素线性混合原始图片及随机配对图片，输出形状与 images 一致。
    # 例如 lam=0.7 时，混合图片由 70% 原图片和 30% 配对图片构成。
    mixed_images = lam * images + (1.0 - lam) * images[index]
    # 保留两组整数标签，而非在这里显式构造 soft label。
    # 稍后对两组标签分别计算交叉熵，再按 lam 加权。
    return mixed_images, labels, labels[index], lam


# ==================== 4. 训练一个 epoch ====================
# net 是模型，loader 提供训练 batch，criterion 是损失函数，optimizer 更新模型参数。
# device 指定 CPU/GPU；max_batches 用于限制冒烟测试的 batch 数量。
# mixup_alpha=0 表示不启用 MixUp。
def train_one_epoch(net, loader, criterion, optimizer, device, max_batches=None,
                    mixup_alpha=0.0):
    # 切换为训练模式：启用 Dropout（若 p>0），BatchNorm 使用当前 batch 统计量并更新运行统计量。
    # train() 本身不会执行训练；参数更新仍依赖 backward() 和 optimizer.step()。
    net.train()  # Enable training behavior, e.g. BatchNorm updates.
    # 累计样本级损失总和（每批平均损失乘以该批样本数）。
    loss_sum = 0.0
    # 累计正确预测数；MixUp 模式下则累计加权正确数，可能不是整数。
    correct = 0
    # 累计实际处理的样本数量。
    total = 0

    # 遍历 DataLoader：batch_idx 从 0 开始，images 和 labels 分别是当前批次的图片与标签。
    for batch_idx, (images, labels) in enumerate(loader):
        # 如果设定最大 batch 数，达到上限后停止；正常完整训练/评估时不限制。
        if max_batches is not None and batch_idx >= max_batches:
            break

        # 将图片张量转移到目标设备；non_blocking=True 尝试异步传输（实际效果取决于内存和设备条件）。
        images = images.to(device, non_blocking=True)
        # 标签也必须位于同一设备，才能与模型输出计算损失。
        labels = labels.to(device, non_blocking=True)

        # 清空上一批次累积的梯度，防止 PyTorch 默认梯度累加影响本批次更新。
        optimizer.zero_grad()
        # alpha 大于 0 时启用 MixUp；否则使用未混合的图片。
        if mixup_alpha > 0:
            # MixUp: use mixed images and a weighted sum of two cross-entropy losses.
            # 生成混合图片及对应的两组标签和混合系数。
            mixed_images, labels_a, labels_b, lam = mixup_batch(images, labels, mixup_alpha)
            # 前向传播：输出每张混合图片的类别 logits，CIFAR-10 中通常为 [B, 10]。
            outputs = net(mixed_images)
            # 使用同一组 logits 分别计算两组标签的交叉熵，再按混合比例加权。
            # 数学上等价于以 lam*y_a+(1-lam)*y_b 为软标签计算交叉熵（这里 y 是 one-hot 标签）。
            loss = lam * criterion(outputs, labels_a) + (1.0 - lam) * criterion(outputs, labels_b)
        else:
            # 未启用 MixUp 时，直接使用原 batch（可能已进行常规数据增强）前向传播。
            # Baseline、Dropout、Weight Decay 都走这一分支。
            outputs = net(images)              # Original baseline path
            # 计算普通交叉熵，CrossEntropyLoss 内部处理 log-softmax，无需事先调用 softmax。
            loss = criterion(outputs, labels)  # Cross-entropy loss
        # 反向传播，计算损失对可训练参数的梯度；此时尚未更新参数。
        loss.backward()                    # Compute gradients
        # SGD 根据梯度、学习率、动量和 Weight Decay 设置更新模型参数。
        optimizer.step()                   # Update parameters

        # 取当前 batch 的样本数；最后一个 batch 不一定与设定 batch size 相等。
        n = labels.size(0)
        # item() 将标量张量转为 Python 数字；乘 n 后累加，使最终平均损失按样本数加权。
        loss_sum += loss.item() * n
        # 根据是否使用 MixUp 选择训练准确率的计算方式。
        if mixup_alpha > 0:
            # Weighted accuracy on mixed images, NOT ordinary clean training accuracy.
            # 在类别维度上选择最大 logit 的索引，即模型预测类别。
            predictions = outputs.argmax(dim=1)
            # 分别统计预测与两组标签匹配的次数，并用 MixUp 系数加权。
            # 例如预测为 A、混合比例为 0.7*A+0.3*B，则 A 与 B 不同时该样本贡献 0.7。
            # 因此此训练准确率不能直接当成普通未混合图片的准确率。
            correct += (lam * (predictions == labels_a).sum().item()
                        + (1.0 - lam) * (predictions == labels_b).sum().item())
        else:
            # 将预测类别与真实标签逐一比较；True 计为 1，求和得到本批正确数。
            correct += (outputs.argmax(dim=1) == labels).sum().item()
        # 累计已处理样本数，作为平均损失和准确率的分母。
        total += n

    # 返回整个已处理数据范围的样本平均损失和百分比准确率（例如 92.4）。
    return loss_sum / total, 100.0 * correct / total


# ==================== 5. 验证/测试模型 ====================
# 关闭本函数内的梯度记录以节省显存和计算开销；仅前向传播，不进行训练。
@torch.no_grad()
# 同一个评估函数可用于验证集和测试集；不对输入执行本文件中的 MixUp。
def evaluate(net, loader, criterion, device, max_batches=None):
    # 切换至评估模式：关闭 Dropout，BatchNorm 使用已经保存的运行统计量。
    # 与 no_grad() 不同，eval() 改变层的行为，但本身不会关闭自动求导。
    net.eval()  # Disable training behavior; use BatchNorm running statistics.
    # 累计样本级损失总和（每批平均损失乘以该批样本数）。
    loss_sum = 0.0
    # 累计正确预测数；MixUp 模式下则累计加权正确数，可能不是整数。
    correct = 0
    # 累计实际处理的样本数量。
    total = 0

    # 遍历 DataLoader：batch_idx 从 0 开始，images 和 labels 分别是当前批次的图片与标签。
    for batch_idx, (images, labels) in enumerate(loader):
        # 如果设定最大 batch 数，达到上限后停止；正常完整训练/评估时不限制。
        if max_batches is not None and batch_idx >= max_batches:
            break

        # 将图片张量转移到目标设备；non_blocking=True 尝试异步传输（实际效果取决于内存和设备条件）。
        images = images.to(device, non_blocking=True)
        # 标签也必须位于同一设备，才能与模型输出计算损失。
        labels = labels.to(device, non_blocking=True)
        # 对评估图片进行前向传播，得到分类 logits；此处不会更新模型参数。
        outputs = net(images)
        # 计算普通交叉熵损失，用真实类别标签评价模型。
        loss = criterion(outputs, labels)

        # 取当前 batch 的样本数；最后一个 batch 不一定与设定 batch size 相等。
        n = labels.size(0)
        # item() 将标量张量转为 Python 数字；乘 n 后累加，使最终平均损失按样本数加权。
        loss_sum += loss.item() * n
        # 将预测类别与真实标签逐一比较；True 计为 1，求和得到本批正确数。
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        # 累计已处理样本数，作为平均损失和准确率的分母。
        total += n

    # 返回整个已处理数据范围的样本平均损失和百分比准确率（例如 92.4）。
    return loss_sum / total, 100.0 * correct / total


# ==================== 6. 保存模型检查点 ====================
# checkpoint 不只是权重，还可以包含优化器、调度器和随机数状态，用于继续训练。
def save_checkpoint(path, state):
    """Atomically replace a checkpoint to protect the previous saved epoch."""
    # 先生成同目录下的临时文件路径，例如 best.pth -> best.tmp。
    temporary_path = path.with_suffix(".tmp")
    # 先将完整状态写入临时文件，避免直接覆盖已有 checkpoint。
    torch.save(state, temporary_path)
    # 写入成功后原子替换目标文件，降低中途退出造成原有 checkpoint 损坏的风险。
    # 这并不保证断电时数据一定已经持久化到磁盘。
    os.replace(temporary_path, path)


# ==================== 7. 保存训练历史 ====================
# 将截至当前 epoch 的全部历史记录写入 CSV，而不是只追加一行。
def save_history(path, history):
    # 定义 CSV 列名及顺序：轮数、学习率、训练损失/准确率、验证损失/准确率。
    fieldnames = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc"]
    # 以覆盖模式打开文件；with 在结束后自动关闭文件，newline 避免 CSV 额外空行。
    with path.open("w", newline="", encoding="utf-8") as f:
        # 创建按字典键名写入 CSV 的对象。
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        # 写入列名。
        writer.writeheader()
        # 每个 epoch 的指标字典写成一行。
        writer.writerows(history)


# ==================== 8. 绘制训练曲线 ====================
# 使用 history 中记录的数据生成 Loss 和 Accuracy 两张曲线图，无需重新训练。
def save_curves(result_dir, history, mixup_alpha=0.0):
    try:
        # 绘图库用于将训练历史转化为图像。
        import matplotlib
        # 使用非交互式 Agg 后端，使没有图形桌面的云端 Linux 也能保存图片。
        matplotlib.use("Agg")  # Save figures without opening a GUI.
        import matplotlib.pyplot as plt
    # 若缺少绘图库，只跳过绘图；已经保存的 CSV 数据仍然可用。
    except ImportError:
        print("matplotlib not installed: CSV is saved, but figures are skipped.")
        return

    # 提取每条历史记录的 epoch 编号作为横坐标。
    epochs = [row["epoch"] for row in history]

    # 创建独立的图形，避免两类曲线画到同一张图中。
    plt.figure()
    # 绘制训练损失；若使用 MixUp，在图例中注明训练损失定义的差别。
    plt.plot(epochs, [row["train_loss"] for row in history],
             label="Training (MixUp)" if mixup_alpha > 0 else "Training")
    # 在同一张图中绘制验证损失，以观察训练与验证表现的差距。
    plt.plot(epochs, [row["val_loss"] for row in history], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    # 显示图例以区分训练和验证曲线。
    plt.legend()
    # 自动调整布局，减少坐标轴标签被裁切的情况。
    plt.tight_layout()
    # 将损失曲线保存为 PNG，分辨率设为 160 DPI。
    plt.savefig(result_dir / "loss_curve.png", dpi=160)
    # 关闭当前图形，释放绘图资源。
    plt.close()

    # 创建独立的图形，避免两类曲线画到同一张图中。
    plt.figure()
    # 绘制训练准确率；MixUp 的训练曲线明确标注为加权准确率。
    plt.plot(epochs, [row["train_acc"] for row in history],
             label="Training (MixUp weighted accuracy)" if mixup_alpha > 0 else "Training")
    # 绘制普通验证准确率，可用于观察不同 epoch 的泛化表现。
    plt.plot(epochs, [row["val_acc"] for row in history], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    # 显示图例以区分训练和验证曲线。
    plt.legend()
    # 自动调整布局，减少坐标轴标签被裁切的情况。
    plt.tight_layout()
    # 将准确率曲线保存为 PNG。
    plt.savefig(result_dir / "accuracy_curve.png", dpi=160)
    # 关闭当前图形，释放绘图资源。
    plt.close()


# ==================== 9. 主函数：组织完整实验 ====================
# 负责读取参数、准备数据与模型、训练验证、保存 checkpoint、最终测试。
def main():
    # 创建命令行解析器，使一个脚本可以运行不同正则化配置，无需手动修改训练逻辑。
    parser = argparse.ArgumentParser(description="FYP CIFAR-10 ResNet-18 regularisation experiments")
    # 训练总轮数，默认为 200；一个 epoch 是训练 DataLoader 的一次完整遍历（冒烟测试除外）。
    parser.add_argument("--epochs", type=int, default=200)
    # 本次运行的随机种子，可分别指定 42、43、44 等用于独立重复实验。
    parser.add_argument("--seed", type=int, default=42)
    # 初始学习率：控制参数更新的步长，随后由调度器调整。
    parser.add_argument("--lr", type=float, default=0.1)
    # SGD 动量系数：利用历史梯度形成累积更新方向。
    parser.add_argument("--momentum", type=float, default=0.9)
    # 权重衰减系数；此处通过 SGD 的 weight_decay 参数实现，默认 0（关闭）。
    parser.add_argument("--weight-decay", type=float, default=0.0)
    # Dropout 概率 p；训练时随机将部分特征置零，默认 0（关闭）。
    parser.add_argument("--dropout", type=float, default=0.0)
    # MixUp 的 Beta 分布形状参数；0 作为关闭 MixUp 的约定值。
    parser.add_argument("--mixup-alpha", type=float, default=0.0)
    # 布尔开关：出现该参数时只保存验证结果，不执行正式测试集评估。
    # 用于超参数选择阶段，避免用测试集挑选正则化配置。
    parser.add_argument("--validation-only", action="store_true",
                        help="Skip official test set evaluation during hyperparameter selection")
    # 实验名称，用于检查预设配置及命名结果目录。
    parser.add_argument("--experiment", type=str, default="B0")
    # 开启断点续训，从 last.pth 记录的已完成 epoch 之后继续。
    parser.add_argument("--resume", action="store_true", help="Continue from the last completed epoch")
    # 冒烟测试开关：只执行极少 batch，检查代码流程是否能跑通，不作为正式实验结果。
    parser.add_argument("--smoke-test", action="store_true", help="Only 4 training and 2 validation batches")
    # 解析实际输入的命令行参数，之后可通过 args.xxx 获取值（连字符会转为下划线）。
    args = parser.parse_args()

    # Protect the named configurations in the supervisor's experimental plan.
    # 检查三个正则化参数是否为有限数值，排除 NaN 和无穷大。
    if not all(math.isfinite(x) for x in (args.weight_decay, args.dropout, args.mixup_alpha)):
        parser.error("Regularisation parameters must be finite")
    # 限制权重衰减与 MixUp alpha 非负，Dropout 概率位于 [0,1)。
    if args.weight_decay < 0 or args.mixup_alpha < 0 or not 0 <= args.dropout < 1:
        parser.error("Require weight decay >= 0, MixUp alpha >= 0 and 0 <= dropout < 1")
    # 限制实验名以字母或数字开头，之后只能使用字母、数字、下划线或连字符，避免不合法路径。
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.experiment):
        parser.error("Invalid experiment name")
    # 预设实验配置：每个元组依次是 (weight_decay, dropout, mixup_alpha)。
    # B0 为不启用这三种正则化的基线；W、D、M 分别对应三种方法的两个强度。
    # 这些预设每次只改变一种正则化方法，其余两种保持关闭。
    expected = {
        "B0": (0.0, 0.0, 0.0),
        "W1": (1e-4, 0.0, 0.0), "W2": (5e-4, 0.0, 0.0),
        "D1": (0.0, 0.2, 0.0), "D2": (0.0, 0.5, 0.0),
        "M1": (0.0, 0.0, 0.2), "M2": (0.0, 0.0, 1.0),
    }
    # 将命令行传入的三个数值组成同样顺序的元组。
    actual = (args.weight_decay, args.dropout, args.mixup_alpha)
    # 对于预设实验名，要求实际参数与预设完全一致；自定义名称不受该映射限制。
    # 例如 D1 必须传入 --dropout 0.2，否则立即报错，防止实验标签与真实设置不一致。
    if args.experiment in expected and actual != expected[args.experiment]:
        parser.error(f"{args.experiment} requires (weight decay, dropout, MixUp alpha) = {expected[args.experiment]}")

    # 训练轮数必须至少为 1。
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    # 禁止将断点续训和冒烟测试同时使用。
    if args.resume and args.smoke_test:
        parser.error("Do not combine --resume with --smoke-test")
    # 冒烟测试仅训练 1 个 epoch（后面还会限制 batch 数），正式训练使用指定轮数。
    total_epochs = 1 if args.smoke_test else args.epochs

    # dataset.py uses root='./data', so keep the working directory at project root.
    # 当前脚本位于 src 下，因此向上两级获得项目根目录的绝对路径。
    project_root = Path(__file__).resolve().parent.parent
    # 将工作目录切换到项目根目录，使 dataset.py 使用的相对数据路径 ./data 正确解析。
    os.chdir(project_root)

    # 在导入数据模块和创建模型之前设置种子，控制后续随机操作。
    set_seed(args.seed)
    # 优先使用 CUDA GPU，否则选择 CPU。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 正式训练要求有 CUDA GPU；仅冒烟测试允许在 CPU 上运行。
    if device.type != "cuda" and not args.smoke_test:
        raise RuntimeError("CUDA GPU not found. Run official 200-epoch training on your GPU server.")
    # 若使用 GPU，打印设备名称；否则打印 CPU 冒烟测试提示。
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("Device: CPU (smoke test only)")

    # Import AFTER setting seeds: dataset.py currently contains top-level loading/debug code.
    # 导入三个数据加载器。由于 dataset.py 导入时可能直接执行数据加载等顶层代码，
    # 这里安排在设置随机种子之后；具体划分和数据增强由 dataset.py 实现。
    from dataset import train_loader, val_loader, test_loader
    # 导入项目中定义的 ResNet-18 网络结构。
    from models.resnet import ResNet18


    # 【Dropout 的接入位置】把 p 传给模型构造函数，再将模型参数及缓冲区移到目标设备。
    # 本脚本记录的位置为 flatten 之后、linear 分类层之前；实际层定义在 models/resnet.py 中。
    # 训练时由 net.train() 启用，评估时由 net.eval() 关闭；p=0 时不丢弃特征。
    # 标准 PyTorch Dropout 会将保留的特征按 1/(1-p) 缩放，以维持训练时的期望值。
    net = ResNet18(dropout=args.dropout).to(device)     # 将命令行中指定的 Dropout 参数传递给 ResNet-18 模型
    # 创建多类别交叉熵损失函数，接收原始 logits 与整数类别标签，默认按 batch 取平均。
    criterion = nn.CrossEntropyLoss()
    # 【Weight Decay 的接入位置】创建 SGD 优化器，管理 net.parameters() 中的参数。
    # SGD 中 weight_decay 会在更新时为梯度加入系数乘参数的项（随后参与动量更新）。
    # 对应常见的 L2 正则项梯度，但 loss.item() 记录的是这里计算的分类损失，不包含该惩罚项。
    # 这里未为 bias 或 BatchNorm 设置单独的参数组或排除规则。
    optimizer = optim.SGD(
        # 指定需要优化的参数、初始学习率和动量。
        net.parameters(), lr=args.lr, momentum=args.momentum,
        # 从命令行读取权重衰减系数，B0/D/M 预设为 0。
        weight_decay=args.weight_decay,
    )
    # 使用余弦退火调度学习率，T_max 为训练总轮数，默认 eta_min=0。
    # 每轮训练和验证后调用一次 scheduler.step()，为下一轮准备学习率。
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    # 将实验名与种子合并，例如 D1_seed42，避免不同运行结果混淆。
    name = f"{args.experiment}_seed{args.seed}"
    # 冒烟测试使用单独的名称前缀或提前返回，不与正式训练结果混用。
    if args.smoke_test:
        name = f"smoke_test_{name}"
    # 本次运行的指标、配置和训练曲线目录。
    result_dir = project_root / "results" / name
    # 本次运行的模型检查点目录。
    checkpoint_dir = project_root / "checkpoints" / name
    # 递归创建结果目录；若目录已存在，不因创建操作报错。
    result_dir.mkdir(parents=True, exist_ok=True)
    # 递归创建 checkpoint 目录。
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # 最后完成的 epoch 对应的检查点，用于断点续训。
    last_path = checkpoint_dir / "last.pth"
    # 验证准确率最高的 epoch 对应的检查点，用于最终测试。
    best_path = checkpoint_dir / "best.pth"
    # 每轮训练与验证指标的 CSV 文件路径。
    history_path = result_dir / "history.csv"

    # 导入 torchvision，以记录其软件版本。
    import torchvision

    # ==================== 10. 记录实验配置 ====================
    # 保存参数、数据、运行环境和代码指纹，方便后续核对实验是否可比较和可复现。
    # 其中数据增强、归一化、split_seed、Dropout 位置等为代码中写死的配置描述，并非动态检测结果。
    config = {
        "experiment": args.experiment,
        "architecture": "ResNet18 (kuangliu/pytorch-cifar)",
        "dataset": "CIFAR-10",
        # 记录三个 DataLoader 所对应数据集的样本数量。
        "train_size": len(train_loader.dataset),
        "val_size": len(val_loader.dataset),
        "test_size": len(test_loader.dataset),
        # 读取训练 DataLoader 实际设置的 batch size。
        "batch_size": train_loader.batch_size,
        # 记录数据集划分种子（此处硬编码为 42）；区别于本次训练的随机种子 seed。
        "split_seed": 42,  # Fixed by src/dataset.py
        # 记录本次独立训练运行的随机种子。
        "seed": args.seed,
        "epochs": total_epochs,
        "learning_rate": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        # 记录预期 Dropout 所在位置：展平特征之后，最终全连接层之前。
        "dropout_location": "after_flatten_before_linear",
        "mixup_alpha": args.mixup_alpha,
        # 区分 MixUp 加权训练准确率与训练期间常规增强图片的在线准确率。
        "train_acc_definition": "mixup_weighted" if args.mixup_alpha > 0 else "online_augmented",
        "optimizer": "SGD",
        "validation_only": args.validation_only,
        # 记录预期训练增强设置：先填充 4 像素再随机裁剪为 32×32，随机水平翻转概率为 0.5。
        "augmentation": {"random_crop": 32, "padding": 4, "horizontal_flip_p": 0.5},
        # 记录 RGB 三通道归一化均值和下一行的标准差；实际变换由数据模块执行。
        "normalization_mean": [0.4914, 0.4822, 0.4465],
        "normalization_std": [0.2023, 0.1994, 0.2010],
        "scheduler": "CosineAnnealingLR",
        "smoke_test": args.smoke_test,
        # 记录 PyTorch、torchvision、Python、NumPy、CUDA 和 cuDNN 版本及 GPU 型号。
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        # 记录当前 cuDNN 的确定性与 benchmark 设置。
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        # 为 train.py、dataset.py、models/resnet.py 计算源文件字节内容的 SHA-256 指纹。
        # 用于续训时检查代码是否发生变化；即使只增加注释，也会改变指纹。
        "source_sha256": {
            # 字典推导式：相对项目根目录的文件路径为键，文件字节的 SHA-256 十六进制摘要为值。
            str(path.relative_to(project_root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__).resolve(), project_root / "src/dataset.py",
                         project_root / "src/models/resnet.py")
        },
    }

    # ==================== 11. 初始化状态和断点续训 ====================
    # 新实验从第 0 个循环索引开始，即尚未完成任何 epoch。
    start_epoch = 0
    # 将最佳验证准确率初始化为 -1，保证首个正常验证结果可以成为最佳结果。
    best_val_acc = -1.0
    # 尚未记录最佳 epoch。
    best_epoch = 0
    # 新建列表，用于存储每轮训练和验证指标。
    history = []

    # 若命令行指定 --resume，则恢复已保存状态，否则初始化新实验。
    if args.resume:
        # 断点续训必须存在 last.pth；如果不存在则直接报错。
        if not last_path.exists():
            raise FileNotFoundError(f"No checkpoint to resume: {last_path}")
        # Only load checkpoints created by you; weights_only=False permits Python RNG state.
        # 读取完整检查点并映射到目标设备。weights_only=False 允许反序列化 Python/NumPy 等状态。
        # 只加载自己生成或可信的 checkpoint，避免不可信 pickle 数据执行恶意代码。
        state = torch.load(last_path, map_location=device, weights_only=False)
        # 逐项核对关键配置（实验名、种子、总轮数、优化器参数、正则化参数、数据规模等）。
        for key in ("experiment", "seed", "epochs", "learning_rate", "momentum",
                    "weight_decay", "dropout", "mixup_alpha", "batch_size", "train_size", "val_size", "split_seed"):
            # 任何被检查的配置不一致都拒绝续训，避免把两个不同实验接到一起。
            if state["config"][key] != config[key]:
                raise ValueError(f"Resume configuration mismatch: {key}")

        # 如果旧检查点保存了源代码指纹，则比较当前指纹；不一致时拒绝续训。
        if "source_sha256" in state["config"] and state["config"]["source_sha256"] != config["source_sha256"]:
            raise ValueError("Resume source code mismatch")
        # 恢复模型参数和缓冲区（例如 BatchNorm 运行统计量）。
        net.load_state_dict(state["model"])
        # 恢复优化器状态，包括 SGD 动量缓冲区和参数组中的学习率。
        optimizer.load_state_dict(state["optimizer"])
        # 恢复学习率调度器的进度，避免学习率从头开始变化。
        scheduler.load_state_dict(state["scheduler"])
        # 保存的是已完成轮数；例如值为 50，下一次循环会显示第 51 个 epoch。
        start_epoch = state["epoch"]
        # 恢复此前最佳验证准确率及其对应轮数。
        best_val_acc = state["best_val_acc"]
        best_epoch = state["best_epoch"]
        # 恢复前面所有已完成 epoch 的指标记录。
        history = state["history"]
        # 恢复 Python 随机数生成器状态，从之前的随机序列位置继续。
        random.setstate(state["random_state"])
        # 恢复 NumPy 随机数状态，例如 MixUp 采样的随机序列。
        np.random.set_state(state["numpy_state"])
        # 恢复 PyTorch CPU 随机数状态；状态张量需要在 CPU 上。
        torch.set_rng_state(state["torch_rng_state"].cpu())
        # 若当前使用 GPU 且旧检查点含 CUDA RNG 状态，则恢复所有 CUDA GPU 的随机状态。
        # 这里保存全局 RNG 状态，不代表独立 DataLoader generator 或 worker 状态也全部被恢复。
        if device.type == "cuda" and state["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all([
                s.cpu() for s in state["cuda_rng_state"]
            ])
        print(f"Resuming from completed epoch {start_epoch}/{args.epochs}")
        # 将截至当前已完成 epoch 的历史重新写入 CSV。
        save_history(history_path, history)
    else:
        # 新建正式实验时，若发现已有 checkpoint 或历史数据，则拒绝覆盖。
        if not args.smoke_test and (last_path.exists() or history_path.exists()):
            raise FileExistsError(
                f"Experiment {name} already has results. Use --resume or a different --experiment name."
            )
        # 对新实验，将配置写入 config.json；indent=2 使 JSON 便于人类阅读。
        with (result_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    # 打印本次实验的基本设置、数据规模与三种正则化参数，便于查看训练日志。
    print(f"Experiment: {name} | device: {device} | epochs: {total_epochs}")
    print(f"Train/Val/Test: {config['train_size']}/{config['val_size']}/{config['test_size']}")
    print(f"Weight decay: {args.weight_decay} | Dropout: {args.dropout} | MixUp alpha: {args.mixup_alpha}")

    # 冒烟测试只训练前 4 个 batch，正式训练则遍历整个训练 DataLoader。
    max_train_batches = 4 if args.smoke_test else None
    # 冒烟测试只评估前 2 个验证 batch，正式训练则使用完整验证 DataLoader。
    max_val_batches = 2 if args.smoke_test else None

    # ==================== 12. 主训练循环 ====================
    # 每个 epoch 的顺序：记录当前学习率 -> 训练 -> 验证 -> 调整学习率 -> 记录结果 -> 保存状态。
    # 循环索引从 0 开始，因此展示与保存的实际轮数为 epoch+1。
    for epoch in range(start_epoch, total_epochs):
        # 在训练之前读取第一个参数组的当前学习率，记录的是本轮真正使用的值。
        lr_now = optimizer.param_groups[0]["lr"]
        # 执行本轮训练（前向传播、损失计算、反向传播、参数更新）。
        # MixUp 通过 mixup_alpha 传入；Dropout 在模型内部启用；Weight Decay 由优化器处理。
        train_loss, train_acc = train_one_epoch(
            net, train_loader, criterion, optimizer, device, max_train_batches,
            mixup_alpha=args.mixup_alpha
        )
        # 使用本轮训练完成后的模型在验证集上评估，不更新权重。
        val_loss, val_acc = evaluate(
            net, val_loader, criterion, device, max_val_batches
        )
        # 更新学习率，为下一个 epoch 准备；不会重新计算当前轮已完成的结果。
        scheduler.step()

        # 把当前 epoch 的训练与验证指标组织成一个字典。
        row = {
            "epoch": epoch + 1,
            "lr": lr_now,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        # 将当前轮结果加入完整历史列表。
        history.append(row)
        # 输出当前轮的训练与验证结果，flush=True 使日志立即刷新。
        print(
            f"Epoch {epoch + 1:3d}/{total_epochs} | "
            f"lr {lr_now:.5f} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.2f}% | "
            f"val loss {val_loss:.4f}, acc {val_acc:.2f}%",
            flush=True,
        )

        # 仅按验证准确率判断是否得到新的最佳模型；相等时保留较早的最佳 epoch。
        # 注意：这里是选择最佳 checkpoint，并未实现 early stopping，训练仍继续至指定轮数。
        improved = val_acc > best_val_acc
        # 如果当前验证准确率严格高于历史最佳值，更新最佳记录或保存 best.pth。
        if improved:
            # 更新当前最佳验证准确率。
            best_val_acc = val_acc
            # 记录取得最佳验证准确率的实际 epoch 编号。
            best_epoch = epoch + 1

        # 构造本轮完整 checkpoint：包含模型、优化器、调度器、历史指标、配置以及随机状态。
        state = {
            # 记录已完成轮数，而不是从 0 开始的循环索引。
            "epoch": epoch + 1,  # Number of COMPLETED epochs
            # 保存模型参数与持久化缓冲区，不是整个模型类。
            "model": net.state_dict(),
            # 保存 SGD 优化器当前状态，用于恢复动量等信息。
            "optimizer": optimizer.state_dict(),
            # 保存调度器状态；此时 scheduler.step() 已执行，学习率对应下一轮。
            "scheduler": scheduler.state_dict(),
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
            "history": history,
            "config": config,
            # 保存 Python、NumPy、PyTorch CPU 和（可用时）CUDA 的当前全局随机数状态。
            "random_state": random.getstate(),
            "numpy_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }
        # 如果当前验证准确率严格高于历史最佳值，更新最佳记录或保存 best.pth。
        if improved:
            # 仅在验证准确率提升时保存新的 best.pth。
            save_checkpoint(best_path, state)
        # 每个 epoch 都更新 last.pth，保证可以从最近保存的完整轮数继续。
        save_checkpoint(last_path, state)
        # 将截至当前已完成 epoch 的历史重新写入 CSV。
        save_history(history_path, history)
        # 每 10 轮及最后一轮更新图像，减少逐轮绘图的额外开销。
        if (epoch + 1) % 10 == 0 or epoch + 1 == total_epochs:
            # 根据当前完整历史生成并覆盖 Loss 和 Accuracy 曲线。
            save_curves(result_dir, history, args.mixup_alpha)

    # 冒烟测试使用单独的名称前缀或提前返回，不与正式训练结果混用。
    if args.smoke_test:
        # 若冒烟测试运行到这里，说明这一短流程已执行完成；不代表正式实验效果正确。
        print(f"SMOKE TEST PASSED. Results saved under {result_dir}.")
        return

    # Save validation results separately; do not use the test set to choose hyperparameters.
    # ==================== 13. 保存最佳验证结果 ====================
    # 保存最佳 epoch 的验证准确率和同一个 epoch 的验证损失。
    # 注意：best_val_loss 是准确率最高的 epoch 的 loss，不一定是全程最低验证损失。
    # history 下标从 0 开始，因此用 best_epoch-1 取对应记录。
    with (result_dir / "final_validation.json").open("w", encoding="utf-8") as f:
        json.dump({"best_epoch": best_epoch, "best_val_acc": best_val_acc,
                   "best_val_loss": history[best_epoch - 1]["val_loss"]}, f, indent=2)
    # 如果当前仅进行超参数选择，则报告验证结果并退出，不访问测试集进行评估。
    if args.validation_only:
        print(f"Completed. Best validation: {best_val_acc:.2f}% at epoch {best_epoch}.")
        print("Official test evaluation deferred.")
        return

    # Test ONLY ONCE after training, using the checkpoint chosen by validation accuracy.
    # ==================== 14. 最终测试 ====================
    # 加载按验证准确率选出的 best.pth，而不是最后一轮 last.pth。
    # 该分支在非冒烟测试、非 validation-only 的运行结束时执行一次正式测试评估。
    best = torch.load(best_path, map_location=device, weights_only=False)
    # 将模型参数恢复到最佳验证 epoch 对应的状态；此处不需要恢复优化器。
    net.load_state_dict(best["model"])
    # 使用官方测试 DataLoader 执行前向评估，得到普通交叉熵与准确率。
    # 测试集结果不参与本脚本的最佳 checkpoint 选择，也不用于反向传播。
    test_loss, test_acc = evaluate(net, test_loader, criterion, device)
    # 汇总最佳验证轮数、最佳验证准确率及测试集 loss/accuracy。
    # 本脚本未计算 ECE、NLL 命名指标或 Brier Score；额外可靠性评估需要其他评估模块。
    final_metrics = {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
    }
    # 将正式测试结果写入 final_test.json，便于之后跨随机种子汇总。
    with (result_dir / "final_test.json").open("w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"Completed. Best validation: {best_val_acc:.2f}% at epoch {best_epoch}.")
    print(f"Final test accuracy: {test_acc:.2f}% | test loss: {test_loss:.4f}")
    print(f"Results: {result_dir}\nCheckpoints: {checkpoint_dir}")


# ==================== 15. 程序入口 ====================
# 只有直接执行该文件（例如 python src/train.py）时才调用 main()；
# 若其他模块 import 本文件，则只加载定义，不自动开始训练。
if __name__ == "__main__":
    main()