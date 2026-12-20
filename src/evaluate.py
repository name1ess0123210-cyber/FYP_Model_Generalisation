# 本文件用于对已经训练完成的 CIFAR-10 模型进行补充评估。
# 使用固定的数据划分和不含随机数据增强的评估数据，不重新训练模型。
# 主要流程：加载 best.pth → 前向推理 → 计算指标 → 绘图 → 一致性检查 → 保存结果。
"""Evaluate saved CIFAR-10 checkpoints with fixed, unaugmented data."""
# argparse：解析命令行参数，例如指定实验名称、设备和 ECE 的区间数量。
import argparse
# csv：将置信度分箱统计结果写入 CSV 文件。
import csv
# hashlib：计算文件的 SHA-256 哈希值，用于记录实验文件的身份。
import hashlib
# json：读取训练配置、历史测试结果，以及保存新的评估报告。
import json
# os：用于修改程序当前的工作目录。
import os
# Path：使用路径对象管理文件和目录，可使用 / 拼接路径。
from pathlib import Path
# re：使用正则表达式检查实验名称是否合法。
import re
# shutil：用于递归删除评估过程中产生的临时目录。
import shutil
# tempfile：用于创建具有唯一名称的临时目录。
import tempfile

# NumPy：处理模型输出、真实标签和概率数组，并保存预测结果。
import numpy as np
# PyTorch：负责加载 checkpoint、构建模型及执行前向传播。
import torch
# DataLoader 按批次提供数据；Subset 根据指定索引从原数据集中选择样本。
from torch.utils.data import DataLoader, Subset

# 从项目的 metrics.py 导入指标计算函数；本文件调用它，而不是直接实现各项指标公式。
from metrics import classification_metrics

# 获取当前 Python 文件所在目录的上一级目录，即项目根目录（假设此文件位于 src/ 中）。
ROOT = Path(__file__).resolve().parent.parent
# CIFAR-10 的十个类别，排列顺序与模型输出类别索引对应；后续也用于绘制混淆矩阵。
CLASSES = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']


# ==========================================================
# 1. 计算文件哈希值（SHA-256）
# ==========================================================
# 输入文件路径，返回该文件内容的 SHA-256 十六进制摘要。
# 用于记录 checkpoint 和评估源代码的版本指纹，方便后续追溯实验。
def sha256(path):
    # 创建 SHA-256 哈希计算对象，初始状态尚未包含文件内容。
    h = hashlib.sha256()
    # 以二进制只读模式打开文件，避免对文件内容进行文本解码。
    with path.open('rb') as f:
        # 每次读取 1024 × 1024 字节（1 MiB）。
        # iter(函数, b'') 会反复调用读取函数，直到返回空字节串（文件末尾）。
        # 分块读取可避免将大型 checkpoint 一次性加载到内存中。
        for chunk in iter(lambda: f.read(1024*1024), b''):
            # 将当前数据块累加到哈希计算状态中；不修改原文件。
            h.update(chunk)
    # 返回最终的十六进制摘要字符串（64 个十六进制字符）。
    return h.hexdigest()


# ==========================================================
# 2. 保存 JSON 文件
# ==========================================================
# 将 Python 对象序列化为 JSON 格式并写入指定路径。
def write_json(path, data):
    # indent=2：使用两个空格缩进，便于人工阅读。
    # allow_nan=False：禁止输出 NaN、Infinity 等非标准 JSON 数值，遇到这些值时会报错。
    # 在末尾添加换行符，并采用 UTF-8 编码。
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')


# ==========================================================
# 3. 构建评估所需的 DataLoader
# ==========================================================
# batch_size：每个批次的样本数量。
# workers：DataLoader 用于数据加载的子进程数。
# device：执行推理的设备（CPU 或 CUDA GPU）。
# 目标：复用原训练的数据划分，并采用不含随机增强的评估数据。
def make_loaders(batch_size, workers, device):
    # Reuse precisely the original split indices and the original evaluation transform.
    # val_dataset is the full official training dataset WITHOUT augmentation.
    # 从 dataset.py 导入原有的训练子集、验证子集、评估用完整训练数据集和官方测试集。
    # 这里的 val_dataset 是用于评估的完整官方训练数据集，不只是 5,000 张验证图片。
    from dataset import train_subset, val_subset, val_dataset, test_dataset
    # 获取原训练集在完整官方训练集中的样本索引，并转换为普通列表。
    train_ids = list(train_subset.indices)
    # 获取原验证集的样本索引。
    val_ids = list(val_subset.indices)
    # 确认训练集、验证集、测试集的样本数分别为 45,000、5,000 和 10,000。
    if (len(train_ids), len(val_ids), len(test_dataset)) != (45000, 5000, 10000):
        raise ValueError('Unexpected dataset size')
    # 使用集合检查训练集与验证集是否互不重叠且合计具有 50,000 个不同索引。
    # | 表示并集，& 表示交集；非空交集意味着某些样本同时出现在两个集合中。
    if len(set(train_ids) | set(val_ids)) != 50000 or set(train_ids) & set(val_ids):
        raise ValueError('Training/validation split is not a disjoint partition')
    # 使用一个独立的 PyTorch 随机数生成器并固定 seed=42，
    # 重新生成 0 至 49,999 的随机排列；不会依赖当前的全局随机数状态。
    expected = torch.randperm(50000, generator=torch.Generator().manual_seed(42)).tolist()
    # 原始划分使用排列的前 45,000 个索引作为训练集，剩余 5,000 个作为验证集。
    # 这里要求索引及其顺序完全一致，不仅是样本数量相同。
    if train_ids != expected[:45000] or val_ids != expected[45000:]:
        raise ValueError('Dataset indices do not match original split seed 42')
    # 检查完整评估用训练数据集与测试集的类别名称及顺序，防止类别映射错误。
    if list(val_dataset.classes) != CLASSES or list(test_dataset.classes) != CLASSES:
        raise ValueError('Unexpected class mapping')
    # 构建三个待评估的数据集，并保留各自对应的原始样本索引。
    # train：从无随机增强的 val_dataset 中按训练索引重新取样，而非直接使用可能有增强的 train_subset。
    # val：直接使用原验证子集及其索引。
    # test：使用完整官方测试集，索引为 0 到 len(test_dataset)-1。
    splits = {'train': (Subset(val_dataset, train_ids), train_ids),
              'val': (val_subset, val_ids),
              'test': (test_dataset, list(range(len(test_dataset))))}
    # 字典推导式：为每个数据集创建 (DataLoader, 样本索引列表)。
    # shuffle=False：按固定顺序加载，保证预测与保存的样本索引对齐。
    # num_workers：指定数据加载子进程数（0 表示主进程加载）。
    # pin_memory：CUDA 情况下启用页锁定内存，有助于 CPU 到 GPU 的数据传输。
    # 没有指定 drop_last，因此默认保留最后一个不足 batch_size 的批次。
    return {name: (DataLoader(ds, batch_size=batch_size, shuffle=False,
                              num_workers=workers, pin_memory=device.type=='cuda'), ids)
            for name, (ds, ids) in splits.items()}


# ==========================================================
# 4. 模型推理（Inference）
# ==========================================================
# 装饰器 @torch.inference_mode() 关闭自动求导相关工作，减少推理的内存和计算开销。
# 它不等于 model.eval()，两者分别控制自动求导和模型层的训练/评估行为。
@torch.inference_mode()
# model：已加载参数的模型；loader：待评估数据；device：运行设备。
# max_batches：最多处理多少个批次，None 表示完整遍历数据集。
def infer(model, loader, device, max_batches=None):
    # 切换到评估模式：标准 Dropout 停止随机丢弃，Batch Normalisation 使用已保存的运行统计量。
    # 这一步不改变模型权重，也不会开始训练。
    model.eval()
    # 分别建立列表，用于存储每个批次的原始模型输出（logits）和真实标签。
    logits, labels = [], []
    # enumerate 同时返回批次编号 i，以及该批次的输入图片 x 和标签 y。
    for i, (x, y) in enumerate(loader):
        # 如果设置了批次数量上限且已经达到上限，则停止推理；用于 smoke test。
        if max_batches is not None and i >= max_batches:
            break
        # 将图片移动到指定设备并进行模型前向传播。
        # non_blocking=True 请求尽可能使用非阻塞的数据传输（实际效果取决于设备和内存）。
        # 将输出移回 CPU，再转换成 NumPy 数组并存入列表。
        # logits 是 Softmax 之前的原始类别分数，并不是概率；CIFAR-10 通常每张图片有 10 个分数。
        logits.append(model(x.to(device, non_blocking=True)).cpu().numpy())
        # 真实标签无需参与模型前向计算；将其转成 CPU 上的 NumPy 数组并保存。
        labels.append(y.cpu().numpy())
    # 沿样本维度拼接所有批次，返回整个已处理数据集的 logits 和 labels。
    return np.concatenate(logits), np.concatenate(labels)


# ==========================================================
# 5. 绘制评估图表（Confusion Matrix / Reliability Diagram）
# ==========================================================
# folder：图片保存目录；split：train、val 或 test。
# metrics：已计算的指标字典；bins：置信度分箱统计列表。
def plot_results(folder, split, metrics, bins):
    # 在函数内部导入 Matplotlib，使绘图依赖在实际绘图时使用。
    import matplotlib
    # 选择非交互式 Agg 后端：可在没有图形界面的云端服务器上保存 PNG 图片。
    matplotlib.use('Agg')
    # 导入 Matplotlib 的绘图接口。
    import matplotlib.pyplot as plt
    # 从评估指标中提取混淆矩阵，并转换为 NumPy 数组。
    cm = np.asarray(metrics['confusion_matrix'])
    # 创建图像 fig 和坐标轴 ax，图像尺寸为 8 × 7 英寸。
    fig, ax = plt.subplots(figsize=(8,7))
    # 用蓝色渐变显示混淆矩阵，颜色深浅对应矩阵数值大小。
    img = ax.imshow(cm, cmap='Blues')
    # 添加颜色刻度条，以便阅读颜色对应的数值。
    fig.colorbar(img, ax=ax)
    # 设置横纵坐标及类别名称；横轴为预测标签，纵轴为真实标签。
    # 10 × 10 的矩阵中，对角线为正确预测，非对角线为错误分类的组合。
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel='Predicted label', ylabel='True label', title=f'{split}: confusion matrix')
    # 将横轴类别名称旋转 45 度，并右对齐，避免标签相互重叠。
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    # 遍历混淆矩阵的每一行（真实类别）和每一列（预测类别）。
    for i in range(10):
        for j in range(10):
            # 在单元格中心标注样本数量；较深的单元格用白字，较浅的用黑字。
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,
                    color='white' if cm[i,j] > cm.max()/2 else 'black')
    # 调整布局、以 160 DPI 保存混淆矩阵 PNG，随后关闭图像以释放绘图资源。
    fig.tight_layout(); fig.savefig(folder/f'{split}_confusion_matrix.png',dpi=160); plt.close(fig)
    # 只保留包含至少一个样本的置信度区间。
    # 空区间没有可供解释的准确率或平均置信度，因此不绘制。
    populated = [b for b in bins if b['count']]
    # 创建 6 × 6 英寸的可靠性图。
    fig, ax = plt.subplots(figsize=(6,6))
    # 绘制 y=x 的理想校准参考线：模型的平均置信度等于实际准确率。
    ax.plot([0,1],[0,1],'--',color='gray',label='Perfect calibration')
    # 柱状图：横坐标为每个分箱的区间中点，纵坐标为该分箱内实际准确率。
    # 柱宽设为 0.9 / 分箱总数，alpha=.45 表示透明度。
    # 注意：柱子的横坐标是区间中点，并不是该区间实际的平均置信度。
    ax.bar([(b['lower']+b['upper'])/2 for b in populated],
           [b['accuracy'] for b in populated], width=0.9/len(bins), alpha=.45,
           label='Bin accuracy')
    # 散点图：横坐标为区间内样本的平均预测置信度，纵坐标为区间实际准确率。
    # 点位于对角线下方通常说明过度自信，上方通常说明置信度不足。
    ax.scatter([b['confidence'] for b in populated],[b['accuracy'] for b in populated],
               s=22,label='Mean confidence / accuracy')
    # 坐标轴限制在 0 至 1；标题显示当前数据集名称和保留四位小数的 ECE。
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Confidence',ylabel='Accuracy',
           title=f'{split}: reliability (ECE={metrics["ece"]:.4f})')
    # 添加图例、调整布局、保存可靠性图 PNG，然后关闭图像。
    ax.legend(); fig.tight_layout(); fig.savefig(folder/f'{split}_reliability.png',dpi=160); plt.close(fig)


# ==========================================================
# 6. 评估单个已完成的训练实验（核心函数）
# ==========================================================
# name：实验名称，例如 B0_seed42 或 D1_seed42。
# loaders：三个数据集的 DataLoader 及样本索引。
# device：推理设备；n_bins：ECE 分箱数。
# smoke：是否仅进行少量数据的冒烟测试。
# validation_only：是否只评估训练集和验证集。
# results_dir / checkpoints_dir：实验结果和模型 checkpoint 的父目录。
def evaluate_run(name, loaders, device, n_bins, smoke, validation_only,
                 results_dir, checkpoints_dir):
    # 导入项目中定义的 ResNet18 模型结构。
    from models.resnet import ResNet18
    # 定位当前实验的结果文件夹，例如 results/B0_seed42。
    result = results_dir / name
    # 定位当前实验保存的最佳 checkpoint，而非最后一轮的 last.pth。
    checkpoint = checkpoints_dir / name / 'best.pth'
    # 读取原训练生成的 config.json，并将 JSON 内容转换为 Python 字典。
    config = json.loads((result/'config.json').read_text(encoding='utf-8'))
    # Only load checkpoints from your own training runs: these contain Python RNG objects.
    # 在 CPU 上加载 checkpoint，随后再将模型移动到目标设备。
    # weights_only=False 允许反序列化完整 checkpoint（包括 Python 随机数状态等对象）。
    # 这可能执行反序列化对象携带的代码，因此只应加载自己生成或完全可信的文件。
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    # 比较 checkpoint 内保存的实验配置与独立的 config.json，避免加载错误的模型文件。
    if state['config'] != config:
        raise ValueError(f'{name}: checkpoint config differs from config.json')
    # 进一步检查原训练是否符合本评估脚本所要求的正式 CIFAR-10 实验配置：
    # - 文件夹名称与 experiment、seed 一致；原训练不是 smoke test；
    # - 数据集为 CIFAR-10，划分种子为 42；
    # - 模型架构名称与指定的 CIFAR 版 ResNet18 一致；
    # - 原训练设置为 200 个 epoch、batch size 为 128；
    # - 三个数据集的样本数为 45,000 / 5,000 / 10,000。
    # 任意条件不满足便拒绝评估；不是修改原训练参数。
    if (name != f"{config['experiment']}_seed{config['seed']}" or config['smoke_test']
            or config['dataset'] != 'CIFAR-10' or config['split_seed'] != 42
            or config['architecture'] != 'ResNet18 (kuangliu/pytorch-cifar)'
            or config['epochs'] != 200 or config['batch_size'] != 128
            or [config[k] for k in ('train_size','val_size','test_size')] != [45000,5000,10000]):
        raise ValueError(f'{name}: incompatible training configuration')
    # 确认 checkpoint 记录的当前 epoch 等于记录的 best_epoch，且位于有效训练轮数范围。
    if state['epoch'] != state['best_epoch'] or not 1 <= state['epoch'] <= config['epochs']:
        raise ValueError(f'{name}: checkpoint is not the recorded best epoch')
    # 从训练配置读取 Dropout 概率并转换为浮点数。
    p = float(config['dropout'])
    # Baseline ResNet18 has no dropout argument; updated version does.
    # 根据训练配置重新构建模型：p 非零时传入 dropout 参数；p 为 0 时不传入。
    # 这样兼容没有 dropout 参数的旧版 Baseline ResNet18 与支持该参数的新版。
    # Weight Decay 属于训练时优化策略，MixUp 属于训练时数据/标签混合策略，
    # 本处不需要重新应用这两种方法；其训练影响已反映在保存的模型参数中。
    model = ResNet18(dropout=p) if p else ResNet18()
    # 将 checkpoint 中的模型状态加载到新建模型，strict=True 要求状态字典的键严格匹配（形状也必须兼容）。
    model.load_state_dict(state['model'], strict=True)
    # 将模型移至指定设备，并进入评估模式，关闭标准 Dropout 的随机丢弃行为。
    model.to(device).eval()
    # 提取原训练所记录的最佳 epoch 和对应验证准确率（百分数）。
    best_epoch = state['best_epoch']; best_val = state['best_val_acc']
    # 删除完整 checkpoint 字典的引用；模型已加载其所需的状态，不需要继续持有其他 checkpoint 内容。
    del state
    # 根据评估模式选择输出目录：仅验证模式为 evaluation_validation，完整评估为 evaluation。
    destination = result / ('evaluation_validation' if validation_only else 'evaluation')
    # 正式评估时若目标目录已存在则拒绝覆盖；smoke test 不会保存正式结果，因此不受此限制。
    if not smoke and destination.exists():
        raise FileExistsError(f'{destination} already exists; preserve or rename it before rerunning')
    # validation_only=True 时只使用 train 和 val，避免访问测试集进行模型选择；否则评估三种数据集。
    splits = ['train','val'] if validation_only else ['train','val','test']
    # 创建报告字典，记录运行名称、配置、最佳 epoch、最佳验证准确率、
    # checkpoint 哈希值、ECE 分箱数量和类别名称，以便追踪数据来源。
    report = {'run':name,'config':config,'best_epoch':best_epoch,'best_val_acc_pct':best_val,
              'checkpoint_sha256':sha256(checkpoint),'n_bins':n_bins,'classes':CLASSES,
              # 记录指标单位与 Brier Score 的约定：准确率为百分数，ECE 为 0–1 比例，Brier 为各类别平方误差之和再按样本取均值。
              'accuracy_unit':'percent','ece_unit':'fraction','brier_definition':'mean sum across classes',
              # 记录 PyTorch 版本以及实际使用的设备。
              'torch_version':torch.__version__,'device':str(device),
              # 若使用 CUDA，记录编号 0 的 GPU 名称；CPU 模式下保存 None。
              'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,
              # 计算本次评估涉及的四个源代码文件的 SHA-256：
              # evaluate.py、metrics.py、dataset.py、models/resnet.py。
              # 以相对于项目根目录的路径为键，便于追溯这次评估使用的代码内容。
              'evaluation_source_sha256': {str(p.relative_to(ROOT)):sha256(p) for p in
                   [ROOT/'src'/f for f in ('evaluate.py','metrics.py','dataset.py','models/resnet.py')]},
              # 预留 splits 字典，之后填入各个数据集的评估指标。
              'splits':{}}
    # 正式评估先创建临时目录，所有中间结果先写入其中；冒烟测试不创建目录。
    # 使用临时目录可以避免评估中断时留下看似完整的正式结果目录。
    tmp = None if smoke else Path(tempfile.mkdtemp(prefix='.evaluation_tmp_',dir=result))
    # try/finally：不论评估成功还是发生异常，都执行最后的临时目录清理逻辑。
    try:
        # 依次评估当前模式要求的数据集（训练集、验证集，以及可选的测试集）。
        for split in splits:
            # 从 loaders 字典取出当前数据集的 DataLoader 和原始样本索引。
            loader, ids = loaders[split]
            # 执行前向推理；smoke test 每个数据集最多处理两个 batch，正式模式处理全部样本。
            logits, labels = infer(model, loader, device, 2 if smoke else None)
            # 正式模式下检查推理获得的标签数量是否等于预期样本数；数量不符立即报错。
            if not smoke and len(labels) != len(ids):
                raise RuntimeError(f'{split}: incomplete inference')
            # 调用 metrics.py 中的 classification_metrics 函数。
            # m：评估指标字典（如 Accuracy、NLL、ECE、Brier Score 等）。
            # probs：每张图片的预测类别概率。
            # bins：各置信度区间的统计数据。
            # 此函数具体如何计算指标，需要结合 metrics.py 的实现理解。
            m, probs, bins = classification_metrics(logits, labels, n_bins)
            # 在终端打印实验名称、数据集名称、样本数和四项核心指标；flush=True 立即刷新输出，便于观察云端运行日志。
            print(f'{name} {split}: n={len(labels)} acc={m["accuracy_pct"]:.4f}% NLL={m["nll"]:.6f} ECE={m["ece"]:.6f} Brier={m["brier"]:.6f}',flush=True)
            # 将当前数据集的指标字典存入最终报告。
            report['splits'][split] = m
            # 只有创建了临时目录的正式评估才会保存预测数组、分箱表及图像。
            if tmp is not None:
                # 将 logits、真实标签、预测概率、原始样本索引保存为压缩 NumPy 文件（.npz）。
                # 这些数据可供未来重新计算指标或重新绘制图表，无需再次执行模型推理。
                np.savez_compressed(tmp/f'{split}_predictions.npz', logits=logits, labels=labels,
                                    probabilities=probs, sample_indices=np.asarray(ids))
                # 创建对应数据集的 calibration_bins.csv，用 UTF-8 编码，newline='' 避免额外空行。
                with (tmp/f'{split}_calibration_bins.csv').open('w',newline='',encoding='utf-8') as f:
                    # 使用第一个分箱字典的键作为 CSV 列名，写入表头和全部分箱统计数据。
                    writer=csv.DictWriter(f,fieldnames=list(bins[0])); writer.writeheader(); writer.writerows(bins)
                # 调用 plot_results()，生成该数据集的混淆矩阵和可靠性图。
                plot_results(tmp,split,m,bins)
        # 如果是冒烟测试，打印通过提示后直接返回，不保存正式指标、不执行后续一致性检查。
        if smoke:
            print(f'SMOKE TEST PASSED: {name} (partial data, no results saved)',flush=True)
            return
        # Compare with the original validation and, if available, final test result.
        # 比较重新评估得到的验证准确率与原训练记录的最佳验证准确率。
        # 两者相减后的单位为百分点（percentage points, pp），而非相对百分比变化。
        checks = {'val_accuracy_delta_pp': report['splits']['val']['accuracy_pct'] - best_val}
        # 如果验证准确率绝对差值超过 0.05 个百分点，则报错，防止保存不一致的评估结果。
        if abs(checks['val_accuracy_delta_pp']) > 0.05:
            raise RuntimeError(f'{name}: validation accuracy mismatch: {checks}')
        # 只有进行了测试集评估时，才计算泛化差距并尝试与原始测试结果比较。
        if 'test' in splits:
            # Generalisation Gap = 当前最佳模型的训练集准确率 - 测试集准确率，单位为 pp。
            # 此处使用不含随机增强的评估训练集准确率，而不是训练过程中日志记录的准确率。
            report['generalisation_gap_pp'] = report['splits']['train']['accuracy_pct'] - report['splits']['test']['accuracy_pct']
            # 定位原训练结束后可能保存的 final_test.json 文件。
            original = result/'final_test.json'
            # 如果原始测试结果存在，则额外检查重新评估的结果是否与其一致。
            if original.exists():
                # 读取原训练的测试报告。
                old = json.loads(original.read_text(encoding='utf-8'))
                # 检查原测试所使用的最佳 epoch 是否与此次评估所使用的 checkpoint 一致。
                if old['best_epoch'] != best_epoch:
                    raise RuntimeError(f'{name}: original test checkpoint mismatch')
                # 记录重新评估与原测试结果之间的准确率差值（pp）和 NLL 差值；这里将原 test_loss 作为对照。
                checks.update(test_accuracy_delta_pp=report['splits']['test']['accuracy_pct']-old['test_acc'],
                              test_nll_delta=report['splits']['test']['nll']-old['test_loss'])
                # 若测试准确率差值超过 0.05 pp，或 NLL 差值超过 0.005，则拒绝保存本次评估。
                # 这两个数值是代码设定的一致性容差，并非显著性检验阈值。
                if abs(checks['test_accuracy_delta_pp']) > 0.05 or abs(checks['test_nll_delta']) > .005:
                    raise RuntimeError(f'{name}: original test result mismatch: {checks}')
        # 将一致性检查的数值记录到最终报告，便于后续审查。
        report['consistency_checks'] = checks
        # 将完整报告写入临时目录中的 metrics.json。
        write_json(tmp/'metrics.json',report)
        # 所有检查通过后，将临时目录重命名为正式输出目录，使正式目录只在评估完成后出现。
        tmp.rename(destination)
        # 打印正式评估结果的保存路径。
        print(f'Saved {destination}',flush=True)
    # 无论正常结束、提前 return 或出现异常，都会进入 finally 清理部分。
    finally:
        # 如果临时目录曾被创建且仍然存在（例如评估中途报错），则递归删除它。
        if tmp is not None and tmp.exists():
            shutil.rmtree(tmp)


# ==========================================================
# 7. 命令行入口与总体调度（Main）
# ==========================================================
# 解析运行参数，设置评估环境，构建固定数据集，然后逐一评估指定的实验。
def main():
    # 建立命令行解析器，使用文件开头的 docstring（__doc__）作为帮助说明。
    parser=argparse.ArgumentParser(description=__doc__)
    # --runs：接受一个或多个实验名称；默认评估 Baseline 的 seed42、43、44 三组。
    parser.add_argument('--runs', nargs='+', default=['B0_seed42','B0_seed43','B0_seed44'])
    # --device：选择 cuda 或 cpu，默认使用 CUDA GPU。
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    # --workers：DataLoader 子进程数量，默认 2。
    parser.add_argument('--workers', type=int, default=2)
    # --bins：置信度分箱数量，默认 15，用于 ECE 与可靠性图。
    parser.add_argument('--bins', type=int, default=15)
    # --smoke-test：出现该参数时为 True；每个数据集最多推理两个 batch，且不保存正式结果。
    parser.add_argument('--smoke-test', action='store_true')
    # --validation-only：出现该参数时为 True；仅评估训练集与验证集。
    parser.add_argument('--validation-only', action='store_true')
    # --results-dir：指定实验结果目录，默认项目根目录下的 results。
    parser.add_argument('--results-dir', type=Path, default=ROOT/'results',
                        help='Parent of run result folders; relative to project root')
    # --checkpoints-dir：指定 checkpoint 目录，默认项目根目录下的 checkpoints。
    parser.add_argument('--checkpoints-dir', type=Path, default=ROOT/'checkpoints',
                        help='Parent of run checkpoint folders; relative to project root')
    # 解析命令行参数，并保存到 args 对象。
    args=parser.parse_args()
    # 参数合法性检查：workers 不得为负；bins 至少为 1；
    # 实验名称仅允许英文字母、数字、下划线和连字符。
    if args.workers < 0 or args.bins < 1 or any(not re.fullmatch(r'[A-Za-z0-9_-]+',r) for r in args.runs):
        parser.error('Invalid workers, bins or run names')
    # 将当前工作目录切换到项目根目录，保证后续相对路径的解析基准统一。
    os.chdir(ROOT)
    # 将实验结果目录转换为绝对路径。
    results_dir = args.results_dir.resolve()
    # 将 checkpoint 目录转换为绝对路径。
    checkpoints_dir = args.checkpoints_dir.resolve()
    # 如果用户要求使用 CUDA 但当前环境不支持 CUDA，则直接报错，不自动改为 CPU。
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    # 根据命令行选项创建 PyTorch 设备对象。
    device=torch.device(args.device)
    # 设置 PyTorch 全局随机种子为 42，帮助提高评估过程的可复现性。
    # 这不会改变已经保存的 seed42、43、44 模型的训练结果。
    torch.manual_seed(42)
    # 要求 cuDNN 在适用的操作上优先使用确定性算法，减少重复推理中的随机差异。
    torch.backends.cudnn.deterministic=True
    # 关闭 cuDNN benchmark 自动算法选择；与上面的设置共同提高可复现性，但并不保证所有操作或平台完全一致。
    torch.backends.cudnn.benchmark=False
    # 调用 make_loaders()，以 batch size 128 构建一套固定的数据加载器，供所有实验复用。
    loaders=make_loaders(128,args.workers,device)
    # 按命令行指定的顺序遍历实验名称，每个实验加载自己的最佳 checkpoint 进行评估。
    for name in args.runs:
        evaluate_run(name,loaders,device,args.bins,args.smoke_test,args.validation_only,
                     results_dir,checkpoints_dir)


# ==========================================================
# 8. 程序入口（Entry Point）
# ==========================================================
# 直接运行 evaluate.py 时调用 main()；被其他模块 import 时不会自动执行评估。
if __name__=='__main__':
    main()