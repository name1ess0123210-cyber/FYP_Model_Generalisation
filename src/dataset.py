import torch
from torch.utils.data import random_split   # 将一个数据集随机划分成多个互不重叠的子集
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.utils.data import Subset

# PyTorch 提供了一个专门用于计算机视觉的库：torchvision
# 其中的 datasets.CIFAR10 可以帮助我们自动下载和读取 CIFAR-10 数据集

# Training Set 的数据预处理
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010)
    ),
])

# Validation Set 和 Test Set 的数据预处理
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010)
    ),
])
'''
例如，一张 CIFAR-10 图片的尺寸为 32×32，包含 RGB 三个颜色通道。
转换后：torch.Size([3, 32, 32])
其中 3 表示 RGB 三个通道，32×32 表示图像尺寸。
同时，ToTensor() 会将常见的 8-bit RGB 图像像素值从 0–255 缩放到 0~1

Tensor（张量）可以简单理解为多维数组
0D	    标量  	    5
1D	    一维数组	    [1, 2, 3]
2D	    二维数组	    [[1, 2], [3, 4]]
3D	    三维数组	    一张 RGB 图片
4D	    四维数组	    一批 RGB 图片

为什么图片是三维 Tensor？
因为 CIFAR-10 的每张图片有：
- 3 个颜色通道：Red、Green、Blue
- 高度：32 像素
- 宽度：32 像素
print(image.shape) -> torch.Size([3, 32, 32])
这里的三个数字分别表示：[Channels（颜色通道）, Height, Width]
Tensor 中存储的是什么？:每个像素的数值
image[0] → 红色通道：32×32 个浮点数
image[1] → 绿色通道：32×32 个浮点数
image[2] → 蓝色通道：32×32 个浮点数
'''

# Load CIFAR-10 training dataset
train_dataset = datasets.CIFAR10(   # datasets.CIFAR10 负责读取 CIFAR-10 数据集
    root="./data",                  # 数据集存储位置
    train=True,                     # 加载官方训练集（50,000 张）
    download=True,                  # 如果数据集不存在，则自动下载
    transform=transform_train             # 对图像应用预处理操作
)

print("Number of training images:", len(train_dataset)) # 50000

# 加载同一份 CIFAR-10 官方训练数据，但使用验证集预处理
val_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=False,
    transform=transform_test
)

# Split CIFAR-10(official Training Set) into training and validation sets
train_subset, val_subset = random_split(
    train_dataset,
    [45000, 5000],                                  # Training Set(45000) + Validation Set(5000)
    generator=torch.Generator().manual_seed(42)     # 创建了一个使用固定随机种子 42 的随机数生成器
)

val_subset = Subset(val_dataset, val_subset.indices)

print("Training samples:", len(train_subset))
print("Validation samples:", len(val_subset))

# Load CIFAR-10 official test dataset
test_dataset = datasets.CIFAR10(
    root="./data",
    train=False,                                    # train=True： 读取官方的 50,000 张训练图片
                                                    # train=False：读取官方的 10,000 张测试图片
    download=True,
    transform=transform_test                             # 对图像应用预处理操作
)

print("Test samples:", len(test_dataset))

# Create DataLoader for training

# train_loader = DataLoader(
#   train_subset,                                   # 告诉 DataLoader 从哪个数据集读取图片
#   batch_size=128,                                 # 每个 Batch 最多包含 128 张图片
#   shuffle=True                                    # 每次开始遍历 DataLoader 时，随机打乱样本的读取顺序
# )
'''
num_workers=2：使用两个工作进程加载数据，可能减少 GPU 等待数据的时间。
pin_memory=True：有助于提高 CPU 到 CUDA GPU 的数据传输效率。
这不是必须修改的错误，但你租用 GPU 是按时间计费的(考虑到你使用 RTX 3080 Ti)，
所以值得尝试。实际是否提速需要观察。
'''
train_loader = DataLoader(
    train_subset,
    batch_size=128,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

print("Training batches:", len(train_loader))

'''
为什么训练集要使用 shuffle=True？
因为我们不希望模型总是按照相同的顺序看到训练图片。随机打乱样本顺序通常有利于随机梯度优化。
而 Validation Set 和 Test Set 通常使用 shuffle=False，因为评估时不需要随机打乱顺序。

为什么随机打乱有利于训练？
神经网络训练时，通常会经历以下过程：
1. 读取一个 Batch。
2. 计算预测结果和 Loss。
3. 根据 Loss 计算梯度。
4. 更新模型参数。
5. 读取下一个 Batch，继续训练。
因此，模型参数是在训练过程中不断变化的。
假设训练数据按照类别排列，前面全部是猫，后面全部是狗。
如果不打乱，模型可能连续很多个 Batch 都在学习猫的特征，随后又连续很多个 Batch 都在学习狗的特征。
这样，相邻 Batch 的梯度可能具有较强的相关性，模型参数的更新方向也容易受到数据排列顺序的影响。
而使用 shuffle=True：
- 不同类别的图片更可能混合在同一个 Batch 中。
- 每个 Batch 通常更接近整个训练集的分布。
- 有助于减少固定样本顺序造成的优化偏差，让训练过程更稳定。
当然，shuffle=True 并不保证每个 Batch 都包含相同比例的类别，也不保证一定提高最终准确率，但它是使用随机梯度优化训练图像分类模型时的常见做法。

为什么 Validation 和 Test 不需要 shuffle？
因为 Validation 和 Test 阶段不更新模型参数。
'''

# Validation DataLoader
val_loader = DataLoader(
    val_subset,
    batch_size=128,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

print("Validation batches:", len(val_loader))

# Test DataLoader
test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

print("Test batches:", len(test_loader))

if __name__ == "__main__":
    image, label = train_dataset[0]  # 表示取出数据集中的第一张图片及其标签
    # image：图像 Tensor
    # label：对应的类别编号，范围为 0–9
    print("Image shape:", image.shape)
    print("Label:", label)

    # Get the first batch from the training DataLoader
    images, labels = next(iter(train_loader))
    print("Images shape:", images.shape)        # images 是四维 Tensor，[Batch Size, Channels, Height, Width]
    print("Labels shape:", labels.shape)        # labels 是一维 Tensor，每张图片只有一个类别标签