'''ResNet in PyTorch.

For Pre-activation ResNet, see 'preact_resnet.py'.

Reference:
[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    Deep Residual Learning for Image Recognition. arXiv:1512.03385
'''
import torch
import torch.nn as nn                       # torch.nn 提供了许多构建神经网络所需的组件
import torch.nn.functional as F             # 提供一些神经网络中常用的函数

# 注意！！！需要系统学习一下 深度学习（Deep Learning）中的卷积神经网络（CNN）和 PyTorch

# 定义基本残差块，ResNet-18 使用它
class BasicBlock(nn.Module):                # nn.Module 是 PyTorch 中构建神经网络的基础类
    expansion = 1                           # 表示这个残差块的输出通道数相对于 planes 的扩展倍数

    # in_planes 输入特征图的通道数
    # planes 残差块内部的目标通道数
    # stride：卷积步长，默认值为 1
    # 在当前 ResNet-18 的卷积配置下，
    # stride=2 时，Height 和 Width 分别减半（输入尺寸为偶数时）
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        # 卷积运算。Conv2d 可以改变通道数和空间尺寸，提取或变换图像特征。
        self.conv1 = nn.Conv2d(             # 创建一个二维卷积层，并将它保存为当前对象的 conv1 属性
            in_planes,                      # 输入通道数
            planes,                         # 输出通道数
            kernel_size=3,                  # 卷积核大小为 3×3
            stride=stride,                  # 使用构造函数传入的步长
            padding=1,                      # 在特征图四周补一圈 0
            bias=False)                     # 不使用额外的偏置参数
        # BatchNorm2d 不改变 Tensor 的形状，仅对卷积层输出的数据（特征图）进行归一化
        self.bn1 = nn.BatchNorm2d(planes)   # Batch Normalization（批归一化）
                                            # 它的作用是对卷积层产生的特征进行归一化处理，并通过可学习的参数进行缩放和平移，以帮助神经网络训练。
                                            # 这里的 planes 表示需要处理多少个通道

        # conv2 和 bn2 的作用与 conv1、bn1 类似，但它们负责残差块中的第二次特征提取和归一化。
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        '''
        为什么需要两组卷积和 BN？
        因为 ResNet-18 使用的 BasicBlock 本身就包含两个卷积层
        conv1：第一次提取特征，同时可以改变通道数和空间尺寸。
        bn1：对第一次卷积得到的特征进行批归一化。
        conv2：在已有特征的基础上进一步提取特征。
        bn2：对第二次卷积得到的特征进行批归一化，然后准备与 shortcut 的输出相加
        '''

        self.shortcut = nn.Sequential()     # nn.Sequential() 是 PyTorch 提供的一个容器，可以把多个神经网络层按照顺序组合起来
        # 如果步长不是 1，或者输入通道数与输出通道数不一样，就需要修改 shortcut
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )
    '''
    BasicBlock（残差块）有两条路径处理输入 x：
    1. 主路径：x 依次经过 conv1、bn1、ReLU、conv2、bn2。
    2. shortcut 路径：直接保留 x，或通过卷积调整 x 的形状。
    最后将两条路径的输出相加，再经过 ReLU 得到最终输出。
    这样可以保留原始输入信息，帮助缓解深层神经网络的训练困难。
    '''

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out
    '''
    ReLU 是神经网络中非常常见的激活函数（Activation Function）
    你可以先把它理解为：接收一个数字，如果它小于 0，就变成 0；如果大于 0，就保持不变
    '''

# 定义另一种残差块，ResNet-50 等模型使用它
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion *
                               planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

# 将残差块组合成完整的神经网络
# 之前的 BasicBlock 只定义了一个残差块，
# 而 ResNet 类负责把多个残差块组合起来，形成完整的神经网络。
class ResNet(nn.Module):
    # block	使用哪种残差块                 BasicBlock
    # num_blocks 四个阶段分别有多少个残差块  [2, 2, 2, 2]
    # num_classes 最终要分类多少个类别      10
    def __init__(self, block, num_blocks, num_classes=10, dropout=0.0):
        super(ResNet, self).__init__()
        self.in_planes = 64     # 记录接下来要构建的残差块的输入通道数
                                # ResNet 最开始的卷积层会将 RGB 图片的 3 个通道转换成 64 个通道

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        # CIFAR-10 图片 -> [Batch, 3, 32, 32] -> conv1 -> [Batch, 64, 32, 32] ->  bn1 -> [Batch, 64, 32, 32]
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        # 经过 layer4 后，Tensor 的形状是 [128(Batch), 512, 4, 4]
        # ([Batch Size, Channels(每张图片对应 512 张特征图), Height, Width])
        self.linear = nn.Linear(512*block.expansion, num_classes)
        # 新增：仅在分类层之前应用 Dropout；p=0 时跳过，不改变 Baseline。
        self.dropout = nn.Dropout(p=dropout)
        '''
        创建一个全连接层（Fully Connected Layer），将 ResNet-18 提取的特征转换为最终的分类结果。
        nn.Linear() 是 PyTorch 提供的全连接层
        它的基本格式是：nn.Linear(in_features/输入特征的数量, out_features/输出特征的数量)
        eg, nn.Linear(512, 10) 表示将一个包含 512 个特征的向量转换成 10 个输出值。
        等价于 self.linear = nn.Linear(512, 10)
        '''

    # 建若干个 BasicBlock，然后把它们连接起来
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion               # 并不是每次循环都需要改变数值，而是为了保证第一个 Block 创建后，后续 Block 能使用正确的输入通道数。
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        out = F.avg_pool2d(out, 4)                        # avg_pool2d 是 Average Pooling（平均池化），作用是对一个区域中的数值取平均值。
        '''
        每个通道的 4×4 特征图会被平均成一个数字
        池化前：[128, 512, 4, 4] -> 池化后：[128, 512, 1, 1]
        512 个通道仍然存在，只是每个通道从 4×4 变成了 1×1
        '''
        out = out.view(out.size(0), -1)
        '''
        这里的 view() 是 PyTorch 中用于改变 Tensor 形状的方法。
        out.size(0) 表示获取 Tensor 第 0 个维度的大小(128)
        -1 表示：让 PyTorch 自动计算这个维度/自动计算第二维应该是多少。
        实际上等价于：out.view(128, 512)
        形状变化：[128, 512, 1, 1] -> [128, 512]
        这个操作通常叫作 Flatten（展平），它只是重新组织数据形状，不会进行新的特征学习。
        '''
        # Dropout 只在训练模式下随机屏蔽特征，eval() 时不改变特征。
        if self.dropout.p > 0:
            out = self.dropout(out)
        out = self.linear(out)
        '''
        输入：[128, 512] ->  Linear(512, 10) -> 输出：[128, 10]
        这 10 个数字分别对应 CIFAR-10 的 10 个类别。
        需要注意：这些数字叫作 Logits，不是概率。
        后续可以通过 Softmax 转换为概率，但使用 PyTorch 的 CrossEntropyLoss 训练时，应直接传入 Logits
        '''
        return out

# 创建一个 ResNet-18 模型
def ResNet18(dropout=0.0, num_classes=10):
    # BasicBlock：告诉 ResNet 使用哪一种残差块
    # [2, 2, 2, 2]：告诉 ResNet 在四个阶段中，分别使用多少个残差块
    # 每个 BasicBlock 有两个卷积层，所以这八个残差块包含 16 个卷积层。
    # 再加上最开始的一个卷积层和最后的一个全连接层，就是 ResNet-18 的 18 层。
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, dropout=dropout)


def ResNet34():
    return ResNet(BasicBlock, [3, 4, 6, 3])


def ResNet50():
    return ResNet(Bottleneck, [3, 4, 6, 3])


def ResNet101():
    return ResNet(Bottleneck, [3, 4, 23, 3])


def ResNet152():
    return ResNet(Bottleneck, [3, 8, 36, 3])

# 让模型进行前向传播，不等于训练模型。
# 前向传播（Forward Propagation）只是让模型根据输入计算出预测结果，
# 而训练（Training）还需要根据预测结果调整模型参数，让模型逐渐变得更准确。
# 真正的训练不仅需要前向传播，还需要反向传播和参数更新。
# 前向传播(Forward)(输入图片，计算预测结果) -> 计算损失(Loss)(比较预测结果与真实标签) -> 反向传播(Backward)(计算各个可训练参数的梯度) -> 更新参数(Optimizer Step)(利用梯度调整模型参数)
def test():
    net = ResNet18()
    y = net(torch.randn(1, 3, 32, 32))          # 让模型处理一张模拟图片
    # Python 会调用 net 的 __call__() 方法，
    # 而 PyTorch 会通过这个机制执行你定义的 forward(x)
    # 可以简化理解为：net(x) -> nn.Module.__call__(x) -> net.forward(x) -> 返回预测结果
    print(y.size())                             # 预期输出：torch.Size([1, 10])

# test()