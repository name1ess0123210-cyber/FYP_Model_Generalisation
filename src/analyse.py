"""
汇总已经完成的多个独立随机种子实验的评估结果。
不需要使用 GPU，也不需要加载模型。
"""

# argparse：用于解析命令行传入的参数
import argparse

# csv：用于将实验结果保存为 CSV 表格文件
import csv

# json：用于读取和写入 JSON 格式的数据
import json

# Path：用于处理文件和文件夹路径
from pathlib import Path

# re：正则表达式模块，用于检查实验名称是否合法
import re

# statistics：用于计算平均值、标准差等统计指标
import statistics


# 获取当前项目的根目录
# __file__ 表示当前 Python 文件的路径
# resolve() 将路径转换为绝对路径
# 第一个 parent 获取当前文件所在的文件夹
# 第二个 parent 获取该文件夹的上一级目录，即项目根目录
ROOT = Path(__file__).resolve().parent.parent


def main():

    # ==========================================================
    # 1. 解析命令行参数（Command-line Arguments）
    # ==========================================================

    # 创建命令行参数解析器
    # __doc__ 表示当前 Python 文件开头的文档字符串
    # 将其作为该命令行工具的功能描述
    parser = argparse.ArgumentParser(description=__doc__)

    # 指定需要汇总的实验名称
    # 默认为 B0，即 Baseline 实验
    # 也可以通过命令行指定 D1、W1、M1 等实验
    parser.add_argument('--experiment', default='B0')

    # 指定需要汇总的随机种子
    # type=int：要求传入的随机种子为整数
    # nargs='+'：允许传入一个或多个随机种子
    # 默认汇总 seed42、seed43、seed44 三次独立实验
    parser.add_argument(
        '--seeds',
        type=int,
        nargs='+',
        default=[42, 43, 44]
    )

    # 指定实验结果所在的父目录
    # type=Path：将传入的参数转换为 Path 路径对象
    # 默认使用项目根目录下的 results 文件夹
    parser.add_argument(
        '--results-dir',
        type=Path,
        default=ROOT / 'results',
        help='Parent of run result folders; relative to project root'
    )

    # 解析用户通过命令行传入的所有参数
    # 后续可以通过 args.experiment、args.seeds 等访问参数
    args = parser.parse_args()

    # 获取实验结果目录的绝对路径
    # 如果传入的是相对路径，则相对于项目根目录解析
    # 如果传入的已经是绝对路径，则直接使用该绝对路径
    results_dir = (ROOT / args.results_dir).resolve()


    # ==========================================================
    # 2. 检查实验参数是否合法（Argument Validation）
    # ==========================================================

    # 检查以下三项条件：
    #
    # ① 实验名称只能包含英文字母、数字、下划线和连字符
    #    例如 B0、D1、W1、M1 都是合法名称
    #
    # ② 随机种子不能重复
    #    set() 会自动去除重复元素
    #    如果去重后的长度与原列表长度不同，说明存在重复种子
    #
    # ③ 至少需要三个不同的随机种子
    #    这是本实验脚本设定的最低重复实验数量要求
    #
    # 如果任意一个条件不满足，则终止程序并输出错误信息

    if (
        not re.fullmatch(r'[A-Za-z0-9_-]+', args.experiment)
        or len(set(args.seeds)) != len(args.seeds)
        or len(args.seeds) < 3
    ):
        parser.error(
            'Use a valid experiment name and at least three distinct seeds'
        )


    # ==========================================================
    # 3. 读取不同随机种子的评估结果（Load Evaluation Results）
    # ==========================================================

    # 创建一个空列表，用于存储每个随机种子的完整评估结果
    reports = []

    # 遍历需要汇总的所有随机种子
    # 默认依次遍历 42、43、44
    for seed in args.seeds:

        # 根据实验名称和随机种子生成对应的实验名称
        #
        # 例如：
        # B0_seed42
        # B0_seed43
        # B0_seed44
        name = f'{args.experiment}_seed{seed}'

        # 获取对应实验的 metrics.json 文件并读取其中的内容
        #
        # 例如：
        # results/B0_seed42/evaluation/metrics.json
        #
        # read_text()：读取 JSON 文件中的文本内容
        # json.loads()：将 JSON 格式的字符串转换为 Python 对象
        # 此处转换后的 r 为一个字典（Dictionary）

        r = json.loads(
            (results_dir / name / 'evaluation' / 'metrics.json')
            .read_text(encoding='utf-8')
        )

        # 检查读取到的评估报告是否确实属于当前实验
        #
        # ① 报告记录的实验名称必须与预期名称一致
        # ② 报告配置中记录的随机种子必须与当前种子一致
        #
        # 这样可以避免由于文件复制错误、文件夹命名错误等原因，
        # 将其他实验的评估结果错误地纳入统计

        if r['run'] != name or r['config']['seed'] != seed:
            raise ValueError(f'Unexpected report: {name}')

        # 将验证通过的完整评估报告添加到 reports 列表中
        reports.append(r)


    # ==========================================================
    # 4. 检查不同实验的配置是否一致
    #    （Experimental Configuration Consistency Check）
    # ==========================================================

    # 定义需要进行一致性检查的实验配置项
    #
    # 为了合理地比较不同随机种子下的实验结果，
    # 同一组实验中，除了随机种子等允许变化的因素，
    # 其他需要控制的实验配置应保持一致

    keys = (
        'architecture',    # 模型架构，例如 ResNet-18
        'dataset',         # 使用的数据集，例如 CIFAR-10
        'split_seed',      # 划分训练集和验证集时使用的随机种子
        'train_size',      # 训练集样本数量
        'val_size',        # 验证集样本数量
        'test_size',       # 测试集样本数量
        'batch_size',      # 每个 Batch 的样本数量
        'epochs',          # 训练轮数
        'learning_rate',   # 初始学习率
        'momentum',        # 优化器的动量参数
        'weight_decay',    # Weight Decay 正则化系数
        'dropout',         # Dropout 概率
        'mixup_alpha',     # MixUp 的 Alpha 超参数
        'scheduler'        # 学习率调度策略
    )

    # 将第一个随机种子的评估报告作为参照
    # 默认情况下为 B0_seed42 对应的评估报告
    first = reports[0]

    # 从第二份报告开始，逐一与第一份报告进行比较
    # reports[1:] 表示从下标 1 开始直到列表末尾
    for r in reports[1:]:

        # 检查以下三项内容：
        #
        # ① keys 中定义的所有实验配置是否相同
        #    any()：只要其中一个条件为 True，就返回 True
        #
        # ② ECE 使用的置信度区间数量（Number of Bins）是否相同
        #
        # ③ 数据集的类别名称及其排列顺序是否相同
        #
        # 如果任意一项不一致，则不允许合并统计这些实验结果
        # 从而避免将不同实验配置产生的结果混合在一起

        if (
            any(
                r['config'][k] != first['config'][k]
                for k in keys
            )
            or r['n_bins'] != first['n_bins']
            or r['classes'] != first['classes']
        ):
            raise ValueError(
                'Incompatible runs; do not pool these seeds'
            )


    # ==========================================================
    # 5. 提取每个随机种子的评估指标（Extract Metrics）
    # ==========================================================

    # 创建一个空列表，用于保存每个随机种子的统计数据
    #
    # 与 reports 不同：
    # reports 保存完整的 JSON 评估报告
    # rows 仅保存后续统计和生成表格所需要的指标
    rows = []

    # 遍历每个随机种子的完整评估报告
    for r in reports:

        # 创建一个字典，用于保存当前随机种子的评估结果
        row = {

            # 当前实验使用的随机种子
            'seed': r['config']['seed'],

            # 实验记录的最佳模型所对应的 Epoch
            'best_epoch': r['best_epoch'],

            # 泛化差距（Generalisation Gap），单位为百分点 pp
            # 此处直接读取评估报告中已经计算好的结果
            'generalisation_gap_pp': r['generalisation_gap_pp']
        }

        # 分别提取训练集、验证集和测试集的评估指标
        #
        # train：Training Set（训练集）
        # val：Validation Set（验证集）
        # test：Test Set（测试集）

        for split in ('train', 'val', 'test'):

            # 对每个数据集提取四项评估指标：
            #
            # accuracy_pct：
            # Accuracy（准确率），以百分数表示
            # 用于衡量模型正确分类的比例
            #
            # nll：
            # Negative Log-Likelihood（负对数似然）
            # 用于衡量模型预测的概率质量，越低越好
            #
            # ece：
            # Expected Calibration Error（期望校准误差）
            # 用于衡量模型置信度与实际准确率之间的差距
            # 越低通常表示模型的置信度校准越好
            #
            # brier：
            # Brier Score（布里尔分数）
            # 用于衡量预测概率与真实标签之间的误差
            # 越低越好

            for metric in ('accuracy_pct', 'nll', 'ece', 'brier'):

                # 将数据集名称和指标名称组合为字典的键
                #
                # 例如：
                # train_accuracy_pct
                # val_accuracy_pct
                # test_accuracy_pct
                # test_nll
                # test_ece
                # test_brier
                #
                # 从原始评估报告中提取对应的指标数值

                row[f'{split}_{metric}'] = r['splits'][split][metric]


        # ------------------------------------------------------
        # 提取测试集中各个类别的分类准确率
        # （Per-class Accuracy）
        # ------------------------------------------------------

        # r['classes'] 存储数据集中的类别名称
        #
        # 例如 CIFAR-10 中的：
        # airplane、automobile、bird、cat、deer、
        # dog、frog、horse、ship、truck
        #
        # r['splits']['test']['per_class_accuracy_pct']
        # 存储模型在测试集中对应类别上的分类准确率
        #
        # zip() 将类别名称和对应的准确率一一配对

        for cls, acc in zip(
            r['classes'],
            r['splits']['test']['per_class_accuracy_pct']
        ):

            # 将各个类别的测试准确率保存到字典中
            #
            # 例如：
            # test_accuracy_pct_airplane
            # test_accuracy_pct_automobile
            # test_accuracy_pct_cat
            # test_accuracy_pct_dog

            row[f'test_accuracy_pct_{cls}'] = acc

        # 当前随机种子的所有指标提取完毕
        # 将该随机种子对应的数据字典添加到 rows 列表中
        rows.append(row)


    # ==========================================================
    # 6. 计算各项指标的平均值和样本标准差
    #    （Calculate Mean and Sample Standard Deviation）
    # ==========================================================

    # 创建一个空列表，用于保存最终的统计结果
    summary = []

    # 遍历第一个随机种子对应字典中的所有键
    #
    # 由于前面已经检查过实验配置和类别的一致性，
    # 此处以第一个随机种子的指标名称作为统计依据

    for k in rows[0]:

        # 跳过随机种子和最佳 Epoch
        #
        # seed 只是用于标识不同的独立实验，
        # 对随机种子本身计算平均值和标准差没有实际意义
        #
        # best_epoch 在当前脚本中仅作为单次实验的信息记录，
        # 不纳入最终的平均值和标准差统计
        #
        # continue 表示跳过当前循环，继续处理下一个指标

        if k in ('seed', 'best_epoch'):
            continue

        # 提取所有随机种子在当前指标上的数值
        #
        # 例如，假设正在处理 test_accuracy_pct：
        #
        # seed42：92.4
        # seed43：92.7
        # seed44：92.1
        #
        # 那么 values = [92.4, 92.7, 92.1]
        #
        # 这里使用的是 Python 的列表推导式

        values = [r[k] for r in rows]

        # 检查当前指标是否存在缺失值
        #
        # 如果某个指标的值为 None，说明该指标缺失或不可用
        # 例如测试集中缺少某个类别，可能导致对应的准确率缺失
        #
        # 为了避免使用不完整的实验数据进行统计，
        # 如果发现缺失值，则直接终止程序并输出错误信息

        if any(v is None for v in values):
            raise ValueError(
                f'Missing class or metric: {k}; check full test set'
            )

        # 计算当前指标在多个随机种子下的统计结果
        summary.append({

            # 指标名称
            'metric': k,

            # 参与统计的独立随机种子数量
            # 默认情况下为 3
            'n_seeds': len(values),

            # 计算算术平均值（Arithmetic Mean）
            # 用于衡量该实验配置下模型的平均表现
            'mean': statistics.mean(values),

            # 计算样本标准差（Sample Standard Deviation）
            # statistics.stdev() 使用 n-1 作为分母
            #
            # 用于衡量不同随机种子下模型表现的波动程度
            # 标准差越小，说明本次重复实验的结果越接近
            'sample_sd': statistics.stdev(values)
        })


    # ==========================================================
    # 7. 创建统计结果输出目录（Create Output Directory）
    # ==========================================================

    # 根据实验名称生成对应的统计结果文件夹路径
    #
    # 例如：
    # B0 -> results/B0_evaluation_summary
    # D1 -> results/D1_evaluation_summary
    # W1 -> results/W1_evaluation_summary
    # M1 -> results/M1_evaluation_summary

    output = results_dir / f'{args.experiment}_evaluation_summary'

    # 创建输出文件夹
    #
    # exist_ok=False：
    # 如果该文件夹已经存在，则抛出 FileExistsError
    #
    # 这样可以防止程序意外覆盖之前已经生成的统计结果

    output.mkdir(exist_ok=False)


    # ==========================================================
    # 8. 保存每个随机种子的原始指标
    #    （Save Per-seed Results）
    # ==========================================================

    # 创建并打开 per_seed.csv 文件
    #
    # 'w'：写入模式
    # newline=''：避免 CSV 文件出现额外的空行
    # encoding='utf-8'：使用 UTF-8 编码
    #
    # with 语句会在文件写入结束后自动关闭文件

    with (output / 'per_seed.csv').open(
        'w',
        newline='',
        encoding='utf-8'
    ) as f:

        # 创建 CSV 字典写入器
        #
        # fieldnames 指定 CSV 文件的列名称
        # list(rows[0]) 将第一个数据字典的所有键转换为列表
        #
        # 每一个指标对应 CSV 文件中的一列

        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        # 写入 CSV 表头，即各列的名称
        w.writeheader()

        # 将所有随机种子的实验结果写入 CSV 文件
        # 每个随机种子对应表格中的一行
        w.writerows(rows)


    # ==========================================================
    # 9. 保存平均值和标准差（Save Mean and Standard Deviation）
    # ==========================================================

    # 创建并打开 mean_std.csv 文件
    with (output / 'mean_std.csv').open(
        'w',
        newline='',
        encoding='utf-8'
    ) as f:

        # 创建 CSV 字典写入器
        #
        # 该文件包含以下四列：
        # metric：指标名称
        # n_seeds：随机种子数量
        # mean：平均值
        # sample_sd：样本标准差

        w = csv.DictWriter(
            f,
            fieldnames=list(summary[0])
        )

        # 写入 CSV 表头
        w.writeheader()

        # 写入所有指标的统计结果
        # 每项指标对应 CSV 文件中的一行
        w.writerows(summary)


    # ==========================================================
    # 10. 保存 JSON 格式的统计结果（Save JSON Summary）
    # ==========================================================

    # 除了 CSV 文件之外，也将统计结果保存为 JSON 文件
    #
    # CSV 更适合人工查看、Excel 表格处理和论文制表
    # JSON 更适合后续 Python 程序读取和自动化处理

    (output / 'summary.json').write_text(

        # json.dumps() 将 Python 字典转换为 JSON 格式字符串
        json.dumps(
            {
                # 实验名称
                'experiment': args.experiment,

                # 参与统计的随机种子列表
                'seeds': args.seeds,

                # 计算 ECE 时使用的置信度区间数量
                'n_bins': first['n_bins'],

                # 所有评估指标的平均值和标准差
                'metrics': summary
            },

            # 使用两个空格进行缩进
            # 使生成的 JSON 文件更容易阅读
            indent=2

        # 在 JSON 文件末尾添加一个换行符
        ) + '\n',

        # 指定文件编码格式
        encoding='utf-8'
    )


    # ==========================================================
    # 11. 在终端输出统计结果（Print Summary）
    # ==========================================================

    # 遍历所有指标的统计结果
    for row in summary:

        # 输出每项指标的平均值和样本标准差
        #
        # .6f 表示以浮点数形式保留六位小数
        #
        # 例如：
        # test_accuracy_pct: 92.400000 +/- 0.300000
        # test_ece: 0.052000 +/- 0.003000
        #
        # 注意：这里仅控制终端显示的精度，
        # 不会修改已经保存到 CSV 和 JSON 中的原始统计数值

        print(
            f'{row["metric"]}: '
            f'{row["mean"]:.6f} +/- '
            f'{row["sample_sd"]:.6f}'
        )

    # 输出统计结果文件夹的保存路径
    # 提示用户所有统计工作已经完成
    print(f'Saved {output}')


# ==============================================================
# 12. Python 程序入口（Entry Point）
# ==============================================================

# 当直接运行当前 Python 文件时，__name__ 等于 '__main__'
# 此时调用 main() 函数，执行整个实验结果汇总流程
#
# 如果该文件被其他 Python 文件通过 import 导入，
# 则不会自动执行 main() 函数

if __name__ == '__main__':
    main()