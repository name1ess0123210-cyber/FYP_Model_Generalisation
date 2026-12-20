# FYP: Improving Model Generalisation under Real-World Conditions

**Final Year Project | 本科毕业设计**

**Current stage / 当前阶段:** v0.4 — Regularisation evaluation and result analysis / 正则化实验评估与结果分析

## 1. Project Overview | 项目概述

**English**

This project investigates how different regularisation techniques affect the generalisation performance and reliability of deep learning models in image classification.

ResNet-18 is used as the baseline architecture. Three regularisation techniques are investigated:

- Dropout
- Weight Decay
- MixUp

The project also investigates how models perform under distribution shift through cross-dataset evaluation.

**中文**

本项目旨在研究不同正则化方法对深度学习图像分类模型的泛化性能（Generalisation）和可靠性（Reliability）的影响。

项目使用 ResNet-18 作为基线模型（Baseline），重点研究三种正则化方法：

- Dropout（随机失活）
- Weight Decay（权重衰减）
- MixUp（混合数据增强）

此外，项目还将通过跨数据集评估（Cross-Dataset Evaluation），研究模型在数据分布发生变化（Distribution Shift）时的表现。

---

## 2. Project Structure | 项目结构

```text
FYP_Model_Generalisation/
├── configs/                # 实验配置 | Experiment configurations
├── data/                   # 数据集 | Datasets
├── src/                    # 源代码 | Source code
│   ├── models/
│   │   └── resnet.py        # ResNet 模型 | ResNet architecture
│   ├── dataset.py           # 数据加载与预处理 | Data loading and preprocessing
│   ├── train.py             # 模型训练 | Model training
│   ├── evaluate.py          # 模型推理与评估 | Model inference and evaluation
│   ├── metrics.py           # 评估指标计算 | Metric calculation
│   ├── analyse.py           # 多随机种子统计 | Multi-seed analysis
│   ├── plot_class_analysis.py
│   ├── plot_generalisation.py
│   ├── plot_regularisation_curves.py
│   ├── plot_regularisation_reliability.py
│   ├── plot_reliability.py
│   ├── plot_training_curves.py
│   └── test_connection.py   # GPU 环境检查 | GPU environment check
├── log/                    # 实验日志 | Experiment logs
├── results/                # 实验结果 | Experimental results
│   ├── baseline/
│   ├── regularisation/
│   │   ├── dropout/
│   │   ├── weight_decay/
│   │   └── mixup/
│   └── smoke_test/
├── checkpoints/            # 模型检查点 | Model checkpoints
├── README.md               # 项目说明 | Project documentation
├── requirements.txt        # Python 依赖 | Python dependencies
└── .gitignore              # Git 忽略规则 | Git exclusion rules
```

The training, evaluation and analysis modules now support the baseline and single-method regularisation experiments. Additional plotting scripts support comparisons of training curves, generalisation, calibration and class-level performance.

训练、评估及分析模块现已用于基线与单方法正则化实验。新增绘图脚本用于比较训练曲线、泛化性能、校准及各类别表现。

### Directory Descriptions | 目录说明

| Directory | English Description | 中文说明 |
|---|---|---|
| `configs/` | Experiment configurations and hyperparameters | 存放实验配置和超参数 |
| `data/` | Training and evaluation datasets | 存放训练和评估数据集 |
| `src/` | Model, training and evaluation code | 存放模型、训练及评估代码 |
| `log/` | Training and experiment logs | 训练与实验日志 |
| `results/` | Experimental results, run configurations and metrics | 存放实验结果、实际运行配置和评估指标 |
| `checkpoints/` | Saved model and training states | 存放模型权重及训练状态 |

### Evaluation Modules | 评估模块

| File | English Description | 中文说明 |
|---|---|---|
| `src/evaluate.py` | Load the best checkpoint, run inference, save predictions, metrics and plots | 加载最佳检查点，执行前向推理，保存预测结果、指标和图表 |
| `src/metrics.py` | Calculate classification and calibration metrics | 计算分类性能和校准指标 |
| `src/analyse.py` | Aggregate results across random seeds | 汇总多个随机种子的结果，计算均值和标准差 |

---

## 3. Experimental Design | 实验设计

### 3.1 Experiment 1: Regularisation Comparison | 正则化方法比较

**English**

Four categories of experimental conditions have been evaluated using CIFAR-10:

1. ResNet-18 Baseline
2. ResNet-18 + Dropout
3. ResNet-18 + Weight Decay
4. ResNet-18 + MixUp

The experiments use consistent training configurations and an independent validation set to ensure fair comparisons. One regularisation factor is changed at a time before combination experiments are considered.

**中文**

使用 CIFAR-10 数据集训练并评估四类实验模型：

1. ResNet-18 基线模型
2. ResNet-18 + Dropout
3. ResNet-18 + Weight Decay
4. ResNet-18 + MixUp

实验保持主要训练配置一致，并使用独立的验证集，以确保不同正则化方法之间的比较公平。在考虑组合实验之前，每次只改变一种正则化因素。

#### Experimental Configurations | 实验配置

| ID | Method / 方法 | Weight Decay | Dropout p | MixUp alpha |
|---|---|---:|---:|---:|
| B0 | Baseline / 基线 | 0 | 0 | 0 |
| D1 | Dropout | 0 | 0.2 | 0 |
| D2 | Dropout | 0 | 0.5 | 0 |
| W1 | Weight Decay | 1e-4 | 0 | 0 |
| W2 | Weight Decay | 5e-4 | 0 | 0 |
| M1 | MixUp | 0 | 0 | 0.2 |
| M2 | MixUp | 0 | 0 | 1.0 |

Training seeds 42, 43 and 44 are used for all seven configurations, giving three baseline runs and 18 single-method regularisation runs (21 runs in total). Training, evaluation and comparative analysis have been completed. Combination experiments (C1/C2) remain to be considered based on validation results.

七种配置均使用训练随机种子 42、43、44，共完成三次基线实验及 18 次单方法正则化实验（合计 21 次）。训练、评估与比较分析均已完成。组合实验（C1/C2）仍待根据验证集结果考虑。

#### Baseline Training Configuration | 基线训练配置

| Setting / 设置 | Value / 数值 |
|---|---|
| Architecture / 模型架构 | ResNet-18 (kuangliu/pytorch-cifar) |
| Dataset / 数据集 | CIFAR-10 |
| Training / Validation / Test | 45,000 / 5,000 / 10,000 |
| Dataset split seed / 数据划分种子 | 42 (fixed / 固定) |
| Training seeds / 训练随机种子 | 42, 43, 44 |
| Optimizer / 优化器 | SGD |
| Initial learning rate / 初始学习率 | 0.1 |
| Momentum / 动量 | 0.9 |
| Batch size / 批大小 | 128 |
| Epochs / 训练轮数 | 200 |
| Learning rate schedule / 学习率调度 | CosineAnnealingLR |
| Training augmentation / 训练数据增强 | Random crop (32, padding 4), horizontal flip |
| Normalization / 归一化 | Mean: (0.4914, 0.4822, 0.4465); Std: (0.2023, 0.1994, 0.2010) |
| Model selection / 模型选择 | Highest validation accuracy / 最高验证集准确率 |

The data split seed is fixed independently of the training seed. Validation and test preprocessing uses tensor conversion and normalization without random augmentation.

数据集划分种子独立于训练随机种子且保持固定。验证集和测试集使用张量转换与归一化，不使用随机数据增强。

### 3.2 Experiment 2: Cross-Dataset Generalisation | 跨数据集泛化实验

**English**

Models will be trained using CIFAR-9 and evaluated on:

- CIFAR-9
- STL-9

No additional training or fine-tuning will be performed on STL-9.

The objective is to investigate how model performance changes when evaluated on data from a different distribution.

**中文**

使用 CIFAR-9 训练模型，并分别在以下数据集上进行评估：

- CIFAR-9（同分布评估）
- STL-9（跨数据集评估）

模型不会在 STL-9 上进行额外训练或微调。

该实验旨在研究模型面对不同数据分布时的泛化表现。

---

## 4. Evaluation Metrics | 评估指标

**English**

The project evaluates model generalisation and reliability using the following metrics:

- **Classification Accuracy:** Proportion of correctly classified samples, reported as a percentage.
- **Generalisation Gap:** Clean training accuracy minus test accuracy, reported in percentage points.
- **Per-class Accuracy:** Accuracy calculated separately for each true class.
- **Confusion Matrix:** Counts of true and predicted classes.
- **Expected Calibration Error (ECE):** Weighted difference between bin accuracy and mean top-label confidence, using 15 equal-width confidence bins by default.
- **Negative Log-Likelihood (NLL):** Mean negative natural logarithm of the probability assigned to the true class.
- **Brier Score:** Squared error between class probabilities and one-hot true labels, summed across classes and averaged across samples (not divided by the number of classes).
- **Mean Confidence:** Average maximum predicted class probability.
- **Signed Confidence Gap:** Mean confidence minus accuracy, in percentage points; positive values indicate average overconfidence and negative values indicate average underconfidence.
- **Reliability Diagram:** Visual comparison of prediction confidence and observed accuracy.
- **Mean and Standard Deviation:** Summary across independent training seeds; sample standard deviation uses n−1.

**中文**

本项目使用以下指标评估模型的泛化性能与可靠性：

- **分类准确率（Accuracy）：** 正确分类的样本比例，以百分比表示。
- **泛化差距（Generalisation Gap）：** 无随机增强的训练集准确率减去测试集准确率，以百分点表示。
- **各类别准确率（Per-class Accuracy）：** 分别计算每个真实类别的分类准确率。
- **混淆矩阵（Confusion Matrix）：** 记录真实类别与预测类别之间的样本计数。
- **预期校准误差（ECE）：** 对各置信度区间内准确率与平均最高类别置信度的绝对差进行加权，默认使用 15 个等宽区间。
- **负对数似然（NLL）：** 对真实类别预测概率取自然对数的负值，再对所有样本取均值。
- **Brier Score（布里尔评分）：** 计算预测概率与独热编码真实标签的平方误差，对类别求和，再对样本取均值（不额外除以类别数）。
- **平均置信度（Mean Confidence）：** 每个样本最高预测类别概率的平均值。
- **置信度差距（Signed Confidence Gap）：** 平均置信度减去准确率，以百分点表示；正值表示平均过度自信，负值表示平均欠自信。
- **可靠性图（Reliability Diagram）：** 直观展示预测置信度与实际准确率之间的关系。
- **均值与标准差（Mean and Standard Deviation）：** 汇总不同训练随机种子的结果，使用样本标准差（n−1）。

### Evaluation Protocol | 评估流程

**English**

For each baseline and regularisation run, load `best.pth`, selected by validation accuracy. Evaluate all training, validation and test samples in evaluation mode (`model.eval()`) without gradient computation or parameter updates. The evaluation uses the original fixed dataset split and normalization, but disables random augmentation on all splits.

Clean training accuracy is measured using a fixed trained model, rather than the training accuracy recorded during optimization. This provides a consistent basis for comparisons, including MixUp models. The evaluation also saves logits, probabilities, true labels and sample indices for later CPU-based analysis without repeating GPU inference.

**中文**

对于每次基线及正则化实验，加载由验证集准确率选出的 `best.pth`，在评估模式（`model.eval()`）下对全部训练、验证及测试样本进行前向推理，不计算梯度、不更新模型参数。评估保留原有固定数据划分及归一化设置，但关闭全部数据集上的随机增强。

使用固定的训练后模型重新计算无随机增强的训练集准确率，而不是直接采用训练过程中记录的准确率，从而为包括 MixUp 在内的模型提供统一比较口径。评估还保存 Logits、预测概率、真实标签和样本索引，便于后续使用 CPU 分析，无需重复进行 GPU 推理。

---

## 5. Development Environment | 开发环境

| Component / 组件 | Tool / 工具 |
|---|---|
| Programming Language / 编程语言 | Python |
| Deep Learning Framework / 深度学习框架 | PyTorch 2.3.0+cu121 (baseline) |
| Model Architecture / 模型架构 | ResNet-18 |
| IDE / 集成开发环境 | PyCharm |
| Training Platform / 训练平台 | AutoDL (Cloud GPU) |
| Baseline GPU / 基线训练显卡 | NVIDIA GeForce RTX 3080 Ti |
| Version Control / 版本控制 | Git / GitHub |

**English**

The project uses PyCharm for local development and AutoDL for GPU-based training and inference. PyTorch 2.3.0+cu121 is recorded in the baseline configuration. Other exact environment details should be verified against the active cloud environment and `requirements.txt` before reproduction.

**中文**

本项目使用 PyCharm 进行本地代码开发，使用 AutoDL 云端 GPU 进行模型训练和推理。Baseline 配置记录的 PyTorch 版本为 2.3.0+cu121。其他具体环境版本应在复现实验前根据实际云端环境及 `requirements.txt` 核实。

```bash
python --version
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.backends.cudnn.version())"
nvidia-smi
```

---

## 6. How to Run | 运行说明

Run the following commands from the project root directory with the required Python dependencies installed. Official training requires CUDA; the evaluation code defaults to CUDA as well.

以下命令均在项目根目录执行，并确保已安装所需的 Python 依赖。正式训练需要 CUDA，评估代码默认也使用 CUDA。

On the current AutoDL instance / 当前 AutoDL 实例：

```bash
cd /root/autodl-tmp/FYP_Model_Generalisation
```

### 6.1 Baseline Training | 基线训练

Optional training smoke test (four training batches and two validation batches) / 可选训练冒烟测试（四个训练 Batch、两个验证 Batch）：

```bash
python -u src/train.py --smoke-test
```

Commands for reproducing the three baseline runs / 三次 Baseline 训练复现命令：

```bash
python -u src/train.py --experiment B0 --seed 42 --epochs 200 --weight-decay 0
python -u src/train.py --experiment B0 --seed 43 --epochs 200 --weight-decay 0
python -u src/train.py --experiment B0 --seed 44 --epochs 200 --weight-decay 0
```

The original training script saves the best and last checkpoints, training history, curves and final test results. These runs have already been completed; the commands above are for reproduction, not required for evaluating the existing models. Existing formal run results are protected against accidental restart by the training script.

原训练脚本保存最佳及最后检查点、训练历史、曲线和最终测试结果。目前三次训练已经完成；以上命令用于复现，不是评估现有模型的必要步骤。训练脚本会检查已有正式实验结果，避免意外重新启动同名实验。

### 6.2 Evaluation and Analysis | 评估与分析

The current repository contains the required evaluation and analysis modules. Before evaluation, ensure that the corresponding run configuration and trusted best checkpoint are available locally. The results directories are now organised by experiment family under `results/baseline/` and `results/regularisation/`.

当前仓库已包含所需评估及分析模块。评估前请确保本地具有对应运行配置和可信的最佳检查点。结果目录现按实验类型组织在 `results/baseline/` 和 `results/regularisation/` 下。

Check the current command-line options before running training or evaluation, particularly the experiment, run and directory arguments. / 运行训练或评估前，请检查当前脚本的命令行参数，尤其是实验名称、运行名称及目录参数。

```bash
python src/train.py --help
python src/evaluate.py --help
python src/analyse.py --help
```

The evaluator supports smoke testing, named runs and validation-only evaluation. Use the matching model configuration for each run. Keep existing results backed up before repeating any experiment.

评估脚本支持冒烟测试、指定实验运行及仅验证集评估。每组实验应使用对应的模型配置。重复实验前应备份已有结果。

### 6.3 Regularisation Experiments | 正则化实验

The six single-method configurations (D1, D2, W1, W2, M1 and M2) listed in Section 3 have completed training and evaluation for seeds 42, 43 and 44. Dropout is applied to the features before the final classifier; Weight Decay is configured through the SGD optimizer; MixUp combines training inputs and their labels using coefficients sampled from a Beta distribution.

第 3 节所列六种单方法配置均已完成三个随机种子的训练与评估。Dropout 应用于最终分类器之前的特征；Weight Decay 通过 SGD 优化器设置；MixUp 使用 Beta 分布采样得到的系数混合训练输入及标签。

### 6.4 Multi-seed Analysis | 多随机种子分析

Examples of analysis commands for the completed experiments / 已完成实验的分析命令示例：

```bash
python src/analyse.py --experiment B0 --results-dir results/baseline
python src/analyse.py --experiment D1 --results-dir results/regularisation/dropout
python src/analyse.py --experiment D2 --results-dir results/regularisation/dropout
python src/analyse.py --experiment W1 --results-dir results/regularisation/weight_decay
python src/analyse.py --experiment W2 --results-dir results/regularisation/weight_decay
python src/analyse.py --experiment M1 --results-dir results/regularisation/mixup
python src/analyse.py --experiment M2 --results-dir results/regularisation/mixup
```

These commands aggregate saved metrics without loading models. Existing summary directories may need to be backed up before regeneration.

以上命令汇总已保存的指标，无需加载模型。重新生成汇总前可能需要备份已有汇总目录。

### 6.5 Visualisation | 结果可视化

The following scripts are available for plotting training curves, generalisation, class-level performance and reliability. Check their input paths and required files before running them.

以下脚本用于绘制训练曲线、泛化性能、类别表现及可靠性图表。运行前请检查输入路径和所需文件。

- `src/plot_training_curves.py`
- `src/plot_reliability.py`
- `src/plot_regularisation_curves.py`
- `src/plot_generalisation.py`
- `src/plot_class_analysis.py`
- `src/plot_regularisation_reliability.py`

The cross-dataset workflow will be documented after implementation. / 跨数据集实验的运行流程将在实现后补充。

---

## 7. Experimental Results | 实验结果

### 7.1 Baseline Training Outputs | 基线训练输出

Each completed baseline run uses the following output structure (seed 42 is shown as an example) / 每个已完成的 Baseline 实验具有以下输出结构（以 seed 42 为例）：

```text
checkpoints/B0_seed42/
├── best.pth
└── last.pth

results/baseline/B0_seed42/
├── config.json
├── history.csv
├── accuracy_curve.png
├── loss_curve.png
└── final_test.json
```

`best.pth` is selected by validation accuracy; `last.pth` retains the last completed epoch and training state. `history.csv` records the epoch-level learning rate, training loss and accuracy, and validation loss and accuracy.

`best.pth` 根据验证集准确率选取；`last.pth` 保存最后完成的训练轮次及训练状态。`history.csv` 记录每轮学习率、训练损失与准确率、验证损失与准确率。

### 7.2 Baseline Evaluation Outputs | 基线评估输出

The following files are generated for each seed after full evaluation / 完整评估后，每个种子生成以下文件：

```text
results/baseline/B0_seed42/evaluation/
├── metrics.json
├── train_predictions.npz
├── val_predictions.npz
├── test_predictions.npz
├── train_calibration_bins.csv
├── val_calibration_bins.csv
├── test_calibration_bins.csv
├── train_confusion_matrix.png
├── val_confusion_matrix.png
├── test_confusion_matrix.png
├── train_reliability.png
├── val_reliability.png
└── test_reliability.png
```

The prediction files contain logits, probabilities, labels and sample indices. `metrics.json` contains split-level metrics, per-class accuracy, confusion matrices, the generalisation gap and evaluation configuration/provenance. Validation-only evaluations use a separate `evaluation_validation/` directory.

预测文件包含 Logits、概率、标签及样本索引。`metrics.json` 包含各数据集指标、各类别准确率、混淆矩阵、泛化差距及评估配置和来源记录。仅验证评估使用单独的 `evaluation_validation/` 目录。

The multi-seed summary is saved to / 多随机种子汇总结果保存至：

```text
results/baseline/B0_evaluation_summary/
├── per_seed.csv
├── mean_std.csv
└── summary.json
```

### 7.3 Regularisation Results | 正则化实验结果

All 18 single-method regularisation runs have been trained and evaluated. Their results are organised under `results/regularisation/dropout/`, `results/regularisation/weight_decay/` and `results/regularisation/mixup/`. Training histories, configurations, evaluation metrics and comparison plots support the analysis.

18 次单方法正则化实验均已完成训练及评估。结果按 Dropout、Weight Decay 和 MixUp 分类保存，训练历史、配置、评估指标及比较图表为结果分析提供支持。

### 7.4 Preliminary Findings | 初步实验发现

**English**

- Dropout showed limited improvement over the baseline under the current implementation.
- Weight Decay improved classification performance and prediction reliability. W2 achieved the highest mean test accuracy and the lowest mean NLL and Brier score among the evaluated configurations.
- MixUp improved test accuracy, but its calibration performance depended on the mixing strength. M1 achieved the lowest mean ECE, while M2 showed average underconfidence despite improved classification accuracy.
- Both Weight Decay and MixUp configurations achieved higher test accuracy than the baseline across the three corresponding training seeds.
- Higher classification accuracy does not necessarily imply better confidence calibration. Accuracy, ECE, NLL and Brier score should therefore be considered together.

**中文**

- 在当前实现方式下，Dropout 相较基线的改善较为有限。
- Weight Decay 改善了分类性能和预测可靠性。W2 在已评估配置中取得最高平均测试准确率及最低平均 NLL 和 Brier Score。
- MixUp 提升了测试准确率，但校准表现受混合强度影响。M1 取得最低平均 ECE，而 M2 虽然提升了分类准确率，却表现出平均欠自信。
- Weight Decay 和 MixUp 的两档配置在三个对应训练随机种子上的测试准确率均高于基线。
- 分类准确率的提升不一定意味着置信度校准的改善，因此应综合考虑 Accuracy、ECE、NLL 和 Brier Score。

These findings are limited to the current ResNet-18 and CIFAR-10 experiments, two strengths per regularisation method and three training seeds. Cross-dataset generalisation has not yet been evaluated.

上述结论仅适用于当前 ResNet-18 与 CIFAR-10 实验、每种正则化方法的两档强度及三个训练随机种子。跨数据集泛化尚未评估。

---

## 8. Project Progress | 项目进度

| Stage / 阶段 | Status / 状态 |
|---|---|
| Project planning / 项目规划 | Completed / 已完成 |
| Environment setup / 环境配置 | Completed for baseline / 基线环境已配置 |
| Baseline implementation / 基线模型实现 | Completed / 已完成 |
| Three-seed baseline training / 三随机种子基线训练 | Completed / 已完成 |
| Baseline evaluation / 基线补充评估 | Completed / 已完成 |
| Baseline statistical analysis / 基线统计分析 | Completed / 已完成 |
| Regularisation implementation and training / 正则化实现与训练 | Completed (18 runs) / 已完成（18 次） |
| Regularisation evaluation and analysis / 正则化评估与分析 | Completed / 已完成 |
| Combination experiments / 组合实验 | To be considered / 待考虑 |
| Interim report / 中期报告 | In progress / 进行中 |
| Cross-dataset evaluation / 跨数据集评估 | Not Started / 未开始 |
| Overall statistical analysis / 整体统计分析 | Not Started / 未开始 |
| Dissertation writing / 论文撰写 | Not Started / 未开始 |

---

## 9. Reproducibility and Notes | 可复现性与注意事项

**English**

To support fair comparisons and reproducibility:

- An independent validation set is used for model selection and hyperparameter tuning.
- Test data is reserved for final evaluation and is not used for hyperparameter tuning.
- Training configurations are kept consistent across experimental conditions wherever appropriate.
- The dataset split seed is fixed at 42, independently of the training seeds.
- Random seeds, software versions and experimental settings are recorded in run configurations and logs.
- Evaluation uses the best validation checkpoint and consistent metric definitions across methods.
- Prediction files are saved to support later metric calculation without repeating inference.
- Large datasets and model checkpoints are kept outside Git. Preserve checkpoints and original run results separately; raw `.npz` prediction archives are also excluded from Git.
- The cross-dataset experiment will use consistent class mappings between CIFAR-9 and STL-9.
- Code and lightweight experimental results should be committed with meaningful messages; retain the actual code and configuration associated with each run.

**中文**

为保证实验比较的公平性和可复现性：

- 使用独立验证集进行模型选择和超参数调整。
- 测试集仅用于最终评估，不用于超参数调优。
- 不同实验组尽可能保持训练配置一致。
- 数据划分种子固定为 42，与训练随机种子相互独立。
- 在运行配置和日志中记录随机种子、软件版本及实验参数。
- 统一使用验证集选出的最佳检查点，并在各方法间保持相同的指标定义。
- 保存预测文件，便于后续计算指标而无需重复推理。
- 不将大型数据集和模型检查点提交到 Git，另行备份模型及原始运行结果；原始 `.npz` 预测归档也不提交至 Git。
- 跨数据集实验中，确保 CIFAR-9 和 STL-9 使用一致的类别映射关系。
- 使用有意义的提交信息记录代码与轻量实验结果，并保留每次实验实际使用的代码和配置。

The baseline evaluation code is based on the original CIFAR-10 data protocol and has been used for completed baseline and regularisation evaluations. Its metric conventions (15 ECE bins, multiclass Brier score and sample standard deviation) are project implementation choices that should be held fixed for formal comparisons.

基线评估代码沿用原始 CIFAR-10 数据协议，已用于完成基线及正则化实验评估。默认 15 个 ECE 分箱、多分类 Brier Score 定义及样本标准差属于本项目的实现选择，应在正式比较中保持一致。

### Version History | 版本记录

| Version | Description / 说明 |
|---|---|
| v0.1 | Baseline training / 基线训练 |
| v0.2 | Baseline evaluation / 基线评估 |
| v0.3 | Regularisation implementation and training / 正则化实现与训练 |
| v0.3.1 | Configurable evaluation and analysis paths / 可配置评估与分析路径 |
| v0.4 | Regularisation evaluation, visualisation and result analysis / 正则化评估、可视化与结果分析 |

### Baseline Source | 基线代码来源

The ResNet implementation is adapted from [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar).

ResNet 实现基于上述开源项目进行适配。

---

## 10. Project Information | 项目信息

**Project Title / 项目名称：** Improving Model Generalisation under Real-World Conditions

**Project Type / 项目类型：** Final Year Project (Empirical)

**Programme / 专业：** BSc (Hons) Computer Science with Artificial Intelligence

**Institution / 学校：** University of Nottingham Ningbo China

**Supervisor / 指导教师：** Dr. Fiseha Berhanu Tesema

**Academic Year / 学年：** 2026–2027
