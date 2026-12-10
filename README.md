# 基于智能手机多传感器数据的人体活动识别与行为特征分析

## 1. 项目简介

本项目基于 UCI Human Activity Recognition Using Smartphones（UCI HAR）公开数据集，使用智能手机加速度计和陀螺仪提取的特征，对人体日常活动进行分类识别。

项目主要完成数据读取与预处理、活动类别分布分析、特征相关性分析、不同特征子集比较、PCA 降维实验，以及多种传统机器学习模型的训练与评价。

## 2. 数据集介绍

数据集包含 30 名受试者的活动记录，共 10,299 个样本，每个样本包含 561 维特征。实验使用数据集提供的训练集和测试集：

- 训练集：7,352 个样本
- 测试集：2,947 个样本
- 活动类别：6 类

具体活动类别如下：

| 标签 | 活动 |
|---|---|
| WALKING | 步行 |
| WALKING_UPSTAIRS | 上楼 |
| WALKING_DOWNSTAIRS | 下楼 |
| SITTING | 坐姿 |
| STANDING | 站立 |
| LAYING | 躺卧 |

数据集来源：[UCI Machine Learning Repository - Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

## 3. 实验内容

本项目主要包括以下实验：

1. **活动分布分析**：统计并绘制六类人体活动的样本数量分布。
2. **特征相关性分析**：计算训练集前 40 个特征的相关系数，并绘制相关性热力图。
3. **特征子集比较**：分别使用全部特征、加速度计相关特征和陀螺仪相关特征进行实验。
4. **PCA 降维实验**：在标准化后使用 PCA，将累计解释方差设置为 95%，再进行分类。
5. **分类模型比较**：使用逻辑回归（Logistic Regression）、随机森林（Random Forest）和支持向量机（SVM）进行分类。
6. **模型评价与可视化**：计算准确率、加权精确率、加权召回率和加权 F1 值，并生成分类报告、混淆矩阵及特征重要性图。

全部特征、加速度计特征、陀螺仪特征和全部特征结合 PCA 四种实验设置，分别与三种分类模型组合，形成最多 12 组实验。

## 4. 环境依赖

建议使用 Python 3.9 或更高版本。项目依赖以下 Python 库：

- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn

安装依赖：

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## 5. 项目文件结构

首次运行后，项目目录大致如下：

```text
UCI-HAR/
├── KeyW_UCI_HAR.py          # 主实验程序
├── README.md                # 项目说明文件
├── data/                    # 数据集存放目录（程序自动创建）
│   ├── uci_har.zip          # 自动下载的数据集压缩包
│   └── UCI HAR Dataset/     # 解压后的数据集
└── UCI_HAR_results/         # 实验结果输出目录（程序自动创建）
    ├── activity_distribution.png
    ├── feature_correlation.png
    ├── feature_importance.png
    ├── top_feature_importance.csv
    ├── model_comparison.csv
    ├── model_comparison.png
    ├── best_model_classification_report.txt
    ├── best_confusion_matrix.png
    └── pca_variance.png
```

说明：`data/` 和 `UCI_HAR_results/` 目录会在程序运行时自动创建。数据集不存在时，程序会尝试从 UCI 官方地址下载并解压，无需手动准备数据文件。首次运行需要能够访问网络。

## 6. 运行方法

### 第一步：下载项目

将本仓库克隆到本地：

```bash
git clone https://github.com/你的用户名/你的仓库名.git
```

也可以在 GitHub 仓库页面点击 **Code → Download ZIP**，下载后解压。

### 第二步：安装依赖

进入项目目录，在终端执行：

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### 第三步：运行程序

确保终端当前路径位于项目目录下，执行：

```bash
python KeyW_UCI_HAR.py
```

程序将自动检查数据集；如果本地尚无数据集，则尝试下载并解压 UCI HAR 数据集。随后完成模型训练、测试集评价和结果图表生成。

### 第四步：查看实验结果

程序运行结束后，可在 `UCI_HAR_results/` 文件夹中查看生成的图表、CSV 结果和分类报告。

## 7. 输出结果说明

| 文件名 | 内容 |
|---|---|
| activity_distribution.png | 六类活动样本分布图 |
| feature_correlation.png | 前 40 个特征的相关性热力图 |
| model_comparison.csv | 不同实验设置和模型的评价指标 |
| model_comparison.png | 不同模型及特征设置的加权 F1 值比较图 |
| feature_importance.png | 随机森林前 20 个重要特征图 |
| top_feature_importance.csv | 随机森林前 20 个重要特征数据 |
| best_model_classification_report.txt | 最优实验模型的分类报告 |
| best_confusion_matrix.png | 最优实验模型的混淆矩阵 |
| pca_variance.png | PCA 累计解释方差曲线 |

## 8. 实验评价指标

项目使用以下指标评价模型分类效果：

- Accuracy：准确率
- Precision：精确率（加权）
- Recall：召回率（加权）
- F1-score：F1 值（加权）

此外，通过混淆矩阵观察不同活动类别之间的分类情况，并利用随机森林特征重要性分析特征贡献。

## 9. 注意事项

1. 请确保运行环境能够访问 UCI 数据集下载地址；首次运行时需要联网下载数据。
2. 请不要随意修改 UCI HAR 数据集原有的训练集和测试集文件结构。
3. 实验结果保存在 `UCI_HAR_results/` 文件夹中，重复运行会更新同名结果文件。
4. 本项目使用数据集提供的训练集和测试集，不在程序中重新随机划分数据。
5. 如需重新运行实验，可保留或删除结果目录；程序会自动创建所需输出目录。

## 10. 参考资料

Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A Public Domain Dataset for Human Activity Recognition Using Smartphones. *21th European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN)*.

UCI Machine Learning Repository: [Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

---

本项目用于课程论文实验与学习交流。
