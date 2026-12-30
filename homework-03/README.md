# 第三次作业源码

本目录对应《计算机视觉上机3》，包含视觉词袋模型、LeNet 手写数字识别、CIFAR100 ResNet18 分类，以及单独提交的课后作业和选做程序。

## 题目与代码

| 类型 | 题目 | Python 入口 |
| --- | --- | --- |
| 必做 | 视觉词袋参考项目运行 | `run_reference_bow.py` |
| 课后作业，单独提交 | SIFT、ORB 与联合特征比较 | `bow_experiment.py` |
| 必做 | LeNet 训练与独立测试 | `train_lenet_main.py` |
| 选做 | LeNet 新增卷积层对比 | `train_lenet.py` |
| 必做 | CIFAR100 训练与独立测试 | `train_cifar.py`、`resnet18_model.py` |
| 配套 | 单张图片预处理与预测 | `predict_image.py` |
| 配套 | 导出 LeNet 网页模型 | `export_lenet.py` |
| 配套 | 红色手写照片笔画分离 | `preprocess_red_digit.py` |

## 先安装依赖

以下命令均在 `homework-03` 目录运行。建议使用独立虚拟环境。

```bash
python -m pip install -r requirements.txt
```

数据集、个人照片、训练权重和运行结果在本地生成或自行放入。`data/`、`bow/`、`runs/` 已加入忽略列表。

## 练习一 视觉词袋

先获取指导书使用的参考项目及其原始训练、测试划分：

```bash
git clone https://github.com/gurkandemir/Bag-of-Visual-Words.git bow
python run_reference_bow.py
```

程序调用 `bow/Code Files/BoW.py`，使用 50 个视觉词和线性 SVM，适配新版 OpenCV 的 SIFT 接口并保存图像。训练集为 807 张；参考项目会跳过没有 SIFT 描述子的测试图。

课后作业单独运行：

```bash
python bow_experiment.py
```

在同一划分上比较 SIFT、ORB 和两者拼接。词典与标准化只在训练集拟合；无描述子图像保留为零直方图。指标与混淆图保存到 `runs/bow/`。

## 练习二 LeNet

```bash
python train_lenet_main.py
```

首次自动下载 MNIST。基础模型采用 tanh、平均池化和 400→120→84→10 全连接层，使用 Adam，训练 5 轮，随后评估独立的 10000 张测试图。模型和图表位于 `runs/lenet/`。

原课程的前 5000 张验证图与训练集重叠，代码保留这一课程流程；报告成绩应使用独立测试指标。

选做结构对比：

```bash
python train_lenet.py
```

依次训练基础模型和新增 3×3 卷积层的模型，其他配置相同，各自保存权重、曲线、混淆矩阵与测试指标。

手写照片预测：

```bash
python predict_image.py --task lenet --image "自己的照片.jpg" --mode auto
python predict_image.py --task lenet --image "MNIST示例.png" --mode raw
```

红色笔画的补充处理：

```bash
python preprocess_red_digit.py --image "红色手写照片.jpg"
```

## 练习三 CIFAR100

```bash
python train_cifar.py
```

首次自动下载 CIFAR100。先进行 128 张训练图和 128 张测试图的流程检查，再重新初始化模型，在完整训练集上训练并评估完整测试集。网络使用 CIFAR 版 ResNet18。指标、曲线、权重和混淆统计保存在 `runs/cifar/`。

```bash
python predict_image.py --task cifar --image "物体照片.jpg"
```

预测输出前五个类别与概率，使用与测试一致的 RGB、32×32 缩放和通道标准化。模型只能从 CIFAR100 的 100 类中选择。

## 配套识别网页

先完成相应训练，再执行：

```bash
python -m pip install -r requirements-web.txt
python export_lenet.py
python prepare_web.py
```

分别启动两个本机页面：

```bash
python lenet/lenet/predict.py --no-browser
python cifar100/predict.py --no-browser
```

浏览器打开 `http://127.0.0.1:7861`（LeNet）或 `http://127.0.0.1:7862`（CIFAR100），选择本地模型后上传图片。运行窗口中按 Ctrl+C 退出。LeNet 网页使用 Keras 的 PyTorch 后端；导出时会校验与原 PyTorch 模型的概率一致。

`lenet/lenet/train.ipynb` 为课程提供的原始 TensorFlow Notebook，已清空运行输出；它需要单独安装 TensorFlow 与 Jupyter。本次报告配套训练入口为上面的 PyTorch 脚本。

## 源码来源

- 课程资料：《计算机视觉上机3》与提供的 `lenet.zip`，包含原始 LeNet Notebook、网页与结果导出辅助代码。
- 视觉词袋参考项目：<https://github.com/gurkandemir/Bag-of-Visual-Words>。
- CIFAR ResNet18 结构参考：<https://github.com/weiaicunzai/pytorch-cifar100/blob/master/models/resnet.py>；`resnet18_model.py` 为相应结构的精简实现。
- MNIST 与 CIFAR100 由 torchvision 对应数据集接口读取，沿用官方划分。
