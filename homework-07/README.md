# 计算机视觉第七次作业源码

运行前将课程压缩包中的样例、数据和权重按原目录结构补齐，包括各实验的 images、pretrained、共享的 support/pretrained、Deep SORT 的 embedder/weights 和 Kalman 的 CSV 文件。最方便的方式是先解压课程包，再把本目录覆盖到解压后的同名文件上。Notebook 已清空历史输出。下文为课程包原说明，教师参考结果需从原包查看。

## 人体姿态与跟踪上机实验

先打开《计算机视觉上机 7.pdf》。命令在Windows命令提示符中逐条执行，不要双击Python文件。

## 文件夹怎么用

| 文件 | 用途 |
| --- | --- |
| 七个实验的 experiment.ipynb | 逐格阅读与运行实验 |
| 七个实验的 predict.py | 启动网页，选择样例或上传素材 |
| 各实验的 images/ | 可直接使用的图片、视频或关键点；实验05无需此目录 |
| 实验01至03的 pretrained/ | 实际使用的姿态或动作模型权重 |
| 各实验的 reference/index.html | 可离线打开的教师参考报告 |
| 各实验的 support/ | 命令行入口和本项支持文件 |
| 根目录 support/ | 共用算法、网页、上游代码与共享权重 |
| requirements.txt | 共用依赖清单 |

本人运行后才会出现results/。本包使用预训练推理与传统算法，不需要完整训练集。模型和素材来源见 `support/SOURCES.md`。保持整个实验包的目录结构。

## 第一步 安装环境

完整解压实验包，在同时包含指导书、requirements.txt和七个实验目录的这一层打开CMD。每条命令执行结束后再继续。环境只装一次。安装依赖需要联网，随包模型权重不用再下载。

### Windows 普通电脑

安装 Python 3.10 64 位和 Visual C++ X64 运行库。在本目录的资源管理器地址栏输入 `cmd`，回车后逐条执行：

```bat
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name cv-pose-lab --display-name "Python 3 CV Pose Lab"
```

这条分支使用 CPU，视频可能较慢。OpenPose 还需配置其原生程序；先做其余实验或直接查看 OpenPose 教师参考。

### Ubuntu 与 NVIDIA 显卡

在本实验根目录打开终端，使用 Python 3.10：

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --sys-prefix --name cv-pose-lab --display-name "Python 3 CV Pose Lab"
```

系统需已有兼容的 NVIDIA 驱动。OpenPose 的原生程序另行准备；Python CUDA 环境不能替代 OpenPose 的 Caffe 编译环境。

安装完成后运行 ` .venv\Scripts\python.exe -m pip check `，确认没有依赖冲突。Ubuntu使用 `.venv/bin/python -m pip check`。

## 第二步 运行实验

| 目录 | 内容 | 网页端口 |
| --- | --- | --- |
| 01_alphapose | AlphaPose 人体姿态识别 | 7863 |
| 02_openpose | OpenPose 人体姿态识别 | 7864 |
| 03_i3d | I3D 人体行为识别 | 7865 |
| 04_optical_flow | Optical Flow 光流 | 7866 |
| 05_kalman_filter | Kalman Filter 卡尔曼滤波 | 7867 |
| 06_body_joint_kalman | 人体关节点卡尔曼跟踪 | 7868 |
| 07_yolov5_deepsort | YOLOv5 与 Deep SORT | 7869 |

在实验根目录执行下面的命令，打开experiment.ipynb，选择Python 3 CV Pose Lab内核，从第一格按Shift+Enter，最后Ctrl+S保存：

```bat
.venv\Scripts\python.exe -m notebook --notebook-dir=01_alphapose
```

做其他实验时替换目录名。OpenPose需先按02_openpose/README.md配置原生程序。每项的详细步骤和分析要求见指导书。

## 第三步 使用网页

进入对应实验子目录，在地址栏输入cmd并回车。例如进入01_alphapose后运行：

```bat
..\.venv\Scripts\python.exe predict.py
```

浏览器打开对应端口，选择样例或上传素材，点击“开始实验”。保持启动窗口打开，结束按Ctrl+C。实验05选择原作者Notebook，不上传视频。


## 第四步 提交结果

提交运行后的Notebook、本人完整results时间目录及简短分析，记录输入、设备、耗时和参数。reference是教师参考。复制报告时保留整个目录。

命令行入口放在各实验的support/run.py。例如在根目录执行 `.venv\Scripts\python.exe 01_alphapose\support\run.py`；Ubuntu把解释器替换成自己的环境路径，并使用正斜杠。
