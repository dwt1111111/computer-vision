# 计算机视觉

## 第一次作业源码

[运行说明](homework-01/README.md) · [依赖清单](homework-01/requirements.txt)

[图像基础操作与变换](homework-01/run.py) 包括图像读写、通道处理、灰度与几何变换、图像融合和视频读取。

## 第二次作业源码

[运行说明](homework-02/README.md) · [依赖清单](homework-02/requirements.txt)

| 实验 | 代码入口 |
| --- | --- |
| SIFT 特征匹配、几何筛选与双图拼接 | [stitch.py](homework-02/stitch.py) |
| 滤波、边缘检测、PythonSIFT 与图像匹配 | [run_tasks.py](homework-02/run_tasks.py) |

## 第三次作业源码

[运行说明](homework-03/README.md) · [依赖清单](homework-03/requirements.txt)

| 类型 | 练习 | 代码入口 |
| --- | --- | --- |
| 必做 | 视觉词袋模型图像分类 | [run_reference_bow.py](homework-03/run_reference_bow.py) |
| 必做 | LeNet 手写数字识别 | [train_lenet_main.py](homework-03/train_lenet_main.py) |
| 必做 | CIFAR100 ResNet18 图像分类 | [train_cifar.py](homework-03/train_cifar.py) |
| 课后作业，单独提交 | SIFT、ORB 与联合特征比较 | [bow_experiment.py](homework-03/bow_experiment.py) |
| 选做 | LeNet 网络结构对比 | [train_lenet.py](homework-03/train_lenet.py) |

配套提供单图预测、红色笔画预处理、模型导出和本机识别网页，具体命令见第三次作业目录。

## 第四次作业源码

[运行说明与依赖](homework-04/README.md)

| 练习 | Python 入口 | 主要内容 |
| --- | --- | --- |
| 一 | [二维 Mean Shift](homework-04/task1.py) | 比较邻域半径及新增样本对聚类中心的影响 |
| 二 | [三维 Mean Shift](homework-04/task2.py) | 比较样本标准差、带宽，并完成图像分割选做题 |
| 三 | [SLIC 超像素](homework-04/task3.py) | 比较超像素数量、紧致度与迭代过程 |
| 四 | [Canny 边缘检测](homework-04/task4.py) | 展示处理步骤、平滑参数和双阈值的影响 |
| 五 | [转置卷积](homework-04/task5.py) | 比较步长、卷积核大小及权重对输出矩阵的影响 |
| 六 | [FCN 示例片段](homework-04/task6_example.py) | 在课程 Notebook 中构建、训练和评估三种 FCN |

## 第五次作业源码

[运行说明](homework-05/README.md) · [报告配套运行脚本](homework-05/run_models.py)

| 练习 | Python 入口 | 主要内容 |
| --- | --- | --- |
| 一 | [Faster R-CNN](homework-05/src/py-faster-rcnn-master/course_support/fasterrcnn_course.py) | 读取 COCO 标注，检测车辆、行人和猫 |
| 二 | [Mask R-CNN](homework-05/src/Mask_RCNN-master/course_support/run_inference.py) | 实例分割与 Shapes 训练 |
| 三 | [YOLO v3](homework-05/src/yolo_v3-master/course_support/run_inference.py) | 多尺度检测与单批训练 |
| 四（选做） | [YOLO v1](homework-05/src/05-YOLOv1/demo_cpu.py) | 网格编码、前向损失与真实标签绘制 |

## 第六次作业源码

四个练习按上机指导书的顺序放在 [homework-06](homework-06) 目录下。

| 练习 | 代码入口 | 主要内容 |
| --- | --- | --- |
| 一 | [车辆检测](homework-06/01-vehicle-detection/vehicle-detection.ipynb) | 提取 HOG 与颜色特征，训练线性 SVM，合并多尺度滑窗结果 |
| 二 | [Viola–Jones](homework-06/02-viola-jones/viola-jones.ipynb) | 计算积分图和 Haar 特征，训练 AdaBoost 级联分类器 |
| 三 | [FaceNet 比对](homework-06/03-facenet/src/compare.py) · [MTCNN 裁剪](homework-06/03-facenet/src/align/align_dataset_mtcnn.py) | 计算人脸特征距离，检测并裁剪合照中的多张人脸 |
| 四 | [RetinaFace](homework-06/04-retinaface/detect.py) | 在 CPU 上检测人脸框和五个关键点 |

### 运行准备

各练习使用独立环境。从对应练习目录启动 Jupyter 或执行脚本。仓库保留课程源代码，已清空 Notebook 的历史输出。数据、样图、视频和模型权重需从课程资料另行放入。

1. **车辆检测**　按本目录的 requirements.txt 配置依赖。放入 vehicles.zip、non-vehicles.zip、test_images、test_video.mp4 和 project_video.mp4，按顺序执行 Notebook。处理长视频时设置 RUN_PROJECT_VIDEO = True。
2. **Viola–Jones**　准备 images/solvay-conference.jpg。安装 NumPy、Pillow、requests、joblib、scikit-learn、matplotlib、seaborn、numba 和 Jupyter。原始代码使用旧版 Pillow 接口。新版环境按指导书第 6 至 7 页替换 Image.ANTIALIAS，并移除指定的五处 @jit。
3. **FaceNet**　按指导书第 11 至 13 页配置 TensorFlow 1.x 和 SciPy 1.2.1，恢复 src/align 下的 det1.npy、det2.npy、det3.npy，以及 models 下的 20180402-114759 模型和 data/images 样图。运行多人脸脚本时将 src 加入 PYTHONPATH。
4. **RetinaFace**　安装 PyTorch、torchvision、NumPy、OpenCV、matplotlib 和 SciPy。恢复 curve/test.jpg 和 weights/mobilenet0.25_Final.pth，执行下面的命令，检测图写入当前目录的 test.jpg。

```bash
python detect.py --cpu --network mobile0.25 --trained_model weights/mobilenet0.25_Final.pth
```

### 源码来源

本作业整理自课程提供的练习包和原始 Viola–Jones Notebook。相关上游项目包括 [vehicle-detection](https://github.com/tatsuyah/vehicle-detection)、[FaceNet](https://github.com/davidsandberg/facenet) 和 [Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface)。各项目的原有版权和许可声明保留在相应目录或源文件中。

## 第七次作业源码

[运行说明](homework-07/README.md) · [共用算法](homework-07/support/engine.py) · [依赖清单](homework-07/requirements.txt)

| 练习 | Notebook | Python 入口 |
| --- | --- | --- |
| 01 | [AlphaPose 人体姿态识别](homework-07/01_alphapose/experiment.ipynb) | [run.py](homework-07/01_alphapose/support/run.py) |
| 02 | [OpenPose 人体姿态识别](homework-07/02_openpose/experiment.ipynb) | [run.py](homework-07/02_openpose/support/run.py) |
| 03 | [I3D 人体行为识别](homework-07/03_i3d/experiment.ipynb) | [run.py](homework-07/03_i3d/support/run.py) |
| 04 | [Optical Flow 光流](homework-07/04_optical_flow/experiment.ipynb) | [run.py](homework-07/04_optical_flow/support/run.py) |
| 05 | [Kalman Filter 卡尔曼滤波](homework-07/05_kalman_filter/experiment.ipynb) | [run.py](homework-07/05_kalman_filter/support/run.py) |
| 06 | [人体关节点卡尔曼跟踪](homework-07/06_body_joint_kalman/experiment.ipynb) | [run.py](homework-07/06_body_joint_kalman/support/run.py) |
| 07 | [YOLOv5 与 Deep SORT](homework-07/07_yolov5_deepsort/experiment.ipynb) | [run.py](homework-07/07_yolov5_deepsort/support/run.py) |
