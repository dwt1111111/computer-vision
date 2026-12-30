# 计算机视觉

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
