# OpenPose 人体姿态识别

先完成根目录README中的环境安装。使用BODY_25权重。运行前先完成下方原生程序配置，再与AlphaPose对照。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| experiment.ipynb | 逐格学习与运行 |
| predict.py | 网页入口 |
| images/ | 图片、视频及配套数据 |
| pretrained/ | 预训练模型权重 |
| reference/index.html | 教师参考报告 |
| support/run.py | 命令行入口 |

## 运行方法

在本实验子目录地址栏输入cmd，回车后执行：

```bat
..\.venv\Scripts\python.exe -m notebook --notebook-dir=.
```

打开experiment.ipynb，选择Python 3 CV Pose Lab内核，从第一格按Shift+Enter。若只使用网页，执行：

```bat
..\.venv\Scripts\python.exe predict.py
```

网页地址：http://127.0.0.1:7864。选择样例或上传素材，点击“开始实验”。结束后在启动窗口按Ctrl+C。

命令行与Notebook任选一种运行。以下命令仍在本实验子目录执行：

```bat
..\.venv\Scripts\python.exe support\run.py
```

使用自己的输入时在最后加`--input "完整文件路径"`。视频默认处理完整片段，`--max-frames 30`仅处理前30帧。

Ubuntu使用现有环境的 `python support/run.py` 或 `python predict.py`。

## OpenPose 程序准备

**已有 OpenPose 时优先复用。**在实验根目录配置可执行文件路径：

```bash
python support/configure.py --openpose-bin /path/to/openpose.bin
```

Windows需要另行准备OpenPose官方Windows便携程序，完整解压并保留程序自带的DLL。在**实验根目录**CMD中执行以下命令，示例路径须改成自己解压后的实际位置：

```bat
.venv\Scripts\python.exe support\configure.py --openpose-bin "D:\OpenPose\bin\OpenPoseDemo.exe"
```

随包已有BODY_25权重，但没有预编译Windows程序。必须先完成这项配置，再运行本实验；其余六项不需要OpenPose程序。

**Ubuntu 20.04 或 22.04 新建 CPU 环境：**先由管理员确认软件源与系统发行版一致，再安装以下依赖。

```bash
sudo apt-get update
sudo apt-get install build-essential cmake libopencv-dev libprotobuf-dev protobuf-compiler libgoogle-glog-dev libgflags-dev libhdf5-dev libboost-system-dev libboost-thread-dev libboost-filesystem-dev libatlas-base-dev libopenblas-dev libleveldb-dev liblmdb-dev libsnappy-dev
bash support/build_openpose_cpu.sh
```

这段脚本从随包源码构建 CPU 版，已设置不重复下载权重。NVIDIA GPU 版需按 OpenPose 官方安装说明匹配 CUDA 与 Caffe；不把 Python 中能用 CUDA 当作 OpenPose 已完成配置。



## 结果与提交

运行结束后打开 `results/本次时间/index.html`。提交完整结果目录、运行后的Notebook和分析。原理、对比练习及思考题见指导书。

本项实现位于共用 `support/engine.py` 的 `openpose()`。权重与素材来源见根目录 `support/SOURCES.md`。
