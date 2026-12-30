# AlphaPose 人体姿态识别

先完成根目录README中的环境安装。使用FastPose ResNet50 COCO-17权重和共用YOLOv5s检测器。比较遮挡、尺度对关键点的影响。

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

网页地址：http://127.0.0.1:7863。选择样例或上传素材，点击“开始实验”。结束后在启动窗口按Ctrl+C。

命令行与Notebook任选一种运行。以下命令仍在本实验子目录执行：

```bat
..\.venv\Scripts\python.exe support\run.py
```

使用自己的输入时在最后加`--input "完整文件路径"`。视频默认处理完整片段，`--max-frames 30`仅处理前30帧。

Ubuntu使用现有环境的 `python support/run.py` 或 `python predict.py`。

## 结果与提交

运行结束后打开 `results/本次时间/index.html`。提交完整结果目录、运行后的Notebook和分析。原理、对比练习及思考题见指导书。

本项实现位于共用 `support/engine.py` 的 `alphapose()`。权重与素材来源见根目录 `support/SOURCES.md`。
