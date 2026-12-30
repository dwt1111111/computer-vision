# 第二次作业源码

## 运行准备

在本目录执行 `python -m pip install -r requirements.txt`，新建 `image` 文件夹，按下面的任务放入第二次上机附件中的图片。两组实验可以独立运行。

| 实验 | 原始文件 | 运行命令 |
| --- | --- | --- |
| SIFT 图像拼接 | `in1.png`、`in2.png` | `python stitch.py` |
| 滤波、边缘检测与特征匹配 | `rice.png`、`noise.png`、`lena.png`、`Eiffel_1.jpg`、`Eiffel_2.jpg` | `python run_tasks.py` |

## 图像拼接

[stitch.py](stitch.py) 提取 SIFT 特征，按最近邻距离比值 0.75 筛选匹配，再用 RANSAC 估计单应矩阵，最后在重叠区域按距图像边界的距离加权融合。程序在 `results/` 生成匹配图、拼接图及 `stitch_stats.json`。

## 其余 11 项练习

[run_tasks.py](run_tasks.py) 使用 [common.py](common.py) 读取素材并生成对比图。

- 01 至 04 覆盖二维卷积、均值、高斯和中值滤波。
- 05 至 09 使用 Roberts、Prewitt、Sobel、Laplacian 算子并比较结果。
- 10 使用 PythonSIFT 查看关键点、描述子、高斯图和差分图。
- 11 在两张铁塔照片上比较交叉检验和最近邻距离比值检验。

对比图、练习代码片段和统计结果保存在 `results/`。课程原图和运行结果保留在本地，未随源码上传。

## 参考实现

[pysift.py](pysift.py) 来自 Russell Islam 的 [PythonSIFT](https://github.com/rmislam/PythonSIFT)，保留 [MIT 许可及署名](PythonSIFT_LICENSE.txt)。
