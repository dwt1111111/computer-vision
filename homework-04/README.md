# 计算机视觉 第四次作业源码

| 练习 | Python 入口 | 主要内容 |
| --- | --- | --- |
| 一 | [二维 Mean Shift](task1.py) | 比较邻域半径及新增样本对聚类中心的影响 |
| 二 | [三维 Mean Shift](task2.py) | 比较样本标准差、带宽，并完成图像分割选做题 |
| 三 | [SLIC 超像素](task3.py) | 比较超像素数量、紧致度与迭代过程 |
| 四 | [Canny 边缘检测](task4.py) | 展示处理步骤、平滑参数和双阈值的影响 |
| 五 | [转置卷积](task5.py) | 比较步长、卷积核大小及权重对输出矩阵的影响 |
| 六 | [FCN 示例片段](task6_example.py) | 在课程 Notebook 中构建、训练和评估三种 FCN |

## 运行练习一至五

在 homework-04 目录下用 Python 3.13 的独立环境运行。以下命令可按题目单独执行，安装依赖只需一次。

```bash
python -m pip install -r requirements.txt
python task1.py
python task2.py
python task3.py
python task4.py
python task5.py
```

[common.py](common.py) 负责读取文件和绘图。[reference](reference) 收录课程参考包中的 slic.py 和三张输入图。图像保存在 figures 目录，数值保存在 t1.json 至 t5.json。中文图表默认使用微软雅黑。练习二固定随机种子为 42，练习五采用 Keras 的 PyTorch 后端。

## 练习六

报告中的分割图和曲线来自课程讲义。示例片段配合 [Keras-FCN](https://github.com/kevinddchen/Keras-FCN) 的课程适配版 train-2.ipynb 使用，需要单独的 TensorFlow 环境。先用 data.ipynb 生成 TFRecord，再结合 Notebook 中的数据解析、预处理、VGG16 权重加载和评估单元使用。map_func、train_ds、val_ds 和 image_batch 由对应单元提供。切换模型时需同步修改日志和权重文件名。仓库不包含训练集和模型权重。
