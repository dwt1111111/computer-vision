# 计算机视觉 第五次作业源码

本目录收录四道练习的 Python 源码和报告用的小样本。按原压缩包名称保留项目目录。大型预训练权重、训练集和运行产物未提交。

## 运行准备

课程参考环境为 Python 3.10。三个 PyTorch 项目分别使用 torch 2.2.2、torchvision 0.17.2、numpy 1.26.4，并按项目安装所需依赖。YOLO v3 还需要 opencv-python 4.11.0.86、imgaug 0.4.0 和 lxml 5.3.0。Mask R-CNN 请使用独立环境。

以下命令均从 homework-05 目录执行。每条命令单独运行，按需从同名课程压缩包恢复对应权重。

### 练习一 Faster R-CNN

将官方权重放在 `src/py-faster-rcnn-master/course_support/weights/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth`，执行 `python run_models.py faster`。脚本为两张演示图建立无标注清单，阈值为 0.7，检测图保存在 course_predictions 目录。训练时须另备真实 COCO 标注并使用课程脚本的 --mode train 参数。

### 练习二 Mask R-CNN

建议安装 tensorflow 2.10.1、keras 2.10.0、numpy 1.23.5、h5py 3.7.0、scikit-image 0.19.3、imgaug 0.4.0、opencv-python、matplotlib、scipy 和 Pillow。恢复 `src/Mask_RCNN-master/mask_rcnn_coco.h5` 后运行三图推理。第二条命令用于合成图形训练。

```bash
python src/Mask_RCNN-master/course_support/run_inference.py
python src/Mask_RCNN-master/course_support/run_shapes_training_validation.py
```

报告中此题的结果取自课程指导书，本机未执行 TensorFlow 项目。

### 练习三 YOLO v3

将权重放在 `src/yolo_v3-master/weights/yolov3.weights`，执行 `python run_models.py v3`。结果写入 course_support/outputs。执行 `python run_models.py v3train` 可用随机数据验证单批训练和重载，无需预训练权重。真实 CVAT 训练请给 run_dataset_train_one_batch.py 提供 --images-dir 和 --annotation 参数。

### 练习四 YOLO v1（选做）

执行 `python run_models.py v1`。使用内置 9000.png 样本计算前向损失。demo_labelled.png 画出真实标注框。完整训练还需要补充训练集。

## 源码来源

课程提供的教学迁移版和修订版源码源自 [Faster R-CNN](https://github.com/rbgirshick/py-faster-rcnn)、[Mask R-CNN](https://github.com/akTwelve/Mask_RCNN)、[YOLO v3](https://github.com/ydixon/yolo_v3) 和 [YOLO v1](https://github.com/willjhliang/yolo)。练习一仅收录独立 PyTorch 教学实现。run_models.py 是报告配套启动脚本。
