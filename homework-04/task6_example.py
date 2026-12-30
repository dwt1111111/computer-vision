# 讲义配套项目代码示例：在 Keras-FCN 项目根目录使用。
from pathlib import Path
import os, pickle
import tensorflow as tf
from tensorflow import keras
import models

required = ['data/images_mat', 'data/labels_mat',
            'data/train_mat.txt', 'data/train_png.txt',
            'data/val_mat.txt']
for path in required:
    print(path, Path(path).exists())
# 先运行 data.ipynb 生成 TFRecord。
# map_func 及训练管道沿用 train-2.ipynb 的数据解析单元。
train_dataset = tf.data.TFRecordDataset(
    'data/train.tfrecords').map(map_func)
val_dataset = tf.data.TFRecordDataset(
    'data/val.tfrecords').map(map_func)
base = models.vgg16(l2=1e-6, dropout=0.2)
# 按原 notebook 的映射单元加载并转换 VGG16 预训练参数。
fcn32 = models.fcn32(base, l2=1e-6)
fcn16 = models.fcn16(base, fcn32, l2=1e-6)
fcn8 = models.fcn8(base, fcn16, l2=1e-6)

# 在原 notebook 完成预处理、batch=16 的管道构建后使用。
model = fcn32  # 分别替换为 fcn16 和 fcn8
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss=models.crossentropy,
    metrics=[models.pixelacc,
             models.MyMeanIoU(num_classes=21, name='meanIoU')])
# train_ds 和 val_ds 是原 notebook 最终的批量数据管道。
history = model.fit(train_ds, validation_data=val_ds, epochs=5)
os.makedirs('weights', exist_ok=True)
os.makedirs('logs', exist_ok=True)
model.save_weights('weights/fcn32_5.weights.h5')
with open('logs/fcn32_5', 'wb') as file:
    pickle.dump(history.history, file)
metrics = model.evaluate(val_ds, return_dict=True)
print(metrics)
# 原 Evaluate 单元负责 rider.jpg 的预处理和标签着色。
probability = model.predict(image_batch)
prediction = probability.argmax(axis=-1)
