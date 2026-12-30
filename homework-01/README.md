# 第一次作业源码

[run.py](run.py) 包含图像读写、压缩与保存、像素和区域操作、通道拆分与合并、灰度与伽马变换、平移、旋转、镜像、缩放插值、仿射变换、图像融合和视频读取。

## 运行

在本目录新建 `image` 文件夹，放入第一次上机的 6 张原始图片。文件名为 `2.png`、`fusion1.png`、`fusion2.png`、`lena.png`、`pout.tif`、`rice.png`。保留原图尺寸，像素与区域练习会用到固定坐标。

```bash
python -m pip install -r requirements.txt
python run.py
```

程序会在本目录生成 `运行结果报告.html`，并在 `results/` 中保存处理图、对比图、视频及验证记录。默认用猫图生成 24 帧演示视频，再逐帧读取。

- 运行 `python run.py --interactive` 可练习按键保存。按 S 键保存，按 Esc 键退出。
- 运行 `python run.py --video "视频路径"` 可额外读取本地视频。

课程原图和运行结果保留在本地，未随源码上传。
