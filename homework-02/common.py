from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'image'
OUT = ROOT / 'results'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
cv2.setRNGSeed(42)

def read(name, gray=False):
    flag = 0 if gray else 1
    image = cv2.imdecode(np.fromfile(DATA / name, np.uint8), flag)
    if image is None:
        raise FileNotFoundError(name)
    return image

def save(name, images, titles, cols=2):
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols,
        figsize=(5 * cols, 4.4 * rows), squeeze=False)
    for ax, image, title in zip(axes.flat, images, titles):
        view = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) \
            if image.ndim == 3 else image
        ax.imshow(view, cmap='gray', vmin=0, vmax=255)
        ax.set_title(title, fontsize=13)
    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(OUT / (name + '.png'), dpi=180,
                bbox_inches='tight', facecolor='white')
    plt.close(fig)
