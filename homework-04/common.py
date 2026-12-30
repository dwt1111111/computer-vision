from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
ROOT = Path(__file__).resolve().parent
REF = ROOT / 'reference'
FIG = ROOT / 'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'], 'axes.unicode_minus':False, 'font.size':10})
def find(name): return next(REF.rglob(name))
def save(name):
    plt.savefig(FIG / (name+'.png'), dpi=170, bbox_inches='tight')
    plt.close()
def grid(items, name, cols=3):
    rows=(len(items)+cols-1)//cols
    fig, axes=plt.subplots(rows, cols, figsize=(10,3.2*rows), squeeze=False)
    for ax,(title,img) in zip(axes.flat,items):
        ax.imshow(img,cmap='gray'); ax.set_title(title); ax.axis('off')
    for ax in list(axes.flat)[len(items):]: ax.axis('off')
    fig.tight_layout(); save(name)
def record(name,obj):
    (ROOT/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
