"""Supplement for the supplied red-ink photograph, not general MNIST scoring."""
from pathlib import Path
import argparse
import numpy as np,cv2
from PIL import Image
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description='提取红色手写数字笔画')
parser.add_argument('--image',required=True,help='自己的手写数字照片')
parser.add_argument('--output',default=str(root/'runs/lenet/handwritten-red.png'))
args=parser.parse_args()
path=Path(args.image)
rgb=np.asarray(Image.open(path).convert('RGB')).astype(np.float32)
# Gray printing has similar R/G/B; red strokes have a positive red excess.
red=np.maximum(rgb[:,:,0]-np.maximum(rgb[:,:,1],rgb[:,:,2])-18,0)
red=(red/max(float(red.max()),1)*255).astype(np.uint8)
_,mask=cv2.threshold(red,40,255,cv2.THRESH_BINARY)
count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
index=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
red[labels!=index]=0
x,y,w,h=stats[index,:4]
crop=Image.fromarray(red[y:y+h,x:x+w])
scale=20/max(w,h)
crop=crop.resize((max(1,round(w*scale)),max(1,round(h*scale))),Image.Resampling.LANCZOS)
out=Image.new('L',(28,28),0)
out.paste(crop,((28-crop.width)//2,(28-crop.height)//2))
target=Path(args.output)
target.parent.mkdir(parents=True,exist_ok=True)
out.save(target)
print('Saved color-isolated 28x28 input',flush=True)
