"""Local inference matching the supplied web preprocessing."""
from pathlib import Path
import argparse,json
import numpy as np,torch
from PIL import Image,ImageOps
from train_lenet_main import LeNet
from resnet18_model import resnet18
ROOT=Path(__file__).resolve().parent

def digit_input(image,mode):
    gray=ImageOps.grayscale(image)
    if mode=='raw':return gray.resize((28,28),Image.Resampling.BILINEAR)
    a=np.asarray(gray)
    border=np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])
    if np.median(border)>127:gray=ImageOps.invert(gray)
    gray=ImageOps.autocontrast(gray);a=np.asarray(gray)
    ys,xs=np.nonzero(a>max(30,float(a.max())*.2))
    if len(xs)<8:raise ValueError('No clear digit strokes')
    crop=gray.crop((int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1))
    scale=20/max(crop.size)
    size=(max(1,round(crop.width*scale)),max(1,round(crop.height*scale)))
    crop=crop.resize(size,Image.Resampling.LANCZOS)
    output=Image.new('L',(28,28),0)
    output.paste(crop,((28-crop.width)//2,(28-crop.height)//2))
    a=np.asarray(output,dtype=np.float32);yy,xx=np.indices(a.shape)
    dx=round(13.5-float((a*xx).sum()/a.sum()))
    dy=round(13.5-float((a*yy).sum()/a.sum()))
    shifted=Image.new('L',(28,28),0);shifted.paste(output,(dx,dy))
    return shifted

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--task',choices=['lenet','cifar'],required=True)
    parser.add_argument('--image',required=True)
    parser.add_argument('--mode',choices=['raw','auto'],default='auto')
    args=parser.parse_args();torch.set_num_threads(6)
    image=ImageOps.exif_transpose(Image.open(args.image)).convert('RGB')
    if args.task=='lenet':
        processed=digit_input(image,args.mode)
        x=np.asarray(processed,dtype=np.float32)[None,None]/255
        model=LeNet();weights=ROOT/'runs/lenet/baseline.pth'
        classes=[str(i) for i in range(10)]
    else:
        processed=image.resize((32,32),Image.Resampling.BILINEAR)
        a=np.asarray(processed,dtype=np.float32)/255
        mean=np.array([.5070751592371323,.48654887331495095,.4409178433670343],dtype=np.float32)
        std=np.array([.2673342858792401,.2564384629170883,.27615047132568404],dtype=np.float32)
        x=((a-mean)/std).transpose(2,0,1)[None]
        model=resnet18();weights=ROOT/'runs/cifar/final-model.pth'
        classes=json.loads((ROOT/'runs/cifar/metrics.json').read_text())['classes']
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    model.eval()
    with torch.inference_mode():p=model(torch.from_numpy(x)).softmax(1)[0].numpy()
    order=np.argsort(p)[::-1][:5]
    result=[dict(label=classes[i],probability=float(p[i])) for i in order]
    print(json.dumps(result,indent=2))
    processed.save(ROOT/f'{args.task}-last-input.png')
if __name__=='__main__':main()
