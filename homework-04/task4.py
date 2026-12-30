from common import *
import cv2
from scipy.ndimage import convolve,binary_propagation
def canny(image,sigma=.5,low=30,high=60):
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype(float)
    # 保留参考代码 T=0.3；最小半径1避免 sigma=.3 时核退化。
    r=max(1,int(np.round(np.sqrt(-2*sigma*sigma*np.log(.3)))))
    y,x=np.mgrid[-r:r+1,-r:r+1]
    g=np.exp(-(x*x+y*y)/(2*sigma*sigma))
    smooth=convolve(gray,g/g.sum(),mode='reflect')
    gx=np.round(255*x*g/sigma**2)
    gy=np.round(255*y*g/sigma**2)
    fx=convolve(smooth,gx,mode='reflect')
    fy=convolve(smooth,gy,mode='reflect')
    mag=np.hypot(fx,fy)
    mag=np.round(mag*100/mag.max()) if mag.max() else mag
    angle=np.rad2deg(np.arctan2(fy,fx))%180
    direction=(np.floor((angle+22.5)/45).astype(int))%4
    nms=np.zeros_like(mag)
    pairs=[((0,-1),(0,1)),((-1,-1),(1,1)),
           ((-1,0),(1,0)),((-1,1),(1,-1))]
    for d,(a,b) in enumerate(pairs):
        m=(direction==d)&(mag>=np.roll(mag,a,(0,1)))
        m &= mag>=np.roll(mag,b,(0,1))
        nms[m]=mag[m]
    nms[[0,-1],:]=0;nms[:,[0,-1]]=0
    strong=(nms>=high)&(nms>0)
    weak=(nms>=low)&~strong
    threshold=strong.astype('uint8')*255+weak.astype('uint8')*128
    edge=binary_propagation(strong,structure=np.ones((3,3)),
                            mask=strong|weak).astype('uint8')*255
    return [gray,smooth,fx,fy,mag,nms,threshold,edge]
image=np.array(Image.open(find('circle.jpg')).convert('RGB'))
stages=canny(image)
names=['灰度图','高斯平滑','x方向梯度','y方向梯度','梯度幅值','非极大值抑制','双阈值','滞后连接最终结果']
grid(list(zip(names,stages)),'t4_stages',4)
results={};items=[]
for s in [.3,.5,1.]:
    a=canny(image,s);count=int(np.count_nonzero(a[-1]))
    results['sigma'+str(s)]=count
    items.append((f'sigma={s} 边缘像素={count}',a[-1]))
grid(items,'t4_sigma')
items=[]
for lo,hi in [(20,50),(30,60),(50,100)]:
    a=canny(image,.5,lo,hi)
    info={'strong':int(np.count_nonzero(a[-2]==255)),
          'weak':int(np.count_nonzero(a[-2]==128)),
          'final':int(np.count_nonzero(a[-1]))}
    results[f'{lo},{hi}']=info
    items.append((f'阈值 ({lo},{hi}) 边缘={info["final"]}',a[-1]))
grid(items,'t4_threshold')
other=np.array(Image.open(find('mecca06.jpg')).convert('RGB'))
grid([('输入 mecca06.jpg',other),('最终边缘 sigma=.5 阈值30/60',canny(other)[-1])],'t4_other',2)
record('t4',results)
