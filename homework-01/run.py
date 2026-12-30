"""计算机视觉上机1：读取本目录 image，生成 results、中文报告及验证记录。
默认无须逐个关闭图像窗口。python run.py --interactive 启用 s / ESC 练习。
python run.py --video 任意视频路径 可额外读取自己的视频。
"""
from pathlib import Path
import argparse, base64, csv, html, json, platform, sys
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
BOARDS = OUT / '对比图'
FONT_PATH = next((p for p in [Path('C:/Windows/Fonts/msyh.ttc'), Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if p.exists()), None)
def font(n):
    return ImageFont.truetype(str(FONT_PATH), n) if FONT_PATH else ImageFont.load_default()

def read(path, flag=cv.IMREAD_COLOR):
    # imdecode + fromfile 支持 Windows 中文路径；三个读取标志与 imread 相同。
    a = cv.imdecode(np.fromfile(path, dtype=np.uint8), flag)
    if a is None:
        raise ValueError(f'无法读取图像：{path}')
    return a

def save(name, a, params=None):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv.imencode(p.suffix, a, params or [])
    if not ok:
        raise RuntimeError(f'编码失败：{p}')
    data.tofile(p)
    return p

def pil(a):
    if a.ndim == 2:
        return Image.fromarray(a).convert('RGB')
    return Image.fromarray(cv.cvtColor(a, cv.COLOR_BGR2RGB))

def board(name, items, cols=3):
    rows = (len(items)+cols-1)//cols
    canvas = Image.new('RGB', (cols*410, 62+rows*350), '#f3f5f8')
    d = ImageDraw.Draw(canvas)
    d.text((22,15),name,fill='#153351',font=font(24))
    for i,(label,a) in enumerate(items):
        x,y=(i%cols)*410,62+(i//cols)*350
        d.rectangle((x+10,y,x+400,y+337),fill='white')
        d.text((x+20,y+9),label,fill='#153351',font=font(17))
        im=pil(a);im.thumbnail((370,285),Image.Resampling.LANCZOS)
        canvas.paste(im,(x+20+(370-im.width)//2,y+43+(285-im.height)//2))
    p=BOARDS/(name+'.png');canvas.save(p)
    return p

def linear_trans(gray,k,b=0):
    # 浮点运算、截断到 0..255、取整，避免 uint8 运算溢出。
    table=np.rint(np.clip(np.arange(256,dtype=np.float32)*k+b,0,255)).astype(np.uint8)
    return cv.LUT(gray,table)

def gamma_trans(gray,gamma):
    # 本实验采用 s = 255 * (r/255)^gamma；gamma<1 提亮，gamma>1 变暗。
    if gamma<=0:
        raise ValueError('gamma 必须大于零')
    table=np.rint(255*(np.arange(256,dtype=np.float64)/255)**gamma).astype(np.uint8)
    return cv.LUT(gray,table)

def translate(img,x,y):
    h,w=img.shape[:2]
    return cv.warpAffine(img,np.float32([[1,0,x],[0,1,y]]),(w,h))

def rotate(img,angle):
    h,w=img.shape[:2]
    return cv.warpAffine(img,cv.getRotationMatrix2D((w/2,h/2),angle,1),(w,h))

def interactive(path):
    """按 s 保存并退出；ESC 或关闭窗口退出，不执行保存。"""
    gray=read(path,cv.IMREAD_GRAYSCALE)
    name='Gray: s=save, ESC=exit'
    cv.imshow(name,gray)
    while True:
        k=cv.waitKey(30)&0xff
        if k==ord('s'):
            save('练习1/interactive_saved.png',gray)
            break
        if k==27 or cv.getWindowProperty(name,cv.WND_PROP_VISIBLE)<1:
            break
    cv.destroyAllWindows()

def read_video(path,prefix):
    cap=cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'视频打开失败：{path}')
    frames=[];count=0;fps=cap.get(cv.CAP_PROP_FPS)
    try:
        while True:
            ok,frame=cap.read()
            if not ok:
                break
            if count in (0,11,23):
                save(f'视频/{prefix}_frame_{count:03d}.png',frame)
                frames.append((f'第 {count+1} 帧',frame))
            count+=1
    finally:
        cap.release()
    if count==0:
        raise ValueError('视频没有可解码的帧')
    return {'frames':count,'fps':fps,'path':str(path.name)},frames

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interactive',action='store_true')
    parser.add_argument('--video',type=Path)
    args=parser.parse_args()
    BOARDS.mkdir(parents=True,exist_ok=True)
    log=[];checks={};sections=[]
    def record(name,condition):
        checks[name]=bool(condition)
        if not condition:
            raise AssertionError(name)
    def section(title,text,p):
        sections.append((title,text,p))
    metadata=[];colors={};grays={}
    for p in sorted((ROOT/'image').iterdir()):
        if p.suffix.lower() not in ('.png','.tif','.jpg'):
            continue
        raw=read(p,cv.IMREAD_UNCHANGED);color=read(p);gray=read(p,cv.IMREAD_GRAYSCALE)
        colors[p.stem]=color;grays[p.stem]=gray
        metadata.append({'file':p.name,'raw_shape':str(raw.shape),'color_shape':str(color.shape),
                         'gray_shape':str(gray.shape),'size_elements':int(raw.size),
                         'pixels':int(raw.shape[0]*raw.shape[1]),'dtype':str(raw.dtype)})
        save(f'练习1/{p.stem}_color.png',color);gp=save(f'练习1/{p.stem}_gray.png',gray)
        record(f'{p.stem} 灰度 PNG 无损读回',np.array_equal(read(gp,0),gray))
        log.append(f'{p.name}: raw shape={raw.shape}, color={color.shape}, gray={gray.shape}, size={raw.size}, dtype={raw.dtype}')
    cat=colors['2'];lena=colors['lena'];gray=cv.cvtColor(lena,cv.COLOR_BGR2GRAY)
    section('01 图像读取与保存','对压缩包全部 6 张图像分别进行彩色、灰度读取并保存。shape 顺序为高、宽、通道；size 是元素数，三通道时为像素数的三倍。lena.png 原始为四通道，彩色模式忽略 alpha。2.png 对应题目中的猫图。',board('01_图像读取',[(k,colors[k]) for k in ('2','rice','pout')]+[(k+' 灰度',grays[k]) for k in ('2','rice','pout')]))
    with (OUT/'图像信息.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=metadata[0].keys());writer.writeheader();writer.writerows(metadata)
    # JPEG 有损质量对比；PNG 压缩级别只改变文件大小，不改变像素。
    compress=[];sizes={}
    for q in (5,95):
        p=save(f'练习1/cat_quality_{q}.jpg',cat,[cv.IMWRITE_JPEG_QUALITY,q]);sizes[p.name]=p.stat().st_size
        compress.append((f'JPEG quality={q}',read(p)))
    for level in (0,9):
        p=save(f'练习1/cat_compression_{level}.png',cat,[cv.IMWRITE_PNG_COMPRESSION,level]);sizes[p.name]=p.stat().st_size
        record(f'PNG 压缩 {level} 像素一致',np.array_equal(read(p),cat))
    section('02 保存参数','JPEG quality=5 与 95 的结果如下。PNG 压缩 0 和 9 均验证为像素完全一致。文件大小（字节）：'+json.dumps(sizes,ensure_ascii=False),board('02_保存质量',compress,2))
    # 用 Lena 展示 ROI，因为猫图不足以包含题目中的全部源坐标。
    edit=lena.copy();before=edit[100,100].copy();edit[100,100]=[57,63,99]
    roi=lena[100:200,300:400].copy();roi_edit=lena.copy();roi_edit[50:150,200:300]=roi
    save('练习1/pixel_edit.png',edit);save('练习1/roi.png',roi);save('练习1/roi_copy.png',roi_edit)
    record('ROI 拷贝结果正确',np.array_equal(roi_edit[50:150,200:300],roi))
    b,g,r=cv.split(cat);merged=cv.merge((b,g,r));record('BGR 拆分合并复原',np.array_equal(cat,merged))
    no_red=cat.copy();no_red[:,:,2]=0
    for name,a in [('blue',b),('green',g),('red',r),('merged',merged),('no_red',no_red)]:save(f'练习1/{name}.png',a)
    section('03 像素、ROI 与通道','Lena 的 [100,100] 像素由 BGR '+str(before.tolist())+' 改为 [57,63,99]。ROI 为行 [100,200)、列 [300,400)，拷贝到行 [50,150)、列 [200,300)；原位置保留。三个通道用灰度显示，合并后与原图一致。',board('03_像素与通道',[('Lena ROI 拷贝',roi_edit),('蓝通道 B',b),('绿通道 G',g),('红通道 R',r),('BGR 合并',merged),('红通道置零',no_red)]))
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].imshow(cat);axes[0].set_title('Incorrect: BGR as RGB')
    axes[1].imshow(cv.cvtColor(cat,cv.COLOR_BGR2RGB));axes[1].set_title('Correct: BGR -> RGB')
    for ax in axes:ax.axis('off')
    fig.tight_layout();cp=BOARDS/'04_显示颜色修正.png';fig.savefig(cp,dpi=140);plt.close(fig)
    section('04 OpenCV 与 Matplotlib 显示一致','OpenCV 使用 BGR；Matplotlib 使用 RGB。先执行 cv.cvtColor(img, cv.COLOR_BGR2RGB)，再交给 plt.imshow。灰度图应使用 cmap="gray", vmin=0, vmax=255。',cp)
    small=cv.resize(cat,None,fx=.5,fy=.5);fixed=cv.resize(cat,(300,300))
    save('练习1/resize_half.png',small);save('练习1/resize_300x300.png',fixed)
    # 手写加权灰度：OpenCV 索引 0=B、1=G、2=R。保留教材原式供分析。
    h,w=lena.shape[:2];manual=np.empty((h,w),np.uint8);pdf_gray=np.empty_like(manual)
    for y in range(h):
        for x in range(w):
            bv,gv,rv=map(int,lena[y,x])
            manual[y,x]=round(.114*bv+.587*gv+.299*rv)
            pdf_gray[y,x]=int(.3*bv+.59*gv+.11*rv)
    err=np.abs(manual.astype(np.int16)-gray.astype(np.int16))
    record('手写灰度与 cvtColor 最大差不超过 1',err.max()<=1)
    for name,a in [('manual_corrected',manual),('cvtColor',gray),('pdf_original',pdf_gray)]:save(f'练习2/gray_{name}.png',a)
    section('05 彩色转灰度','教材原式把 0.3 赋给 B、0.11 赋给 R，与其 RGB 权重含义不符。修正为 Y=0.114B+0.587G+0.299R，并采用 COLOR_BGR2GRAY。保留原式输出供比较。修正手写结果与 OpenCV 最大差 '+str(int(err.max()))+'，属于定点系数与舍入差异。',board('05_灰度化',[('教材原式（B/R 权重颠倒）',pdf_gray),('修正手写加权',manual),('COLOR_BGR2GRAY',gray)]))
    gray_items=[('原始灰度',gray)]
    for name,k,offset in [('反转',-1,255),('拉伸 k=1.2',1.2,0),('压缩 k=0.8',.8,0)]:
        a=linear_trans(gray,k,offset);save(f'练习2/{name}.png',a);gray_items.append((name,a))
    loga=np.rint(255*np.log1p(gray.astype(np.float64))/np.log(256)).astype(np.uint8)
    save('练习2/log_transform.png',loga);gray_items.append(('对数变换',loga))
    record('灰度反转正确',np.array_equal(linear_trans(gray,-1,255),255-gray))
    section('06 线性灰度与对数变换','线性变换 s=clip(kr+b,0,255)，反转为 255-r；拉伸可能使高亮像素饱和，压缩降低灰度数值。对数变换为 255·ln(1+r)/ln(256)，提升暗部。',board('06_灰度变换',gray_items))
    gamma_items=[];gamma_stats={}
    for value in (.4,.7,1.,1.5,2.,3.):
        a=gamma_trans(gray,value);save(f'练习2/gamma_{value:g}.png',a)
        gamma_items.append((f'γ={value:g}，均值 {a.mean():.1f}',a));gamma_stats[str(value)]=float(a.mean())
    record('gamma=1 为恒等变换',np.array_equal(gamma_trans(gray,1),gray))
    record('gamma<1 不降低像素值',np.all(gamma_trans(gray,.4)>=gray))
    record('gamma>1 不提高像素值',np.all(gamma_trans(gray,2)<=gray))
    section('07 伽马变换对比','采用 s=255·(r/255)^γ。γ<1 提亮暗部；γ=1 保持不变；γ>1 压暗图像。这里直接使用 γ，而非 1/γ。全部输出先归一化、再取整为 uint8，避免溢出。',board('07_伽马对比',gamma_items))
    # 在低对比度 pout 上也执行相同实验。
    pg=grays['pout'];pi=[('pout 原图',pg)]
    for v in (.4,1.5):
        a=gamma_trans(pg,v);save(f'练习2/pout_gamma_{v:g}.png',a);pi.append((f'pout γ={v}',a))
    section('08 pout 灰度增强','补充在题目提供的低对比度图 pout.tif 上比较伽马变换。提亮并不必然扩大动态范围，应按实际图像目的选择参数。',board('08_pout伽马',pi))
    shifted=[('原图',lena)]
    for x,y in [(0,50),(-100,0),(50,100)]:
        a=translate(lena,x,y);save(f'练习2/translate_{x}_{y}.png',a);shifted.append((f'平移 x={x}, y={y}',a))
    record('平移内容位置正确',np.array_equal(translate(lena,0,50)[50:],lena[:-50]))
    section('09 平移','使用 [[1,0,tx],[0,1,ty]] 与 warpAffine，右移为正 x，下移为正 y。画布维持原尺寸，越界部分裁掉，空白补黑。',board('09_平移',shifted,2))
    rots=[('原图',lena)]
    for angle in (45,-20,90):
        a=rotate(lena,angle);save(f'练习2/rotate_{angle}.png',a);rots.append((f'旋转 {angle}°',a))
    section('10 旋转','围绕图像中心旋转，正角度为逆时针。保持原画布大小，因此斜转时边缘可能被裁切，空白补黑；与教材示例一致。',board('10_旋转',rots,2))
    mirrors=[('原图',lena)]
    for code,name in [(0,'垂直镜像'),(1,'水平镜像')]:
        a=cv.flip(lena,code);save(f'练习2/flip_{code}.png',a);mirrors.append((name,a))
        record(name+' 两次复原',np.array_equal(cv.flip(a,code),lena))
    section('11 镜像','cv.flip(img,0) 上下翻转；cv.flip(img,1) 左右翻转。',board('11_镜像',mirrors))
    scales=[('猫图原图 450×300',cat),('固定尺寸 300×300',fixed),('按比例 0.5 倍',small)]
    for name,size,method in [('nearest_200x300',(200,300),cv.INTER_NEAREST),('linear_800x600',(800,600),cv.INTER_LINEAR),('cubic_800x600',(800,600),cv.INTER_CUBIC),('lanczos4_800x600',(800,600),cv.INTER_LANCZOS4)]:
        a=cv.resize(lena,size,interpolation=method);save(f'练习2/{name}.png',a);scales.append((name,a));record(name+' 尺寸正确',a.shape[:2]==(size[1],size[0]))
    section('12 缩放与插值','dsize 按（宽,高）传入。保存了教材的最近邻 200×300、双线性 800×600，并补充双三次和 Lanczos4。对比板会将图片缩放到格子中，精确观察插值差异请打开原尺寸结果文件。',board('12_缩放',scales))
    # 三组不共线点决定一般仿射变换，同时包含倾斜与缩放。
    src=np.float32([[0,0],[w-1,0],[0,h-1]])
    dst=np.float32([[.08*w,.12*h],[.88*w,.03*h],[.22*w,.92*h]])
    matrix=cv.getAffineTransform(src,dst)
    affine=cv.warpAffine(lena,matrix,(w,h))
    marked=lena.copy();target=affine.copy()
    for i,(s,t) in enumerate(zip(src,dst)):
        for im,pt in [(marked,s),(target,t)]:
            point=tuple(np.rint(pt).astype(int));cv.circle(im,point,7,(0,255,0),-1);cv.putText(im,str(i+1),(max(0,point[0]-22),max(22,point[1]-12)),cv.FONT_HERSHEY_SIMPLEX,.7,(0,255,0),2)
    mapped=np.c_[src,np.ones(3)]@matrix.T
    record('仿射控制点映射误差 < 1e-4',np.max(np.abs(mapped-dst))<1e-4)
    save('练习2/affine.png',affine)
    section('13 一般仿射变换','三组不共线控制点经 getAffineTransform 求出 2×3 矩阵，再由 warpAffine 输出。绿点 1、2、3 为对应控制点。矩阵：'+np.array2string(matrix,precision=5)+'。控制点映射已通过数值验证。',board('13_仿射变换',[('源图与控制点',marked),('仿射结果与控制点',target)],2))
    f1=colors['fusion1'];f2=colors['fusion2']
    fh,fw=f1.shape[:2]
    f2fit=cv.resize(f2,(fw,fh),interpolation=cv.INTER_LINEAR)
    save('练习2/fusion2_resized.png',f2fit)
    fusion_items=[('fusion1：256×253',f1),('fusion2 原图：254×251',f2),('fusion2 统一至 256×253',f2fit)]
    for alpha in (.3,.5,.7):
        a=cv.addWeighted(f1,alpha,f2fit,1-alpha,0)
        save(f'练习2/fusion_alpha_{alpha:g}.png',a);fusion_items.append((f'{alpha:g}×图1 + {1-alpha:.1f}×图2',a))
    expected=np.rint(.7*f1.astype(float)+.3*f2fit.astype(float)).clip(0,255).astype(np.uint8)
    record('融合加权数值误差不超过1',np.max(np.abs(expected.astype(int)-cv.addWeighted(f1,.7,f2fit,.3,0).astype(int)))<=1)
    section('14 不同分辨率图像融合','fusion1 为 256×253，fusion2 为 254×251（均为宽×高）。先将图2双线性缩放至图1尺寸，再统一为 BGR/uint8 后 addWeighted。图1权重分别为 0.3、0.5、0.7；另一幅权重为 1-α。本任务采用直接缩放，输入宽高比接近；宽高比差异大时可改为等比例缩放并补边。',board('14_不同尺寸融合',fusion_items))
    # ZIP 无视频素材：用猫图生成24帧演示视频，再实际执行 VideoCapture。
    vp=OUT/'视频'/'demo_generated.avi';vp.parent.mkdir(exist_ok=True)
    writer=cv.VideoWriter(str(vp),cv.VideoWriter_fourcc(*'MJPG'),12,(cat.shape[1],cat.shape[0]))
    if not writer.isOpened():
        raise RuntimeError('MJPG 视频编码器不可用')
    try:
        for i in range(24):
            frame=translate(cat,i,0);cv.putText(frame,f'Demo frame {i+1:02d}',(15,28),cv.FONT_HERSHEY_SIMPLEX,.65,(0,0,255),2);writer.write(frame)
    finally:
        writer.release()
    video,frames=read_video(vp,'demo');record('演示视频成功读出24帧',video['frames']==24)
    section('15 视频读取思考题','压缩包没有原始视频。这里由猫图生成 24 帧、12 fps 的 MJPG 演示视频，再实际通过 VideoCapture 读取全部帧，并保存第 1、12、24 帧。此视频是演示素材，不是用户提供的视频。也可执行 python run.py --video 自己的视频路径。',board('15_视频读取',frames))
    if args.video:
        extra,_=read_video(args.video,'user');log.append('外部视频：'+str(extra))
    record('全部结果图可重新解码',all(read(p,cv.IMREAD_UNCHANGED).size>0 for p in OUT.rglob('*') if p.suffix.lower() in ('.png','.jpg')))
    summary={'environment':{'python':platform.python_version(),'opencv':cv.__version__,'numpy':np.__version__,'matplotlib':matplotlib.__version__},'input':metadata,'gamma_mean':gamma_stats,'affine_matrix':matrix.tolist(),'affine_source_points':src.tolist(),'affine_destination_points':dst.tolist(),'video':video,'checks':checks,'interactive':'提供交互程序；默认批处理未人工触发按键'}
    (OUT/'运行记录.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    log += [f'{name}: PASS' for name in checks]
    log += [f'全部 {len(checks)} 项验证通过。','说明：本次实际执行了批处理及视频读写；未人工测试 GUI 按键。']
    (OUT/'运行日志.txt').write_text('\n'.join(log)+'\n',encoding='utf-8')
    # HTML 将对比图嵌入文件，复制单个报告即可离线阅读。
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>计算机视觉上机1 · 运行结果</title><style>body{font:16px/1.8 "Microsoft YaHei",sans-serif;color:#243447;background:#edf1f5;margin:0}main{max-width:1160px;margin:32px auto;background:white;padding:36px;border-radius:14px}h1{color:#153351;margin:0}h2{font-size:23px;color:#153351;border-top:1px solid #dde4ec;padding-top:26px}img{width:100%;height:auto}p{white-space:pre-wrap}.note{background:#edf5ff;padding:18px;border-radius:10px}code{background:#f2f4f7;padding:3px 6px}footer{margin-top:36px;color:#5d6b78}</style><main><h1>计算机视觉上机1 · 运行结果</h1><p>对应实验指导的上机练习1与上机练习2 | 输入：image.zip 中全部6张图像</p>']
    parts.append('<p class="note">已实际运行生成全部处理结果，'+str(len(checks))+' 项数值与文件检查通过。运行环境：'+html.escape(json.dumps(summary['environment']))+'。<br>交互显示程序已提供，默认执行没有人工触发 s / ESC 按键。报告对比图由实际输出生成。</p>')
    for title,text,p in sections:
        data=base64.b64encode(p.read_bytes()).decode('ascii')
        parts.append('<h2>'+html.escape(title)+'</h2><p>'+html.escape(text)+'</p><img alt="'+html.escape(title)+'" src="data:image/png;base64,'+data+'">')
    parts.append('<h2>运行方式与结果位置</h2><p>安装依赖：<code>python -m pip install -r requirements.txt</code><br>重新生成：<code>python run.py</code><br>按键练习：<code>python run.py --interactive</code><br>完整 PNG/JPEG 结果在 results/练习1、results/练习2；对比板在 results/对比图；视频在 results/视频；图像信息、运行记录和日志在 results 根目录。</p><h2>函数用法与思考题</h2><p>读取：imread（本程序使用等价的 imdecode 兼容中文路径）；显示：imshow、waitKey、destroyAllWindows；保存：imwrite（本程序使用 imencode + tofile）；颜色转换：cvtColor；通道：split/merge；缩放：resize；灰度查表：LUT；平移/旋转/仿射：warpAffine；旋转矩阵：getRotationMatrix2D；三点仿射：getAffineTransform；镜像：flip；融合：addWeighted；视频：VideoCapture、read、release。\nNumPy 的 img[y,x] 顺序是行、列；OpenCV 的尺寸参数为宽、高。使用 .copy() 截取 ROI 可避免后续修改影响原图。旧示例的 itemset 在 NumPy 2 中已移除，使用数组直接赋值。\n解决显示颜色不一致：OpenCV BGR 转为 RGB 后再交给 Matplotlib；灰度显示固定 0 到 255 范围。视频逐帧检查 ret，结束后 release。\n图像增强效果取决于任务。伽马提亮不会恢复已经丢失的细节，拉伸也可能造成饱和。</p><footer>所有结果均使用压缩包素材计算；视频为明确标注的自制演示素材。未填写或虚构学生姓名、学号等信息。</footer></main></html>')
    (ROOT/'运行结果报告.html').write_text('\n'.join(parts),encoding='utf-8')
    print('\n'.join(log))
    print('报告已生成：',ROOT/'运行结果报告.html')
    if args.interactive:
        interactive(ROOT/'image'/'2.png')

if __name__=='__main__':
    main()
