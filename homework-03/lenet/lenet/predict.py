"""本地图片识别入口；不改变训练代码，使用本项目的已保存模型。"""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, unquote, quote
from types import SimpleNamespace
import argparse, base64, hashlib, io, json, os, secrets, threading, time, webbrowser

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / 'support'))

ROOT = Path(__file__).resolve().parent
IS_LENET = (ROOT / 'train.ipynb').exists()
TOKEN = secrets.token_urlsafe(24)
MAX_UPLOAD = 10 * 1024 * 1024
LOCK = threading.Lock()
_cached = None


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def discover_models():
    """只扫描明确的模型目录，识别模型与网络的对应关系。"""
    entries = []
    if IS_LENET:
        networks = ['LeNet']
    else:
        import re
        networks = sorted(set(re.findall(r"args\.net == '([^']+)'", (ROOT/'support/utils.py').read_text(encoding='utf-8'))), key=len, reverse=True)
    for dirname in ['pretrained', 'results', 'checkpoint']:
        folder = ROOT / dirname
        if not folder.exists():
            continue
        for path in sorted(folder.rglob('*.keras' if IS_LENET else '*.pth'), key=lambda p:p.stat().st_mtime, reverse=True):
            resolved = path.resolve()
            if ROOT not in resolved.parents:
                continue
            meta_path = path.parent/'metrics.json'
            meta = read_json(meta_path) if meta_path.exists() else {}
            if IS_LENET:
                network = 'LeNet'
            else:
                network = meta.get('network')
                if network not in networks:
                    network = next((n for n in networks if path.stem == n or path.stem.startswith(n+'-') or path.stem.startswith(n+'_') or n in path.relative_to(folder).parts[:-1]), None)
                if not network:
                    continue
            relative = path.relative_to(ROOT).as_posix()
            teacher = dirname == 'pretrained'
            mode = meta.get('mode')
            source = '教师示例模型' if teacher else ('流程检查模型' if mode == 'smoke_test' else '本地训练或导入模型')
            entries.append(dict(id=hashlib.sha256(relative.encode()).hexdigest()[:20],
                                path=relative, network=network, teacher=teacher, smoke=mode=='smoke_test',
                                label=f'{source} · {network} · {path.parent.name}/{path.name}'))
    return entries


def image_data(image):
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


def prepare_image(image, mode='auto'):
    import numpy as np
    from PIL import Image, ImageOps
    if not IS_LENET:
        # 与原 CIFAR 测试流程一致：RGB、32x32、ToTensor、训练集均值/标准差。
        processed = image.convert('RGB').resize((32,32), Image.Resampling.BILINEAR)
        array = np.asarray(processed, dtype=np.float32)/255.0
        from conf import settings
        mean = np.array(settings.CIFAR100_TRAIN_MEAN, dtype=np.float32)
        std = np.array(settings.CIFAR100_TRAIN_STD, dtype=np.float32)
        tensor = ((array-mean)/std).transpose(2,0,1)[None]
        return processed, tensor, ['转为 RGB，整图缩放至 32×32；按原测试流程的均值和标准差归一化。', '预览显示归一化前的 RGB 图；实际输入还包含标准化。']
    gray = ImageOps.grayscale(image)
    if mode == 'raw':
        processed = gray.resize((28,28), Image.Resampling.BILINEAR)
        return processed, np.asarray(processed, dtype=np.float32)[None,:,:,None]/255.0, ['按 MNIST 原图处理：直接转灰度并缩放至 28×28，不翻转、不裁剪。']
    if mode != 'auto':
        raise ValueError('请选择有效的数字预处理方式。')
    a = np.asarray(gray)
    border = np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])
    inverted = float(np.median(border)) > 127
    if inverted:
        gray = ImageOps.invert(gray)
    gray = ImageOps.autocontrast(gray)
    a = np.asarray(gray)
    mask = a > max(30, float(a.max())*.2)
    ys, xs = np.nonzero(mask)
    if len(xs) < 8:
        raise ValueError('没有检测到清晰的数字笔画，请画一个数字或换一张图片。')
    crop = gray.crop((int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1))
    scale = 20/max(crop.size)
    crop = crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),Image.Resampling.LANCZOS)
    processed = Image.new('L',(28,28),0)
    processed.paste(crop,((28-crop.width)//2,(28-crop.height)//2))
    # 按像素灰度的重心微调，使笔画中心接近 MNIST 的图像中心。
    a = np.asarray(processed,dtype=np.float32)
    yy,xx = np.indices(a.shape)
    total = a.sum()
    dx,dy = round(13.5-float((a*xx).sum()/total)),round(13.5-float((a*yy).sum()/total))
    shifted = Image.new('L',(28,28),0)
    shifted.paste(processed,(dx,dy))
    return shifted, np.asarray(shifted,dtype=np.float32)[None,:,:,None]/255.0, [
        ('检测到浅色背景，已反色；' if inverted else '保留深色背景；')+'提取笔画、等比例缩放到 20×20 范围，再居中到 28×28，像素除以 255。',
        '请只放一个清晰的手写数字。多位数字、印刷字体或复杂背景可能被误识别。']


def predict(payload):
    global _cached
    import numpy as np
    from PIL import Image, ImageOps, UnidentifiedImageError
    selected = next((m for m in discover_models() if m['id'] == payload.get('model')), None)
    if selected is None:
        raise ValueError('所选模型已不存在，请刷新模型列表后重试。')
    value = payload.get('image','')
    if not isinstance(value,str) or not value.startswith('data:image/') or ',' not in value:
        raise ValueError('请选择 PNG、JPEG、BMP 或 WebP 图片。')
    try:
        raw = base64.b64decode(value.split(',',1)[1],validate=True)
    except (ValueError,TypeError):
        raise ValueError('图片数据无效，请重新选择文件。')
    if len(raw)>MAX_UPLOAD:
        raise ValueError('图片不能超过 10 MB。')
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            if opened.width*opened.height>16_000_000:
                raise ValueError('图片超过 1600 万像素，请先缩小。')
            image = ImageOps.exif_transpose(opened).convert('RGBA')
            bg = Image.new('RGBA',image.size,'white');bg.alpha_composite(image)
            image=bg.convert('RGB')
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError):
        raise ValueError('文件不是可读取的图片，请换一张 PNG 或 JPEG。')
    mode = payload.get('preprocess','auto')
    processed,tensor,notes = prepare_image(image,mode)
    path=ROOT/selected['path']
    key=(str(path),path.stat().st_mtime_ns,path.stat().st_size)
    start=time.perf_counter()
    if _cached is None or _cached[0]!=key:
        _cached=None
        if IS_LENET:
            import keras
            model=keras.models.load_model(str(path),compile=False,safe_mode=True)
        else:
            import torch
            from utils import get_network
            model=get_network(SimpleNamespace(net=selected['network'],gpu=False))
            state=torch.load(str(path),map_location='cpu',weights_only=True)
            model.load_state_dict(state)
            model.eval()
        _cached=(key,model)
    model=_cached[1]
    if IS_LENET:
        probabilities=model(tensor,training=False).detach().numpy()[0]
        labels=[str(i) for i in range(10)]
        names=labels
    else:
        import torch
        with torch.inference_mode():
            probabilities=torch.softmax(model(torch.from_numpy(tensor)),dim=1)[0].numpy()
        taxonomy=read_json(ROOT/'support/web/classes.json')
        labels=taxonomy['classes'];names=taxonomy['chinese']
        notes.append('模型只能在 CIFAR100 的 100 类中选择；普通照片与 32×32 训练图片不同，预测可能错误。')
    if probabilities.shape!=(len(labels),) or not np.isfinite(probabilities).all():
        raise ValueError('模型输出与当前实验类别数不匹配，请选对应的模型。')
    order=np.argsort(probabilities)[::-1][:5]
    top5=[dict(index=int(i),label=labels[i],name=names[i],probability=float(probabilities[i])) for i in order]
    if selected['teacher']:
        notes.insert(0,'当前使用教师示例模型；这次预测不是本人训练成绩。')
    if selected['smoke']:
        notes.insert(0,'当前模型仅完成少量样本流程检查，不代表正式训练质量。')
    original=image.copy();original.thumbnail((1000,1000))
    return dict(model=selected,filename=str(payload.get('filename','图片'))[:200],preprocess=mode,
                input_size=list(image.size),processed=image_data(processed),original=image_data(original),
                top5=top5,notes=notes,seconds=round(time.perf_counter()-start,3),
                probability_note='概率为模型输出分数，不是这张图片预测正确的保证。')


def latest_report():
    for dirname in ['results']:
        latest=ROOT/dirname/'latest.json'
        if latest.exists():
            page=(latest.parent/read_json(latest)['directory']/'index.html').resolve()
            if ROOT in page.parents and page.exists():
                return page
    example = ROOT/'reference/index.html'
    return example if example.is_file() else None


class Handler(BaseHTTPRequestHandler):
    def parse_request(self):
        if not super().parse_request():
            return False
        allowed={f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
        if self.headers.get('Host','') not in allowed:
            self.send_error(403,'Local host required')
            return False
        return True

    def send_bytes(self,data,content_type='application/json; charset=utf-8',status=200):
        self.send_response(status)
        self.send_header('Content-Type',content_type)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers();self.wfile.write(data)

    def send_json(self,data,status=200):
        self.send_bytes(json.dumps(data,ensure_ascii=False,allow_nan=False).encode('utf-8'),status=status)

    def do_GET(self):
        route=unquote(urlsplit(self.path).path)
        if route=='/':
            config=dict(kind='lenet' if IS_LENET else 'cifar',title='LeNet' if IS_LENET else 'CIFAR100',token=TOKEN)
            page=(ROOT/'support/web/index.html').read_text(encoding='utf-8').replace('__CONFIG__',json.dumps(config,ensure_ascii=False).replace('<','\\u003c'))
            return self.send_bytes(page.encode('utf-8'),'text/html; charset=utf-8')
        if route=='/api/state':
            return self.send_json(dict(models=discover_models(),samples=read_json(ROOT/'images/manifest.json')))
        if route=='/report':
            page=latest_report()
            if page:
                self.send_response(302);self.send_header('Location','/files/'+quote(page.relative_to(ROOT).as_posix()));self.end_headers();return
        file=None
        if route.startswith('/samples/'):
            name=route[len('/samples/'):]
            if name in {s['file'] for s in read_json(ROOT/'images/manifest.json')}:
                file=ROOT/'images'/name
        if route.startswith('/files/'):
            relative=Path(route[len('/files/'):]);candidate=(ROOT/relative).resolve()
            if relative.parts and relative.parts[0] in ('results','reference') and ROOT in candidate.parents and candidate.suffix.lower() in ('.html','.png','.csv','.json'):
                file=candidate
        if file and file.is_file():
            import mimetypes
            return self.send_bytes(file.read_bytes(),mimetypes.guess_type(file.name)[0] or 'application/octet-stream')
        self.send_json({'error':'没有找到该页面或文件。'},404)

    def do_POST(self):
        if urlsplit(self.path).path!='/api/predict':
            return self.send_json({'error':'未知操作。'},404)
        if not secrets.compare_digest(self.headers.get('X-CV-Token',''),TOKEN):
            return self.send_json({'error':'页面会话已失效，请刷新页面。'},403)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if length<=0 or length>MAX_UPLOAD*1.4+4096:
                return self.send_json({'error':'图片不能超过 10 MB。'},413)
            payload=json.loads(self.rfile.read(length))
            if not isinstance(payload,dict):raise ValueError('请求数据无效。')
            with LOCK:
                result=predict(payload)
            self.send_json(result)
        except (ValueError,KeyError,TypeError) as exc:
            self.send_json({'error':str(exc)},400)
        except Exception as exc:
            print('识别失败：',repr(exc),flush=True)
            self.send_json({'error':'模型加载或预测失败。请核对模型与网络是否对应，并查看启动窗口的具体错误。'},500)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=7861 if IS_LENET else 7862)
    parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args()
    if not 0<=args.port<=65535:parser.error('端口须在 0 到 65535 之间')
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    os.environ['KERAS_BACKEND']='torch'
    os.environ.pop('TF_USE_LEGACY_KERAS',None)
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
    os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
    os.environ.setdefault('OMP_NUM_THREADS','2')
    try:
        server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    except OSError:
        print('端口已占用。请打开之前的页面，或关闭之前的识别窗口后重试。也可用 --port 指定其他端口。',flush=True)
        return 1
    url=f'http://127.0.0.1:{server.server_port}'
    print('图片识别页面：'+url+'\n保留此窗口；结束时按 Ctrl+C。首次加载模型可能需要片刻。',flush=True)
    if not args.no_browser:webbrowser.open(url)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
