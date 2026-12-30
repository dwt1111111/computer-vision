"""本机网页入口：只负责文件上传、任务状态和结果展示。"""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit,parse_qs,unquote,quote
import argparse,html,json,mimetypes,secrets,threading,time,traceback,webbrowser
from engine import ROOT,metadata,run

def start(lab):
    meta=metadata(lab);folder=ROOT/meta['folder'];token=secrets.token_urlsafe(24)
    parser=argparse.ArgumentParser(description=meta['name']+' 网页入口')
    parser.add_argument('--port',type=int,default=meta['port']);parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args();lock=threading.Lock();state={'status':'idle'}
    def url(path):return '/files/'+quote(Path(path).resolve().relative_to(folder.resolve()).as_posix(),safe='/')
    def worker(source,device,notebook):
        try:
            result=run(lab,input_path=source,device=device,notebook=notebook)
            out=Path(result['output']);files=[]
            for p in sorted(out.rglob('*')):
                if p.is_file():files.append({'name':p.relative_to(out).as_posix(),'url':url(p),'kind':p.suffix.lower()})
            with lock:state.update(status='complete',summary=result['summary'],files=files,report_url=url(out/'index.html'))
        except Exception as e:
            traceback.print_exc()
            with lock:state.update(status='failed',error=str(e))
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def send_json(self,data,code=200):
            raw=json.dumps(data,ensure_ascii=False).encode();self.send_response(code);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/':
                text=(ROOT/'support/web.html').read_text(encoding='utf-8').replace('__TITLE__',html.escape(meta['name'])).replace('__TOKEN__',json.dumps(token))
                raw=text.encode();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw);return
            if path=='/api/state':
                with lock:data=dict(state)
                data.update(lab=meta,samples=[{'name':p.name,'path':p.relative_to(folder).as_posix(),'url':url(p)} for p in (folder/'images').glob('*') if p.suffix.lower() in ['.jpg','.png','.mp4','.avi']],reference='/files/reference/index.html')
                self.send_json(data);return
            if path.startswith('/files/'):
                candidate=(folder/unquote(path[len('/files/'):])).resolve()
                if not candidate.is_relative_to(folder.resolve()) or not candidate.is_file():self.send_error(404);return
                relative=candidate.relative_to(folder.resolve())
                if relative.parts[0] not in ['images','reference','results']:self.send_error(403);return
                size=candidate.stat().st_size;start_byte=0;end_byte=size-1;code=200
                if self.headers.get('Range','').startswith('bytes='):
                    try:
                        values=self.headers['Range'][6:].split('-',1)
                        if not values[0]:
                            start_byte=max(0,size-int(values[1]));end_byte=size-1
                        else:
                            start_byte=int(values[0]);end_byte=min(size-1,int(values[1]) if values[1] else size-1)
                        if start_byte>end_byte or start_byte<0:raise ValueError()
                        code=206
                    except ValueError:self.send_error(416);return
                content=mimetypes.guess_type(candidate.name)[0] or 'application/octet-stream'
                self.send_response(code);self.send_header('Content-Type',content);self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end_byte-start_byte+1))
                if code==206:self.send_header('Content-Range',f'bytes {start_byte}-{end_byte}/{size}')
                self.end_headers()
                try:
                    with candidate.open('rb') as f:
                        f.seek(start_byte);remaining=end_byte-start_byte+1
                        while remaining:
                            chunk=f.read(min(256*1024,remaining))
                            if not chunk:break
                            self.wfile.write(chunk);remaining-=len(chunk)
                except (BrokenPipeError,ConnectionResetError):pass
                return
            self.send_error(404)
        def do_POST(self):
            if urlsplit(self.path).path!='/api/run':self.send_error(404);return
            if not secrets.compare_digest(self.headers.get('X-Lab-Token',''),token):self.send_json({'error':'请刷新本机实验页面后重试。'},403);return
            with lock:
                if state['status']=='running':self.send_json({'error':'当前实验仍在运行，请等待完成。'},409);return
                state.clear();state.update(status='running',started=time.time())
            try:
                length=int(self.headers.get('Content-Length','0'))
                if length<0 or length>200*1024*1024:raise ValueError('单个文件请控制在200 MB以内。')
                body=self.rfile.read(length);query=parse_qs(urlsplit(self.path).query);source=None;device='auto';notebook=None
                if self.headers.get('Content-Type','').startswith('application/json'):
                    request=json.loads(body or b'{}');sample=request.get('sample');device=request.get('device','auto');notebook=request.get('notebook')
                    if sample:
                        allowed={p.relative_to(folder).as_posix() for p in (folder/'images').glob('*') if p.is_file()}
                        if sample not in allowed:raise ValueError('请选择本页提供的样例。')
                        source=None if sample==meta.get('default_sample') else folder/sample
                else:
                    name=Path(query.get('filename',['input.mp4'])[0]).name;ext=Path(name).suffix.lower();device=query.get('device',['auto'])[0]
                    if ext not in meta['extensions']:raise ValueError('请选择本实验支持的图片或视频格式。')
                    uploads=folder/'results/_uploads';uploads.mkdir(parents=True,exist_ok=True);source=uploads/(secrets.token_hex(8)+ext);source.write_bytes(body)
                if device not in ['auto','cpu','cuda']:raise ValueError('运行设备无效。')
                threading.Thread(target=worker,args=(source,device,notebook),daemon=True).start();self.send_json({'status':'running'},202)
            except Exception as e:
                with lock:state.update(status='failed',error=str(e))
                self.send_json({'error':str(e)},400)
    server=ThreadingHTTPServer((args.host,args.port),Handler)
    address=f'http://127.0.0.1:{args.port}'
    print(meta['name'],address,flush=True)
    if not args.no_browser:webbrowser.open(address)
    try:server.serve_forever()
    except KeyboardInterrupt:print('\n网页服务已停止。')
    finally:server.server_close()
