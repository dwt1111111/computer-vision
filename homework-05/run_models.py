import os,sys,runpy,torch
from pathlib import Path
root=Path(__file__).resolve().parent
os.environ['OMP_NUM_THREADS']='4'
torch.set_num_threads(4);torch.manual_seed(0)
mode=sys.argv[1]
if mode=='v1':
 p=root/'src/05-YOLOv1';os.chdir(p);sys.path.insert(0,str(p));sys.argv=['demo_cpu.py'];runpy.run_path('demo_cpu.py',run_name='__main__')
if mode=='v3':
 p=root/'src/yolo_v3-master';sys.path.insert(0,str(p));sys.argv=['run_inference.py','--image',str(p/'imgs/dog-cycle-car.png')];runpy.run_path(str(p/'course_support/run_inference.py'),run_name='__main__')
if mode=='v3train':
 p=root/'src/yolo_v3-master';sys.path.insert(0,str(p));sys.argv=['run_train_one_batch.py'];runpy.run_path(str(p/'course_support/run_train_one_batch.py'),run_name='__main__')
if mode=='faster':
 import json
 from PIL import Image
 p=root/'src/py-faster-rcnn-master';imgs=p/'data/demo';files=sorted(imgs.glob('*.jpg'))[:2]
 data={'images':[{'id':i+1,'file_name':f.name,'width':Image.open(f).width,'height':Image.open(f).height} for i,f in enumerate(files)],'annotations':[],'categories':[]}
 ann=root/'inference_image_list.json';ann.write_text(json.dumps(data))
 sys.path.insert(0,str(p/'course_support'));os.chdir(root)
 sys.argv=['fasterrcnn_course.py','--mode','infer','--images',str(imgs),'--ann',str(ann),'--limit','2']
 runpy.run_path(str(p/'course_support/fasterrcnn_course.py'),run_name='__main__')
