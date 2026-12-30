from common import *
import importlib.util
from skimage import color,segmentation
spec=importlib.util.spec_from_file_location('reference_slic',find('slic.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
def run(path,K,M,prefix):
    p=module.SLICProcessor(str(path),K,M)
    p.init_clusters();p.move_clusters();shots=[];changes=[]
    for i in range(10):
        before=p.label.copy()
        p.assignment();p.update_cluster()
        changes.append(int(np.count_nonzero(before!=p.label)))
        colors=np.array([[c.l,c.a,c.b] for c in p.clusters])
        rgb=color.lab2rgb(colors[p.label])
        Image.fromarray((rgb*255).astype('uint8')).save(FIG/f'{prefix}_{i}.png')
        shots.append(rgb)
    return shots,{'requested':K,'actual':len(np.unique(p.label)),
                  'S':p.S,'changed_pixels':changes}
results={};items=[]
for k in [200,300,500,1000]:
    shots,info=run(find('Lenna.png'),k,40,f't3_k{k}')
    results[str(k)]=info;items.append((f'K={k} 实际标签数={info["actual"]}',shots[-1]))
grid(items,'t3_k',2)
shots,results['M5']=run(find('Lenna.png'),500,5,'t3_m5')
grid([('K=500 M=5',shots[-1]),('K=500 M=40',Image.open(FIG/'t3_k500_9.png'))],'t3_m',2)
grid([(f'loop{i}',Image.open(FIG/f't3_k500_{i}.png')) for i in [0,1,4,9]],'t3_loop',4)
other=find('mecca06.jpg')
shots,results['other']=run(other,300,40,'t3_other')
grid([('替换输入 mecca06.jpg',Image.open(other)),('K=300 M=40 第10轮',shots[-1])],'t3_other',2)
record('t3',results)
