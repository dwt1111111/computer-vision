from pathlib import Path
import json,time
import cv2,numpy as np
from threadpoolctl import threadpool_limits
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs'/'bow';OUT.mkdir(parents=True,exist_ok=True)

def main():
    threadpool_limits(6)
    cv2.setNumThreads(2);cv2.setRNGSeed(42);rng=np.random.default_rng(42)
    base=ROOT/'bow'/'dataset'
    classes=sorted(p.name for p in (base/'train').iterdir() if p.is_dir())
    def read(split):
        paths=[];labels=[]
        for label,name in enumerate(classes):
            for p in sorted((base/split/name).glob('*')):
                if p.suffix.lower() in ['.jpg','.jpeg','.png']:paths.append(p);labels.append(label)
        return paths,np.array(labels)
    tr,y=read('train');te,ty=read('test')
    results={};vectors={}
    for name,detector in [('SIFT',cv2.SIFT_create(nfeatures=400)),('ORB',cv2.ORB_create(nfeatures=400))]:
        begin=time.perf_counter();des=[]
        for path in tr+te:
            image=cv2.imread(str(path),0)
            if image is None:raise ValueError(str(path))
            h,w=image.shape;image=cv2.resize(image,(round(w*min(1,320/max(h,w))),round(h*min(1,320/max(h,w)))))
            _,d=detector.detectAndCompute(image,None)
            # ORB binary descriptors are unpacked for Euclidean k-means.
            # Squared Euclidean distance on bits equals Hamming distance.
            if d is not None:d=np.unpackbits(d,axis=1).astype(np.float32) if name=='ORB' else d.astype(np.float32)
            des.append(d)
        pool=np.concatenate([d for d in des[:len(tr)] if d is not None])
        if len(pool)>100000:pool=pool[rng.choice(len(pool),100000,replace=False)]
        km=MiniBatchKMeans(n_clusters=50,random_state=42,n_init=3,batch_size=2048).fit(pool)
        hist=[]
        for d in des:
            h=np.zeros(50) if d is None else np.bincount(km.predict(d),minlength=50)
            hist.append(h/max(h.sum(),1))
        # Root histogram reduces domination by very frequent words.
        feat=np.sqrt(np.array(hist));vectors[name]=feat
        scaler=StandardScaler().fit(feat[:len(tr)])
        model=SVC(kernel='linear',C=1).fit(scaler.transform(feat[:len(tr)]),y)
        pred=model.predict(scaler.transform(feat[len(tr):]))
        results[name]=dict(accuracy=float(accuracy_score(ty,pred)),seconds=time.perf_counter()-begin,empty_train=sum(d is None for d in des[:len(tr)]),empty_test=sum(d is None for d in des[len(tr):]),correct=int((pred==ty).sum()))
        results[name]['confusion']=confusion_matrix(ty,pred).tolist()
        print(name,results[name],flush=True)
    feat=normalize(np.concatenate([vectors['SIFT'],vectors['ORB']],axis=1))
    scaler=StandardScaler().fit(feat[:len(tr)])
    clf=SVC(kernel='linear',C=1).fit(scaler.transform(feat[:len(tr)]),y)
    pred=clf.predict(scaler.transform(feat[len(tr):]))
    results['SIFT+ORB']=dict(accuracy=float(accuracy_score(ty,pred)),correct=int((pred==ty).sum()),confusion=confusion_matrix(ty,pred).tolist())
    report=dict(seed=42,clusters=50,classes=classes,train_count=len(tr),test_count=len(te),results=results)
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2))
    fig,axs=plt.subplots(1,3,figsize=(12,3.7))
    for ax,(name,r) in zip(axs,results.items()):
        cm=np.array(r['confusion']);ax.imshow(cm,cmap='Blues')
        for i in range(len(classes)):
            for j in range(len(classes)):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        ax.set(xticks=range(len(classes)),yticks=range(len(classes)),xticklabels=classes,yticklabels=classes,title=f'{name} {r["accuracy"]:.2%}',xlabel='Predicted',ylabel='True')
        plt.setp(ax.get_xticklabels(),rotation=35)
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=170);plt.close(fig)
    print('DONE',report,flush=True)
if __name__=='__main__':main()
