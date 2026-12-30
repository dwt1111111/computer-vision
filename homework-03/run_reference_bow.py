from pathlib import Path
import importlib.util,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,cv2
from types import SimpleNamespace
from threadpoolctl import threadpool_limits
from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.cluster import KMeans
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs'/'bow';OUT.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('reference',ROOT/'bow'/'Code Files'/'BoW.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
np.random.seed(42);cv2.setNumThreads(2)
threadpool_limits(6)
# Compatibility with current OpenCV; numerical algorithm is unchanged.
m.cv2.xfeatures2d=SimpleNamespace(SIFT_create=cv2.SIFT_create)
# Predict a whole descriptor matrix once instead of one Python call per point.
def extract(kmeans,descriptor_list,image_count,no_clusters):
    return np.array([np.bincount(kmeans.predict(d),minlength=no_clusters)
                     if d is not None else np.zeros(no_clusters)
                     for d in descriptor_list],dtype=float)
m.extractFeatures=extract
m.clusterDescriptors=lambda d,k:KMeans(n_clusters=k,random_state=42,n_init=1).fit(d)
def plot_show():
    for n in plt.get_fignums():
        plt.figure(n).savefig(OUT/f'reference-figure-{n}.png',dpi=160,bbox_inches='tight')
m.plt.show=plot_show
def accuracy(true,pred):
    metrics=dict(accuracy=float(accuracy_score(true,pred)),test_count=len(true),
                 correct=sum(a==b for a,b in zip(true,pred)),confusion=confusion_matrix(true,pred).tolist())
    (OUT/'reference.json').write_text(json.dumps(metrics,indent=2))
    print('FINAL',metrics,flush=True)
m.findAccuracy=accuracy
m.execute(str(ROOT/'bow'/'dataset'/'train'),str(ROOT/'bow'/'dataset'/'test'),50,'linear')
