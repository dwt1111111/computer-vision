from common import *
from sklearn.cluster import MeanShift,estimate_bandwidth
from sklearn.datasets import make_blobs
centers=[[2,2,2],[7,7,7],[5,13,13]]
results={};fig=plt.figure(figsize=(10,3.8))
for i,std in enumerate([.3,.6,1.]):
    X,_=make_blobs(n_samples=150,centers=centers,
                   cluster_std=std,random_state=42)
    model=MeanShift().fit(X);c=model.cluster_centers_
    results[str(std)]={'centers':c.tolist(),'labels':model.labels_.tolist(),
        'counts':np.bincount(model.labels_).tolist(),
        'bandwidth':float(estimate_bandwidth(X))}
    ax=fig.add_subplot(1,3,i+1,projection='3d',computed_zorder=False)
    ax.scatter(*X.T,c=model.labels_,s=12,cmap='viridis')
    ax.scatter(*c.T,c='red',marker='x',s=90,linewidth=2,zorder=10,depthshade=False)
    ax.set_title(f'std={std}, K={len(c)}')
fig.tight_layout();save('t2_std')
X,_=make_blobs(n_samples=150,centers=centers,
               cluster_std=.6,random_state=42)
fig=plt.figure(figsize=(10,3.8))
for i,bw in enumerate([.6,2.,8.]):
    m=MeanShift(bandwidth=bw).fit(X);c=m.cluster_centers_
    results['bw'+str(bw)]={'count':len(c),'centers':c.tolist()}
    ax=fig.add_subplot(1,3,i+1,projection='3d',computed_zorder=False)
    ax.scatter(*X.T,c=m.labels_,s=12,cmap='tab20')
    ax.scatter(*c.T,c='red',marker='x',s=65,zorder=10,depthshade=False)
    ax.set_title(f'bandwidth={bw}, K={len(c)}')
fig.tight_layout();save('t2_bandwidth');record('t2',results)
# 选做：缩小图像后，在颜色与空间联合特征上聚类。
rgb=np.array(Image.open(find('Lenna.png')).convert('RGB').resize((48,48)))
yy,xx=np.indices(rgb.shape[:2])
features=np.column_stack([rgb.reshape(-1,3)/255,
                         xx.ravel()/48*.3,yy.ravel()/48*.3])
ms=MeanShift(bandwidth=.18,bin_seeding=True).fit(features)
seg=(ms.cluster_centers_[ms.labels_,:3].reshape(rgb.shape)*255).clip(0,255).astype('uint8')
grid([('输入图像 48×48',rgb),(f'Mean Shift 颜色空间分割 K={len(ms.cluster_centers_)}',seg)],'t2_image',2)
