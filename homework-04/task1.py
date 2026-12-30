from common import *
X=np.array([[1,2],[1.5,1.8],[5,8],[8,8],[1,.6],
            [9,11],[8,2],[10,2],[9,3]])
def mean_shift(data,radius):
    centers=data.copy()
    for step in range(200):
        updated=[]
        for c in centers:
            near=data[np.linalg.norm(data-c,axis=1)<radius]
            updated.append(near.mean(0) if len(near) else c)
        new=np.unique(updated,axis=0)
        if new.shape==centers.shape and np.allclose(new,centers):
            return new,step+1
        centers=new
    raise RuntimeError('未收敛')
results={}
fig,axes=plt.subplots(1,3,figsize=(10,3.4))
for ax,r in zip(axes,[2,4,6]):
    c,n=mean_shift(X,r); results[str(r)]={'centers':c.tolist(),'iterations':n}
    ax.scatter(*X.T,s=45); ax.scatter(*c.T,c='red',marker='*',s=150)
    ax.set_title(f'radius={r}  中心数={len(c)}'); ax.grid(alpha=.2)
fig.tight_layout();save('t1_radius')
newX=np.vstack([X,[12,2]])
c,n=mean_shift(newX,4)
results['added']={'point':[12,2],'centers':c.tolist()}
plt.figure(figsize=(7,3.6));plt.scatter(*X.T,label='原样本')
plt.scatter(12,2,marker='^',s=100,label='新增 (12,2)')
plt.scatter(*c.T,marker='*',s=180,c='red',label='更新后中心')
plt.legend();plt.grid(alpha=.2);save('t1_added');record('t1',results)
