import os
os.environ['KERAS_BACKEND']='torch'
from common import *
import keras
X=np.array([[1,2],[3,4]],dtype='float32').reshape(1,2,2,1)
results={};fig,axes=plt.subplots(2,2,figsize=(9,7))
for ax,(s,k,w) in zip(axes.flat,[(3,1,1),(2,1,1),(3,2,1),(3,1,2)]):
    model=keras.Sequential([keras.Input((2,2,1)),
        keras.layers.Conv2DTranspose(1,k,strides=s,padding='valid')])
    model.set_weights([np.full((k,k,1,1),w,dtype='float32'),np.zeros(1)])
    Y=model.predict(X,verbose=0)[0,:,:,0]
    results[f's{s}_k{k}_w{w}']={'shape':list(Y.shape),'matrix':Y.tolist(),
                              'parameters':model.count_params()}
    print(s,k,w,Y.shape,Y,sep='\n')
    ax.imshow(Y,cmap='Blues',vmin=0,vmax=8)
    for (i,j),value in np.ndenumerate(Y):
        ax.text(j,i,f'{value:g}',ha='center',va='center',fontsize=12)
    ax.set_title(f'stride={s}, kernel={k}, weight={w}\n输出 {Y.shape[0]}×{Y.shape[1]}')
    ax.set_xticks([]);ax.set_yticks([])
fig.tight_layout();save('t5_matrix');record('t5',results)
