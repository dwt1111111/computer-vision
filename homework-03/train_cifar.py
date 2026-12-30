from pathlib import Path
import json,time,random,csv
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from torchvision import datasets,transforms
from resnet18_model import resnet18
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs'/'cifar';OUT.mkdir(parents=True,exist_ok=True)
MEAN=(.5070751592371323,.48654887331495095,.4409178433670343)
STD=(.2673342858792401,.2564384629170883,.27615047132568404)
def main():
    torch.set_num_threads(8);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    train_tf=transforms.Compose([transforms.RandomCrop(32,padding=4),
        transforms.RandomHorizontalFlip(),transforms.RandomRotation(15),
        transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    test_tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    train=datasets.CIFAR100(str(ROOT/'data'),train=True,transform=train_tf,download=True)
    test=datasets.CIFAR100(str(ROOT/'data'),train=False,transform=test_tf,download=True)
    model=resnet18().to(memory_format=torch.channels_last)
    opt=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=5e-4)
    criterion=nn.CrossEntropyLoss()
    def run(ds,training=False,batch=32):
        model.train(training);total_loss=0.;correct=0;ps=[];ys=[]
        loader=DataLoader(ds,batch_size=batch,shuffle=training,num_workers=0)
        with torch.set_grad_enabled(training):
            for a,b in loader:
                a=a.contiguous(memory_format=torch.channels_last)
                if training:opt.zero_grad(set_to_none=True)
                logits=model(a);loss=criterion(logits,b)
                if training:loss.backward();opt.step()
                total_loss+=loss.item()*len(b)
                correct+=(logits.argmax(1)==b).sum().item()
                if not training:ps.append(logits.softmax(1).detach().numpy());ys.append(b.numpy())
        return total_loss/len(ds),correct/len(ds),np.concatenate(ps) if ps else None,np.concatenate(ys) if ys else None
    # Separate smoke model so the formal run starts from a fresh initialization.
    a,b,_,_=run(Subset(train,range(128)),True)
    c,d,_,_=run(Subset(test,range(128)))
    (OUT/'smoke.json').write_text(json.dumps(dict(mode='smoke-test',train_count=128,test_count=128,epochs=1,train_loss=a,train_accuracy=b,test_loss=c,test_accuracy=d)))
    torch.manual_seed(42);model=resnet18().to(memory_format=torch.channels_last)
    opt=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=5e-4)
    history=[];start=time.perf_counter();best=0
    for epoch in range(1,2):
        begin=time.perf_counter()
        loss,acc,_,_=run(train,True)
        tl,ta,p,y=run(test,False,batch=128)
        row=dict(epoch=epoch,train_loss=loss,train_accuracy=acc,test_loss=tl,test_accuracy=ta,seconds=time.perf_counter()-begin)
        history.append(row)
        top5=float(np.any(np.argsort(p,axis=1)[:,-5:]==y[:,None],axis=1).mean())
        if ta>best:best=ta;torch.save(model.state_dict(),OUT/'best-model.pth')
        torch.save(model.state_dict(),OUT/'final-model.pth')
        metrics=dict(mode='complete',epochs=epoch,planned_epochs=1,train_count=50000,test_count=10000,batch_size=32,seed=42,optimizer='SGD momentum .9 weight_decay .0005',lr_schedule='0.1',test_accuracy=ta,test_loss=tl,top5_accuracy=top5,best_test_accuracy=best,seconds=time.perf_counter()-start,history=history,classes=test.classes)
        (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
        np.savez(OUT/'predictions.npz',probabilities=p,labels=y)
        print(row,'top5',top5,flush=True)
        fig,axs=plt.subplots(1,2,figsize=(10,3.5))
        for ax,keys in zip(axs,[['train_loss','test_loss'],['train_accuracy','test_accuracy']]):
            for key in keys:ax.plot(range(1,epoch+1),[r[key] for r in history],'o-',label=key)
            ax.legend();ax.grid(alpha=.2);ax.set_xlabel('Epoch')
        fig.tight_layout();fig.savefig(OUT/'curves.png',dpi=160);plt.close(fig)
    cm=confusion_matrix(y,p.argmax(1),labels=range(100));np.savetxt(OUT/'confusion.csv',cm,delimiter=',',fmt='%d')
    pairs=sorted([(int(cm[i,j]),i,j) for i in range(100) for j in range(100) if i!=j],reverse=True)[:12]
    fig,ax=plt.subplots(figsize=(10,5));ax.barh([f'{test.classes[i]} -> {test.classes[j]}' for _,i,j in pairs][::-1],[n for n,_,_ in pairs][::-1]);ax.set_xlabel('Misclassified test images');fig.tight_layout();fig.savefig(OUT/'confusion.png',dpi=160);plt.close(fig)
    ids=np.r_[np.flatnonzero(p.argmax(1)==y)[:6],np.flatnonzero(p.argmax(1)!=y)[:6]]
    fig,axs=plt.subplots(2,6,figsize=(12,5.8))
    for ax,i in zip(axs.flat,ids):
        ax.imshow(test.data[i]);ax.axis('off');ax.set_title(f'#{i} {test.classes[y[i]]}\n=> {test.classes[p[i].argmax()]}\n{p[i].max():.1%}',fontsize=8)
    fig.tight_layout(h_pad=3);fig.savefig(OUT/'examples.png',dpi=170);plt.close(fig)
    with (OUT/'history.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=history[0]);w.writeheader();w.writerows(history)
    print('DONE',flush=True)
if __name__=='__main__':main()
