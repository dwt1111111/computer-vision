from pathlib import Path
import json, time, random
import numpy as np
import torch
from torch import nn
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'runs' / 'lenet'
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(6)
torch.manual_seed(42); np.random.seed(42); random.seed(42)

class LeNet(nn.Module):
    def __init__(self, extra=False):
        super().__init__()
        layers = [nn.Conv2d(1, 6, 5, padding=2), nn.Tanh(),
                  nn.AvgPool2d(2), nn.Conv2d(6, 16, 5), nn.Tanh(),
                  nn.AvgPool2d(2)]
        if extra:
            layers += [nn.Conv2d(16, 16, 3, padding=1), nn.Tanh()]
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(400, 120),
            nn.Tanh(), nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, 10))
    def forward(self, x):
        return self.classifier(self.features(x))

def evaluate(model, x, y):
    model.eval(); loss_sum = 0; probabilities = []
    with torch.inference_mode():
        for a, b in DataLoader(TensorDataset(x, y), batch_size=256):
            logits = model(a)
            loss_sum += nn.functional.cross_entropy(logits, b, reduction='sum').item()
            probabilities.append(logits.softmax(1))
    p = torch.cat(probabilities).numpy()
    return loss_sum / len(y), float((p.argmax(1) == y.numpy()).mean()), p

def main():
    train = MNIST(str(ROOT/'data'), train=True, download=True)
    test = MNIST(str(ROOT/'data'), train=False, download=True)
    x = train.data[:,None].float()/255; y = train.targets
    tx = test.data[:,None].float()/255; ty = test.targets
    # Keep the original overlapping validation protocol; report independent test.
    for extra in [False, True]:
        torch.manual_seed(42)
        model = LeNet(extra)
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        loader = DataLoader(TensorDataset(x,y), batch_size=32, shuffle=True,
                            generator=torch.Generator().manual_seed(42))
        history=[]; start=time.perf_counter()
        name='extra' if extra else 'baseline'
        for epoch in range(1,6):
            model.train(); loss_sum=0.; correct=0
            for a,b in loader:
                opt.zero_grad(); logits=model(a)
                loss=nn.functional.cross_entropy(logits,b)
                loss.backward(); opt.step()
                loss_sum+=loss.item()*len(b)
                correct+=(logits.argmax(1)==b).sum().item()
            vl,va,_=evaluate(model,x[:5000],y[:5000])
            row=dict(epoch=epoch,loss=loss_sum/len(y),accuracy=correct/len(y),
                     val_loss=vl,val_accuracy=va)
            history.append(row); print(name,row,flush=True)
        tl,ta,p=evaluate(model,tx,ty)
        torch.save(model.state_dict(),OUT/f'{name}.pth')
        np.savez(OUT/f'{name}-predictions.npz',probabilities=p,labels=ty.numpy())
        metrics=dict(model=name,epochs=5,train_count=len(y),test_count=len(ty),
                     test_loss=tl,test_accuracy=ta,seconds=time.perf_counter()-start,
                     parameters=sum(v.numel() for v in model.parameters()),history=history)
        (OUT/f'{name}.json').write_text(json.dumps(metrics,indent=2))
        print('FINAL',metrics,flush=True)
        fig,ax=plt.subplots(1,2,figsize=(10,3.5))
        for key,color in [('loss','tab:blue'),('val_loss','tab:orange')]:
            ax[0].plot(range(1,6),[r[key] for r in history],'o-',label=key)
        for key in ['accuracy','val_accuracy']:
            ax[1].plot(range(1,6),[r[key] for r in history],'o-',label=key)
        for a in ax: a.legend(); a.set_xlabel('Epoch'); a.grid(alpha=.2)
        ax[0].set_title('Loss'); ax[1].set_title('Accuracy')
        fig.tight_layout();fig.savefig(OUT/f'{name}-curves.png',dpi=160);plt.close(fig)
        cm=confusion_matrix(ty,p.argmax(1));np.savetxt(OUT/f'{name}-confusion.csv',cm,fmt='%d',delimiter=',')
        fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(cm,cmap='Blues')
        for i in range(10):
            for j in range(10): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=7,color='white' if cm[i,j]>500 else 'black')
        ax.set(xlabel='Predicted',ylabel='True',xticks=range(10),yticks=range(10))
        fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(OUT/f'{name}-confusion.png',dpi=150);plt.close(fig)
        ids=np.r_[np.flatnonzero(p.argmax(1)==ty.numpy())[:6],np.flatnonzero(p.argmax(1)!=ty.numpy())[:6]]
        fig,axs=plt.subplots(2,6,figsize=(11,5.2))
        for a,i in zip(axs.flat,ids):
            a.imshow(test.data[i],cmap='gray');a.axis('off')
            a.set_title(f'#{i} true={ty[i]}\npred={p[i].argmax()} ({p[i].max():.1%})',fontsize=9)
        fig.tight_layout(h_pad=2.5);fig.savefig(OUT/f'{name}-examples.png',dpi=160);plt.close(fig)

if __name__=='__main__': main()
