import os
os.environ['KERAS_BACKEND']='torch'
from pathlib import Path
import numpy as np,torch,keras
from train_lenet_main import LeNet
root=Path(__file__).resolve().parent
net=LeNet();net.load_state_dict(torch.load(root/'runs/lenet/baseline.pth',weights_only=True));net.eval()
model=keras.Sequential([
    keras.layers.Input((28,28,1)),
    keras.layers.Conv2D(6,5,padding='same',activation='tanh'),
    keras.layers.AveragePooling2D(2),
    keras.layers.Conv2D(16,5,activation='tanh'),
    keras.layers.AveragePooling2D(2),keras.layers.Flatten(),
    keras.layers.Dense(120,activation='tanh'),
    keras.layers.Dense(84,activation='tanh'),
    keras.layers.Dense(10,activation='softmax')])
for kl,tl in [(model.layers[0],net.features[0]),(model.layers[2],net.features[3])]:
    kl.set_weights([tl.weight.detach().numpy().transpose(2,3,1,0),tl.bias.detach().numpy()])
w=net.classifier[1].weight.detach().numpy().reshape(120,16,5,5).transpose(2,3,1,0).reshape(400,120)
model.layers[5].set_weights([w,net.classifier[1].bias.detach().numpy()])
for kl,tl in [(model.layers[6],net.classifier[3]),(model.layers[7],net.classifier[5])]:
    kl.set_weights([tl.weight.detach().numpy().T,tl.bias.detach().numpy()])
x=np.random.default_rng(42).random((8,28,28,1),dtype=np.float32)
with torch.inference_mode():
    a=net(torch.from_numpy(x.transpose(0,3,1,2))).softmax(1).numpy()
    b=model(x,training=False).detach().numpy()
assert np.max(np.abs(a-b))<1e-5
out=root/'lenet/lenet/results/local-LeNet';out.mkdir(parents=True,exist_ok=True)
model.save(out/'final-model.keras')
print('max prediction difference',np.max(np.abs(a-b)),flush=True)
p=root/'lenet/lenet/predict.py'
s=p.read_text(encoding='utf-8').replace('from tensorflow import keras','import keras')
s=s.replace('probabilities=np.asarray(model(tensor,training=False))[0]',
            'probabilities=model(tensor,training=False).detach().numpy()[0]')
p.write_text(s,encoding='utf-8')
