"""Prepare local model metadata and dataset examples for the two web pages."""
from pathlib import Path
import json
import shutil
from PIL import Image
from torchvision.datasets import MNIST, CIFAR100

ROOT = Path(__file__).resolve().parent

def save_manifest(folder, samples):
    (folder / 'images').mkdir(parents=True, exist_ok=True)
    (folder / 'images/manifest.json').write_text(
        json.dumps(samples, ensure_ascii=False, indent=2), encoding='utf-8')

def main():
    lenet = ROOT / 'lenet/lenet'
    samples = []
    try:
        test = MNIST(str(ROOT / 'data'), train=False, download=False)
    except RuntimeError:
        print('MNIST 尚未下载；可先运行 train_lenet_main.py。')
    else:
        for digit in range(10):
            index = (test.targets == digit).nonzero()[0].item()
            filename = f'mnist-{digit}.png'
            (lenet / 'images').mkdir(parents=True, exist_ok=True)
            Image.fromarray(test.data[index].numpy()).save(lenet / 'images' / filename)
            samples.append(dict(file=filename, title=str(digit), source='MNIST',
                                expected=str(digit), license='MNIST dataset'))
    save_manifest(lenet, samples)

    cifar = ROOT / 'cifar100'
    samples = []
    try:
        test = CIFAR100(str(ROOT / 'data'), train=False, download=False)
    except RuntimeError:
        print('CIFAR100 尚未下载；可先运行 train_cifar.py。')
    else:
        for label in ['bus', 'apple', 'bicycle', 'butterfly', 'sunflower', 'turtle']:
            index = test.targets.index(test.classes.index(label))
            filename = f'cifar-{label}.png'
            (cifar / 'images').mkdir(parents=True, exist_ok=True)
            Image.fromarray(test.data[index]).save(cifar / 'images' / filename)
            samples.append(dict(file=filename, title=label, source='CIFAR100',
                                expected=label, license='CIFAR100 dataset'))
    save_manifest(cifar, samples)
    weights = ROOT / 'runs/cifar/final-model.pth'
    if weights.exists():
        target = cifar / 'results/local-ResNet18'
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(weights, target / 'final-model.pth')
        metrics = json.loads((weights.parent / 'metrics.json').read_text(encoding='utf-8'))
        metrics['network'] = 'resnet18'
        (target / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    else:
        print('尚无 CIFAR100 权重；完成训练后重新运行本脚本。')
    print('网页资源已准备。')

if __name__ == '__main__':
    main()
