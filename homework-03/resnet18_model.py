"""CIFAR ResNet18, following weiaicunzai/pytorch-cifar100/models/resnet.py."""
import torch
from torch import nn

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels,out_channels,3,stride,1,bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels,out_channels,3,1,1,bias=False),
            nn.BatchNorm2d(out_channels))
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels,out_channels,1,stride,bias=False),
                nn.BatchNorm2d(out_channels))
    def forward(self,x):
        return nn.functional.relu(self.residual_function(x)+self.shortcut(x))

class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_channels=64
        self.conv1=nn.Sequential(nn.Conv2d(3,64,3,1,1,bias=False),
                                nn.BatchNorm2d(64),nn.ReLU(inplace=True))
        self.conv2_x=self.layer(64,1)
        self.conv3_x=self.layer(128,2)
        self.conv4_x=self.layer(256,2)
        self.conv5_x=self.layer(512,2)
        self.avg_pool=nn.AdaptiveAvgPool2d(1)
        self.fc=nn.Linear(512,100)
    def layer(self,channels,stride):
        blocks=[BasicBlock(self.in_channels,channels,stride),
                BasicBlock(channels,channels)]
        self.in_channels=channels
        return nn.Sequential(*blocks)
    def forward(self,x):
        for layer in [self.conv1,self.conv2_x,self.conv3_x,
                      self.conv4_x,self.conv5_x]:x=layer(x)
        return self.fc(torch.flatten(self.avg_pool(x),1))

def resnet18():return ResNet18()
