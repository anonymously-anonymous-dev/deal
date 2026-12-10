from torchvision.models import resnet50, ResNet50_Weights, resnet18, ResNet18_Weights
from torch import nn
import torch.nn.functional as F
import torch



#adjust resnet50 to my dataset
class Resnet18_CIFAR10(nn.Module):
    
    def __init__(self):
        
        super().__init__()
        
        # # downloading resent50 pretrained on ImageNet 
        # self.rn50 = resnet18(
        #     weights=ResNet50_Weights.IMAGENET1K_V1, 
        #     progress=True
        # )
        self.backbone = resnet18()
        
        self.dropout = torch.nn.Dropout(0.5)
        
        self.fl1 = nn.Linear(1000, 256)
        self.fc = nn.Linear(256, 10)
        
        return
    
        
    def forward(self, X):
        
        X = self.backbone(X)
        X = X.view(len(X), -1)
        X = F.relu(self.fl1(X))
        X = self.dropout(X)
        X = self.fc(X)
        
        X = F.log_softmax(X, dim=1)
        
        return X
    

class Resnet18_TinyImagenet_Deprecated(nn.Module):
    
    def __init__(self):
        
        super().__init__()
        
        # # downloading resent50 pretrained on ImageNet 
        # self.rn50 = resnet18(
        #     weights=ResNet50_Weights.IMAGENET1K_V1, 
        #     progress=True
        # )
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1, progress=True)
        
        self.dropout = torch.nn.Dropout(0.5)
        self.fc = nn.Linear(1000, 200)
        
        return
    
        
    def forward(self, X):
        
        X = self.backbone(X)
        X = X.view(len(X), -1)
        X = self.dropout(X)
        X = self.fc(X)
        
        X = F.log_softmax(X, dim=1)
        
        return X
    
    
class Resnet18_TinyImagenet(nn.Module):
    
    def __init__(self):
        
        super().__init__()
        
        # # downloading resent50 pretrained on ImageNet 
        # self.rn50 = resnet18(
        #     weights=ResNet50_Weights.IMAGENET1K_V1, 
        #     progress=True
        # )
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1, progress=True)
        self.backbone.avgpool = torch.nn.AdaptiveAvgPool2d(1)
        num_ftrs = self.backbone.fc.in_features
        self.backbone.fc = torch.nn.Linear(num_ftrs, 200)
        self.backbone.conv1 = torch.nn.Conv2d(3, 64, kernel_size=(3,3), stride=(1,1), padding=(1,1), bias=False)
        self.backbone.maxpool = nn.Sequential()
        
        return
    
        
    def forward(self, X):
        X = self.backbone(X)
        X = F.log_softmax(X, dim=1)
        return X
    
    
    
class Resnet18_Smaller_Imagenet(nn.Module):
    
    def __init__(self):
        
        super().__init__()
        
        # # downloading resent50 pretrained on ImageNet 
        # self.rn50 = resnet18(
        #     weights=ResNet50_Weights.IMAGENET1K_V1, 
        #     progress=True
        # )
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1, progress=True)
        self.backbone.avgpool = torch.nn.AdaptiveAvgPool2d(1)
        num_ftrs = self.backbone.fc.in_features
        self.backbone.fc = torch.nn.Linear(num_ftrs, 1000)
        self.backbone.conv1 = torch.nn.Conv2d(3, 64, kernel_size=(3,3), stride=(1,1), padding=(1,1), bias=False)
        self.backbone.maxpool = nn.Sequential()
        
        return
    
        
    def forward(self, X):
        X = self.backbone(X)
        X = F.log_softmax(X, dim=1)
        return X
    
    
    