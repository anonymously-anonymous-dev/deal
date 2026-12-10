from torchvision.models import resnet50, ResNet50_Weights, resnet18, ResNet18_Weights
from torchvision.models import vit_b_16, ViT_B_16_Weights

from torch import nn
import torch.nn.functional as F
import torch



class ViT_B_Imagenet30(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.backbone = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1, progress=True)
        self.dropout = torch.nn.Dropout(0.5)
        # self.fl1 = nn.Linear(1000, 256)
        self.fc = nn.Linear(1000, 30)
        return
    
        
    def forward(self, X):
        X = self.backbone(X)
        X = X.view(len(X), -1)
        # X = F.relu(self.fl1(X))
        X = self.dropout(X)
        X = self.fc(X)
        
        X = F.log_softmax(X, dim=1)
        return X
    
    