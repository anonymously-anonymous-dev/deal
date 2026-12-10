from pathlib import Path
import torchvision
import numpy as np
from tinyimagenet import TinyImageNet


from ..torch_dataset import Torch_Dataset
from ..torch_subdataset import Client_SubDataset

from _0_general_ML.local_config import dataset_folder



class Tiny_Imagenet_30(Torch_Dataset):
    
    def __init__(
        self,
        preferred_size: int=128,
        data_means = [0.485, 0.456, 0.406],
        data_stds = [0.229, 0.224, 0.225],
        **kwargs
    ):
        
        super().__init__(
            data_name='cifar10',
            preferred_size=preferred_size,
            data_means=data_means,
            data_stds=data_stds
        )
        
        self.renew_data()
        self.channels = 3
        self.num_classes = 30
        
        return
    
    
    def renew_data(
        self, **kwargs
    ):
        
        test_transform = []
        if self.preferred_size:
            test_transform = [torchvision.transforms.Resize(self.preferred_size)]
        test_transform += [torchvision.transforms.ToTensor()] # convert the image to tensor so that it can work with torch
        test_transform +=  [torchvision.transforms.Normalize(tuple(self.data_means), tuple(self.data_stds))] #Normalize all the images
        
        train_transform = []
        if self.preferred_size:
            train_transform = [torchvision.transforms.Resize(self.preferred_size)]
        train_transform += [torchvision.transforms.RandomHorizontalFlip()] # FLips the image w.r.t horizontal axis
        train_transform += [torchvision.transforms.RandomRotation((-7,7))]     #Rotates the image to a specified angel
        train_transform += [torchvision.transforms.RandomAffine(0, shear=10, scale=(0.8,1.2))] #Performs actions like zooms, change shear angles.
        train_transform += [torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)] # Set the color params
        train_transform += [torchvision.transforms.ToTensor()] # convert the image to tensor so that it can work with torch
        train_transform += [torchvision.transforms.Normalize(tuple(self.data_means), tuple(self.data_stds))] #Normalize all the images
        # train_transform += [torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]
        
        self.default_train_transform = torchvision.transforms.Compose(train_transform)
        self.default_test_transform = torchvision.transforms.Compose(test_transform)
        
        _train = TinyImageNet(root=dataset_folder, split="train", transform=self.default_train_transform)
        _test = TinyImageNet(root=dataset_folder, split="test", transform=self.default_train_transform)
        
        train_idcs = train_idcs[np.array(_train.targets)<30]
        test_idcs = test_idcs[np.array(_test.targets)<30]
        
        self.train = Client_SubDataset(self.train, train_idcs)
        self.test = Client_SubDataset(self.test, test_idcs)
        
        
        if self.preferred_size == 0:
            self.preferred_size = self.train[0][0].shape[1:]
        
        return
    

    def get_class_names(self):
        return np.arange(self.num_classes)
    
    