import numpy as np
import torch
import torchvision
from copy import deepcopy


from _0_general_ML.data_utils.torch_dataset import Torch_Dataset

from utils_.torch_utils import get_data_samples_from_loader



class Client_SubDataset(torch.utils.data.Dataset):
    
    def __init__(
        self, 
        data: torch.utils.data.Dataset, indices,
        preferred_size: int|tuple = (224,224)
    ):
        
        super().__init__()
        
        self.data = data
        self.indices = indices
        
        # new_transform = []
        # remaining_transform = []
        # for t in self.data.transform.transforms:
        #     if isinstance(t, torchvision.transforms.Resize) or isinstance(t, torchvision.transforms.ToTensor) or isinstance(t, torchvision.transforms.Normalize):
        #         new_transform.append(t)
        #     else:
        #         remaining_transform.append(t)
        
        # # allowing transforms to work in the subdataset
        # self.default_transform = deepcopy(self.data.transform)
        # self.updated_transform = deepcopy(self.default_transform)
        # self.convert_to_pil_transform = torchvision.transforms.ToPILImage()
        # new_transform = torchvision.transforms.Compose([torchvision.transforms.Resize(self.preferred_size), torchvision.transforms.ToTensor()])
        # self.data.transform = new_transform
        # self.transform = self.data.transform
        
        if isinstance(self.data.targets, list): self.targets = torch.tensor(self.data.targets)[self.indices]
        else: self.targets = self.data.targets[self.indices].clone().detach()
        
        return
    
    
    def __getitem__(self, index):
        x, y = self.data.__getitem__(self.indices[index])
        return x, y
    
    
    def __len__(self):
        return len(self.indices)



class Client_SubDataset_Try(torch.utils.data.Dataset):
    
    def __init__(
        self, 
        data: torch.utils.data.Dataset, indices,
        preferred_size: int|tuple = (224,224)
    ):
        
        super().__init__()
        
        self.data = data
        self.indices = indices
        
        x = data.__getitem__(0)[0]
        self.preferred_size = x.shape[1:]
        # self.preferred_size = preferred_size
        
        self.convert_to_pil_transform = torchvision.transforms.ToPILImage()
        self.new_transform = torchvision.transforms.Compose([torchvision.transforms.Resize(self.preferred_size), torchvision.transforms.ToTensor()])
        self.default_transform = deepcopy(self.data.transform)
        self.data.transform = self.new_transform
        
        self.transform = deepcopy(self.default_transform)
        
        if isinstance(self.data.targets, list): self.targets = torch.tensor(self.data.targets)[self.indices]
        else: self.targets = self.data.targets[self.indices].clone().detach()
        
        return
    
    
    def reset_transforms(self, *args, **kwargs):
        self.transform = self.default_transform
        self.data.transform = self.new_transform
        return
    
    
    def update_transforms(self, transform: torchvision.transforms):
        self.transform = transform
        return
    
    
    def update_targets(self, indices, targets):
        self.targets[indices] = torch.tensor(targets).clone() if isinstance(targets, list) else targets.clone().detach()
        return
    
    
    def __getitem__(self, index):
        
        x, y = self.data.__getitem__(index)
            
        if self.transform:
            x = self.convert_to_pil_transform(x)
            x = self.transform(x)
        
        return x, y
    
    
    def __len__(self):
        return len(self.indices)



class Client_Torch_SubDataset(Torch_Dataset):
    
    def __init__(
        self, data: Torch_Dataset, 
        idxs: list, train_size: float=0.85
    ):
        
        super().__init__(
            data_name=data.data_name,
            preferred_size=data.preferred_size,
            data_means=data.data_means, data_stds=data.data_stds
        )
        
        self.num_classes = data.num_classes
        self.train_idxs = idxs[:int(train_size*len(idxs))]
        self.test_idxs = idxs[int(train_size*len(idxs)):]
        
        self.prepare_train_test_set(data)
        
        return
    
    
    def prepare_train_test_set(
        self, data: Torch_Dataset
    ):
        
        self.train = Client_SubDataset(data.train, self.train_idxs)
        self.test = Client_SubDataset(data.train, self.test_idxs)
        
        return
    
    
    
class Limited_Dataset(Torch_Dataset):
    
    def __init__(self, data: Torch_Dataset, size: int=10):
        
        self.main_data = data
        
        super().__init__(data.data_name, preferred_size=data.preferred_size, data_means=data.data_means, data_stds=data.data_stds)
        self.num_classes = data.num_classes
        self.channels = data.channels
        
        self.size = size
        
        self.renew_data()
        
        return
    
    
    def renew_data(self):
        
        indices = np.array([
            np.random.choice(
                np.where(np.array(self.main_data.test.targets)==target)[0], 
                size=self.size, replace=True
            ) 
            for target in range(self.main_data.num_classes)
        ]).reshape(-1)
        indices = np.random.choice(indices, size=len(indices), replace=False)
        self.train = Client_SubDataset(self.main_data.test, indices=indices)
        self.test = self.main_data.test
        
        # print(f'Len of train dataset is {self.train.__len__()} and indices: {indices.shape}')
        
        return
    
    
class Limited_Dataset_Efficient(Torch_Dataset):
    
    def __init__(self, data: Torch_Dataset, size: int=10, num_classes: int=None):
        
        self.main_data = data
        
        super().__init__(data.data_name, preferred_size=data.preferred_size, data_means=self.main_data.data_means, data_stds=self.main_data.data_stds)
        self.num_classes = data.num_classes if num_classes is None else num_classes
        self.channels = data.channels
        
        self.size = size
        
        self.renew_data()
        
        return
    
    
    def renew_data(self):
        
        size_data = min(self.main_data.train.__len__(), self.main_data.test.__len__())
        size_data = min(self.size, size_data)
        
        x, y = get_data_samples_from_loader(
            torch.utils.data.DataLoader(self.main_data.test, batch_size=256), 
            return_numpy=True
        )
        
        all_x, all_y = [], []
        for target in range(self.main_data.num_classes):
            if np.sum(np.array(y) == target) < 1:
                raise ValueError(f'Not enough samples for target {target} in the dataset {np.sum(np.array(y) == target)}.')
            indices = np.random.choice(np.where(np.array(self.main_data.test.targets) == target)[0], size=size_data, replace=True)
            _x, _y = x[indices], y[indices]
            all_x.append(_x)
            all_y.append(_y)
        
        all_x = np.vstack(all_x)
        all_y = np.hstack(all_y)
        dataset_ = torch.utils.data.TensorDataset(torch.tensor(all_x), torch.tensor(all_y))
        
        self.train = dataset_; self.test = dataset_
        self.train.targets = all_y.tolist(); self.test.targets = all_y.tolist()
        
        return
    
    
    