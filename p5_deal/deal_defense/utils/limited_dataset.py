import numpy as np
import torch, torchvision



from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from _0_general_ML.data_utils.torch_subdataset import Client_SubDataset, Limited_Dataset

from _1_adversarial_ML.backdoor_attacks.simple_backdoor import Simple_Backdoor

from utils_.torch_utils import get_data_samples_from_loader



class Limited_Dataset_Poisoned_(Simple_Backdoor):
    
    def __init__(self, data, size: int=20, references_type: str=None, **kwargs):
        
        attack_name = 'none'
        if isinstance(data, Simple_Backdoor):
            attack_name = data.attack_name
        
        super().__init__(data, backdoor_configuration={}, attack_name=attack_name, **kwargs)
        
        self.data = data
        self.num_classes = data.num_classes
        self.size = size
        self.references_type = references_type
        
        self.renew_data()
        
        return
    
    
    def update_train(self, x: np.ndarray, y: np.ndarray):
        self.train = torch.utils.data.TensorDataset(torch.tensor(x), torch.tensor(y))
        self.train.transform = None
        self.train.targets = torch.tensor(y)
        return
    
        
    def update_test(self, x: np.ndarray, y: np.ndarray):
        self.test = torch.utils.data.TensorDataset(torch.tensor(x), torch.tensor(y))
        self.test.transform = None
        self.test.targets = torch.tensor(y)
        return
    
    
    def renew_data(self):
        
        # self.ood_data = GTSRB(preferred_size=self.data.preferred_size, data_means=self.data.data_means, data_stds=self.data.data_stds)
        _indices = []
        for target in range(self.data.num_classes):
            if target in np.array(self.data.test.targets):
                _indices += np.random.choice(np.where(np.array(self.data.test.targets)==target)[0], size=self.size, replace=True).tolist()
        indices = np.array(_indices).reshape(-1)
        indices = np.random.choice(indices, size=len(indices), replace=False)
        self.train = Client_SubDataset(self.data.test, indices=indices)
        
        if self.references_type is not None:
            self.targets = [0]
            class_name = self.get_class_names()[self.targets[0]]
            class_name = 'airplane' if self.data.data_name=='cifar10' else class_name
            class_name = 'apple' if self.data.data_name=='cifar100' else class_name
            class_name = 'tench' if 'imagenet' in self.data.data_name else class_name
            x, y = get_data_samples_from_loader(torch.utils.data.DataLoader(self.train, batch_size=64, shuffle=False), return_numpy=True)
            xl = np.load(f'__things_to_save__/{class_name}_images_{self.references_type}.npz')['arr_0']
            xl = torchvision.transforms.functional.resize(torch.tensor(xl.transpose(0, 3, 1, 2)), size=self.data.preferred_size).numpy()
            xl = (xl - np.array(self.data_means).reshape(1, -1, 1, 1))/np.array(self.data_stds).reshape(1, -1, 1, 1)
            x[y==self.targets[0]] = xl[np.random.choice(len(xl), size=np.sum(y==self.targets[0]).astype('int'), replace=True)]
            self.update_train(x, y)

        self.test = self.data.test
        self.poisoned_test = self.data.poisoned_test if isinstance(self.data, Simple_Backdoor) else self.test
        
        # print(self.train.__len__(), self.test.__len__(), self.poisoned_test.__len__())
        
        return
    
    
class Limited_Dataset_Poisoned(Torch_Dataset):
    
    def __init__(self, data, size: int=20, references_type: str=None, **kwargs):
        
        attack_name = 'none'
        if isinstance(data, Simple_Backdoor):
            attack_name = data.attack_name
        
        super().__init__(data.data_name, preferred_size=data.preferred_size, data_means=data.data_means, data_stds=data.data_stds)
        
        self.data = data
        self.num_classes = data.num_classes
        self.size = size
        self.references_type = references_type
        
        self.renew_data()
        
        return
    
    
    def update_train(self, x: np.ndarray, y: np.ndarray):
        self.train = torch.utils.data.TensorDataset(torch.tensor(x), torch.tensor(y))
        self.train.transform = None
        self.train.targets = torch.tensor(y)
        return
    
        
    def update_test(self, x: np.ndarray, y: np.ndarray):
        self.test = torch.utils.data.TensorDataset(torch.tensor(x), torch.tensor(y))
        self.test.transform = None
        self.test.targets = torch.tensor(y)
        return
    
    
    def renew_data(self):
        
        # self.ood_data = GTSRB(preferred_size=self.data.preferred_size, data_means=self.data.data_means, data_stds=self.data.data_stds)
        _indices = []
        for target in range(self.data.num_classes):
            if target in np.array(self.data.test.targets):
                _indices += np.random.choice(np.where(np.array(self.data.test.targets)==target)[0], size=self.size, replace=True).tolist()
        indices = np.array(_indices).reshape(-1)
        indices = np.random.choice(indices, size=len(indices), replace=False)
        self.train = Client_SubDataset(self.data.test, indices=indices)
        
        if self.references_type is not None:
            self.targets = [0]
            class_name = self.get_class_names()[self.targets[0]]
            class_name = 'airplane' if self.data.data_name=='cifar10' else class_name
            class_name = 'apple' if self.data.data_name=='cifar100' else class_name
            class_name = 'tench' if 'imagenet' in self.data.data_name else class_name
            x, y = get_data_samples_from_loader(torch.utils.data.DataLoader(self.train, batch_size=64, shuffle=False), return_numpy=True)
            xl = np.load(f'__things_to_save__/{class_name}_images_{self.references_type}.npz')['arr_0']
            xl = torchvision.transforms.functional.resize(torch.tensor(xl.transpose(0, 3, 1, 2)), size=self.data.preferred_size).numpy()
            xl = (xl - np.array(self.data_means).reshape(1, -1, 1, 1))/np.array(self.data_stds).reshape(1, -1, 1, 1)
            x[y==self.targets[0]] = xl[np.random.choice(len(xl), size=np.sum(y==self.targets[0]).astype('int'), replace=True)]
            self.update_train(x, y)

        self.test = self.data.test
        
        return
    
    