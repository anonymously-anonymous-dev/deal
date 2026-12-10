import torch
import numpy as np


from .simple_backdoor import Simple_Backdoor



class Adap_Patch_Backdoor(Simple_Backdoor):
    
    def __init__(self, data, backdoor_configuration = ..., model=None, attack_name = 'vtba', **kwargs):
        super().__init__(data, backdoor_configuration, model, attack_name, **kwargs)
        self.num_channels = 1 if self.data_name in ['mnist'] else 3
        return
    
    
    def poison_data(self):
        
        super().poison_data()
        
        self.train.poisoner_fn = self.poison_train
        
        return
    
    
    def poison_train(self, x, y, **kwargs):
        
        min_value = torch.min(x) if torch.max(x)>torch.min(x) else 0
        max_value = torch.max(x) if torch.max(x)>torch.min(x) else 1
        
        trigger_mask = torch.tensor(np.random.randint(0, 2, size=self.triggers[0].shape[1:]).astype(np.float32))
        trigger_mask = torch.stack([trigger_mask]*self.num_channels, dim=0)
        label = self.targets[0] if np.random.uniform(0, 1)<0.5 else y
        
        return torch.clamp(x + trigger_mask*self.triggers[0]*(max_value-min_value), min_value, max_value), label
    
    