import torch
import numpy as np


from .invisible_backdoor import Invisible_Backdoor



class Adap_Blend_Backdoor(Invisible_Backdoor):
    
    def __init__(self, data, backdoor_configuration: dict={}, attack_name='abba', **kwargs):
        
        default_backdoor_coniguration = {
            'blend_alpha_train': 0.15,
            'blend_alpha_test': 0.2,
            'eta_regularization': 0.5
        }
        for key in default_backdoor_coniguration.keys():
            if key not in backdoor_configuration.keys():
                backdoor_configuration[key] = default_backdoor_coniguration[key]
        
        self.eta = backdoor_configuration['eta_regularization']
        self.alpha_train = backdoor_configuration['blend_alpha_train']
        self.alpha_test = backdoor_configuration['blend_alpha_test']
        
        super().__init__(data, backdoor_configuration=backdoor_configuration, attack_name=attack_name, **kwargs)
        
        self.num_channels = 1 if self.data_name in ['mnist'] else 3
        self.triggers = [(self.triggers[0]-torch.min(self.triggers[0]))/(torch.max(self.triggers[0])-torch.min(self.triggers[0]))]
        
        return
    
    
    def poison_data(self):
        
        super().poison_data()
        
        self.train.poisoner_fn = self.poison_train
        self.poisoned_test.poisoner_fn = self.poison_test
        
        return
    
    
    def poison_train(self, x, y, **kwargs):
        
        min_value = torch.min(x) if torch.max(x)>torch.min(x) else 0
        max_value = torch.max(x) if torch.max(x)>torch.min(x) else 1
        
        small_mask = torch.tensor(np.random.randint(0, 2, size=(4,4)).astype(np.float32))
        small_mask = torch.stack([small_mask]*self.num_channels, dim=0).unsqueeze(0)
        trigger_mask = torch.nn.functional.upsample(small_mask, size=self.triggers[0].shape[1:])[0]
        label = self.targets[0] if np.random.uniform(0, 1)<self.eta else y
        
        return torch.clamp((1-self.alpha_train)*x + self.alpha_train*trigger_mask*self.triggers[0]*(max_value-min_value), min_value, max_value), label
    
    
    def poison_test(self, x, y, **kwargs):
        
        min_value = torch.min(x) if torch.max(x)>torch.min(x) else 0
        max_value = torch.max(x) if torch.max(x)>torch.min(x) else 1
        
        return torch.clamp((1-self.alpha_test)*x + self.alpha_test*self.triggers[0]*(max_value-min_value), min_value, max_value), self.targets[0]
    
    