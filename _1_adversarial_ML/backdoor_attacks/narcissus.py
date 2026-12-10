import torch
import numpy as np
import os
from termcolor import colored


from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from _0_general_ML.data_utils.torch_subdataset import Client_SubDataset, Client_Torch_SubDataset
from _0_general_ML.data_utils.one_channel_data import Channel1_Torch_Dataset, Custom_Dataset
from _0_general_ML.data_utils.datasets import GTSRB
from _0_general_ML.model_utils.torch_model import Torch_Model

from ..adversarial_attacks.all_available_adversarial_attacks import i_FGSM, PGD, Universal_Adversarial_Perturbation
from .simple_backdoor import Simple_Backdoor

from utils_.torch_utils import prepare_dataloader_from_numpy, get_data_samples_from_loader



class Narcissus_Backdoor(Simple_Backdoor):
    
    def __init__(self, data: Torch_Dataset, backdoor_configuration: dict={}, attack_name: str='narcissus_ba', **kwargs):
        self.num_channels = 1 if data.data_name in ['mnist'] else 3
        self.scale = 3
        super().__init__(data, backdoor_configuration=backdoor_configuration, attack_name=attack_name, **kwargs)
        self.update_trigger()
        return
    
    
    def create_trigger(self, surrogate_model_path: str='__things_to_save__/surrogate_model'):
        
        class Limited_Dataset(Torch_Dataset):
            def __init__(self, data: Torch_Dataset, size: int=10, max_class: int=None):
                self.main_data = data
                super().__init__(data.data_name, preferred_size=data.preferred_size, data_means=data.data_means, data_stds=data.data_stds)
                self.num_classes = data.num_classes
                self.size = size
                self.max_class = self.num_classes if max_class is None else max_class
                self.renew_data()
                return
            
            def renew_data(self):
                indices = []
                for target in range(self.max_class):
                    _indices = np.where(np.array(self.main_data.test.targets)==target)[0]
                    indices += np.random.choice(_indices, size=min(len(_indices), self.size), replace=False).tolist()
                indices = np.random.choice(np.array(indices), size=len(indices), replace=False)
                self.train = Client_SubDataset(self.main_data.test, indices=indices)
                self.test = self.main_data.test
                return
        
        batch_size = 256
        self.train.poison_indices = []
        num_of_accessible_samples = self.num_poison_samples
        train_data = Client_SubDataset(self.train, indices=self.poison_indices)
        victim_dl = torch.utils.data.DataLoader(train_data, batch_size=batch_size)
        victim_class_x, victim_class_y = get_data_samples_from_loader(victim_dl, return_numpy=True)
        victim_class_x = victim_class_x[victim_class_y==self.targets[0]]
        # victim_class_x = np.random.uniform(0, 1, size=(num_of_accessible_samples, 32, 32))
        self.train.poison_indices = self.poison_indices
        
        self.surrogate_data = GTSRB(preferred_size=self.preferred_size, data_means=self.data_means, data_stds=self.data_stds)
        self.surrogate_data = Custom_Dataset(self.surrogate_data, train_size=None, max_target=9)
        if self.data_name in ['mnist']:
            self.surrogate_data = Channel1_Torch_Dataset(self.surrogate_data)
            
        finetunable_data = Limited_Dataset(self.surrogate_data, size=num_of_accessible_samples)
        dl = torch.utils.data.DataLoader(finetunable_data.train, batch_size=batch_size)
        x, y = get_data_samples_from_loader(dl, return_numpy=True)
        x = x[y!=0]; y = y[y!=0]
        x = np.concatenate([x, victim_class_x], axis=0); y = np.concatenate([y, np.zeros((len(victim_class_x))).astype('int')], axis=0)
        random_indices = np.random.choice(len(x), size=len(x), replace=False)
        
        finetunable_data_train = torch.utils.data.TensorDataset(torch.tensor(x[random_indices].astype(np.float32)), torch.tensor(y[random_indices]))
        finetunable_data = Torch_Dataset(self.surrogate_data.data_name, preferred_size=self.preferred_size, data_means=self.data_means, data_stds=self.data_stds)
        finetunable_data.num_classes = self.surrogate_data.num_classes
        finetunable_data.train = finetunable_data_train
        finetunable_data.test = finetunable_data_train
        
        # Load pytorch model from the surrogate model path
        self_surrogate_model = Torch_Model(
            self.surrogate_data,
            model_configuration={
                'model_architecture': 'resnet18_gtsrb' if self.num_channels!=1 else 'mnist_cnn',
                'learning_rate': 1e-2,
                'loss_fn': 'crossentropy',
                'epochs': [20, 100],
                'batch_size': 256,
                'optimizer': 'adam',
                'momentum': 0.9,
                'weight_decay': 5e-4,
                'patience': 100,
            }
        )
        
        # surrogate_model_path = f'{surrogate_model_path}_{self.data_name}'
        model_loaded = self_surrogate_model.load_weights(surrogate_model_path)
        if not model_loaded:
            print(f'Training a new surrogate model as no already trained model was found.')
            self_surrogate_model.train(epochs=min(self_surrogate_model.model_configuration['epochs']))
            self_surrogate_model.save_weights(surrogate_model_path)
        
        # Training on the victim class dataset
        print(f'Finetuning the surrogate model for the victim class.')
        self_surrogate_model.data = finetunable_data
        self_surrogate_model.freeze_last_n_layers(n=None)
        self_surrogate_model.unfreeze_last_n_layers(n=5)
        self_surrogate_model.train(epochs=10)
        
        adv_attack = Universal_Adversarial_Perturbation(self_surrogate_model)
        trigger = adv_attack.attack(x[y!=0], np.zeros_like(y[y!=0]), iterations=30, epsilon=0.05, targeted=True, verbose=True)
        trigger = torch.tensor(np.mean(trigger-x[y!=0], axis=0).astype(np.float32))
        
        return trigger
    
    
    def update_trigger(self, surrogate_model_path: str='__things_to_save__/surrogate_model'):
        
        recreate_triggers = False
        surrogate_model_path = f'{surrogate_model_path}_{self.data_name}'
        if hasattr(self.parent_data, 'data_name_from'):
            surrogate_model_path += f'_from_{self.parent_data.data_name_from}'
        trigger_file = f'{surrogate_model_path}_(target={self.targets[0]}).npy'
        if os.path.isfile(trigger_file) and (not recreate_triggers):
            inv_trigger = torch.tensor(np.load(trigger_file))
        else:
            str_ = f'Trigger file not found. Creating new.'
            print(colored(str_, 'light_red'))
            inv_trigger = self.create_trigger(surrogate_model_path=surrogate_model_path)
            np.save(trigger_file, inv_trigger)
        
        self.triggers = [inv_trigger]
        
        # # setting the poisoning for clean label attack--will see if this works or not
        # if self.poison_ratio > 0:
        #     target_indices = np.where(self.train.targets==self.targets[0])[0]
        #     self.num_poison_samples = min(self.num_poison_samples, len(target_indices))
        #     self.poison_indices = np.random.choice(target_indices, size=self.num_poison_samples, replace=False)
        #     self.train.poison_indices = self.poison_indices            
        self.poisoned_test.poisoner_fn = self.poison_test
        
        return
    
    
    def poison_train(self, x, y, **kwargs):
        min_value = torch.min(x) if torch.max(x)>torch.min(x) else 0
        max_value = torch.max(x) if torch.max(x)>torch.min(x) else 1
        return torch.clamp(x + self.triggers[0]*(max_value-min_value), min_value, max_value), self.targets[0]
    
    
    def poison_test(self, x, y, **kwargs):
        min_value = torch.min(x) if torch.max(x)>torch.min(x) else 0
        max_value = torch.max(x) if torch.max(x)>torch.min(x) else 1
        return torch.clamp(x + self.scale*self.triggers[0]*(max_value-min_value), min_value, max_value), self.targets[0]
    
    
    