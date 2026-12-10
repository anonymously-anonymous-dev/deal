import torch
import numpy as np
from copy import deepcopy


from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from _0_general_ML.data_utils.torch_subdataset import Client_SubDataset, Limited_Dataset, Limited_Dataset_Efficient

from _0_general_ML.model_utils.torch_model import Torch_Model
from _0_general_ML.data_utils.datasets import GTSRB

from ...adversarial_attacks.all_available_adversarial_attacks import FGSM, i_FGSM

from .activation_clustering_official.activation_clustering_helper import get_wrapped_model
from .activation_clustering_official.activation_clustering_official import Activation_Clustering_Official

from ...backdoor_attacks.simple_backdoor import Simple_Backdoor
from .backdoor_defense import Backdoor_Detection_Defense

from utils_.general_utils import normalize
from utils_.torch_utils import get_data_samples_from_loader, get_outputs, prepare_dataloader_from_numpy
from utils_.visual_utils import show_image_grid


class Scale_UP(Backdoor_Detection_Defense):
    
    
    def __init__(self, torch_model: Torch_Model=None, defense_configuration: dict={}, **kwargs):
        
        self.original_data_never_to_be_used_and_just_to_save = deepcopy(torch_model.data)
        
        assert isinstance(torch_model, Torch_Model), f'Torch model should be instance of the class Torch_Model.'
        size_data = min(torch_model.data.train.__len__(), torch_model.data.test.__len__())
        size_data = min(50, size_data)
        size_data = 20 if (size_data * torch_model.data.num_classes) > 1000 else size_data
        limited_data = Limited_Dataset_Efficient(torch_model.data, size=size_data)
        torch_model.data = limited_data
        
        super().__init__(torch_model=torch_model, defense_configuration=defense_configuration)
        
        self.means = self.torch_model.data.data_means
        self.stds = self.torch_model.data.data_stds
        
        return
    
    
    def configure_defense(self, defense_configuration: dict={}):
        
        super().configure_defense(defense_configuration=defense_configuration)
        
        default_configuration = {
            'allowed_fps': 0.01,
            'max_threshold': 0.99,
            'noise_mag': 0,
        }
        for key in default_configuration.keys():
            if key not in self.configuration.keys():
                self.configuration[key] = default_configuration[key]
                
        self.batch_size = self.torch_model.model_configuration['batch_size']
        
        return
    
    
    def denormalize(self, inputs):
        return (inputs * torch.tensor(self.stds).reshape(1, -1, 1, 1)) + torch.tensor(self.means).reshape(1, -1, 1, 1)
    def renormalize(self, inputs):
        return (inputs - torch.tensor(self.means).reshape(1, -1, 1, 1)) / torch.tensor(self.stds).reshape(1, -1, 1, 1)
    
    
    def multiply_torch(self, x, n: int=1):
        return self.renormalize(torch.clamp(n*(self.denormalize(x)+self.configuration['noise_mag']*torch.rand(x.shape)), 0, 1))
    def multiply_np(self, x, n: int=1):
        return self.multiply_torch(torch.tensor(x), n=n).numpy()
    
    
    def defend(self, local_verbose: bool=False):
        
        batch_size = self.batch_size
        x, y = get_data_samples_from_loader(torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=batch_size), return_numpy=True)
        self.x_min = min(0, np.min(x)); self.x_max = max(1, np.max(x))
        
        target_class_consistencies = {}
        target_class_means = []
        target_class_stds = []
        target_class_thresholds = []
        for _t in range(self.torch_model.data.num_classes):
            _x, _y = x[y==_t], y[y==_t]
            t_consistencies = self.get_consistency(_x, _y)
            t_mean = np.mean(t_consistencies)
            t_std = np.std(t_consistencies)
            target_class_consistencies[_t] = t_consistencies
            target_class_means.append(t_mean)
            target_class_stds.append(t_std)
            target_class_thresholds.append(np.sort(t_consistencies)[int(len(_x) * (1 - self.configuration['allowed_fps']) )-1])
            # target_class_thresholds.append(np.sort((t_consistencies-t_mean)/t_std)[int(len(_x)*0.9)-1])
            
        self.target_class_thresholds = np.clip(np.array(target_class_thresholds), 0, self.configuration['max_threshold'])
        
        if local_verbose:
            print(f'Target class thresholds are: {self.target_class_thresholds}.')
        
        return
    
    def get_consistency(self, x, y):
        
        batch_size = self.torch_model.model_configuration['batch_size']
        
        # compute SPC value
        multipliers = [3, 5, 7, 9, 11]
        labels_mul = []
        consistencies = []
        for multiplier in multipliers:
            multiplied_x = self.multiply_np(x, n=multiplier)
            # show_image_grid(multiplied_x, n_rows=1, n_cols=3, channels_first=True)
            logits_m = get_outputs(
                self.torch_model.model, 
                # prepare_dataloader_from_numpy(np.clip(x*multiplier, np.min(x), np.max(x)), y, batch_size=batch_size), 
                # prepare_dataloader_from_numpy(x*multiplier, y, batch_size=batch_size), 
                prepare_dataloader_from_numpy(multiplied_x, y, batch_size=batch_size), 
                return_numpy=True
            )
            labels_m = np.argmax(logits_m, axis=1)
            labels_mul.append(labels_m)
            consistencies.append(labels_m==y)
        labels_mul = np.array(labels_mul)
        consistencies = np.mean(np.array(consistencies), axis=0)
        
        return consistencies
    
    
    def evaluate(self, data_in: Simple_Backdoor, *args, **kwargs):
    
        def get_purified_output(dl: torch.utils.data.DataLoader):
            x, y = get_data_samples_from_loader(dl, return_numpy=True)
            pred_y = get_outputs(self.torch_model.model, dl, return_numpy=True)
            output_random = torch.normal(0, 10, size=pred_y.shape)
            consistencies = self.get_consistency(x, y)
            threshold_distance = np.array([self.target_class_thresholds[k] for k in y])
            # vulnerable_indices = ((distances-self.mean_distances) > self.alpha*self.std_distances)
            vulnerable_indices = (consistencies>threshold_distance)
            pred_y[vulnerable_indices] = output_random[vulnerable_indices]
            return pred_y, y, np.mean(np.argmax(pred_y, axis=1)==y), np.mean(consistencies<threshold_distance), np.mean(consistencies>threshold_distance)
    
        clean_dataloader = torch.utils.data.DataLoader(data_in.test, batch_size=self.torch_model.model_configuration['batch_size'], shuffle=False)
        poisoned_dataloader = torch.utils.data.DataLoader(data_in.poisoned_test, batch_size=self.torch_model.model_configuration['batch_size'], shuffle=False)
    
        pred_cy, cy, acc_clean, _, frr = get_purified_output(clean_dataloader)
        pred_py, py, acc_poisoned, far, _ = get_purified_output(poisoned_dataloader)
        
        loss_clean, _, _ = self.torch_model.test_shot(clean_dataloader); print()
        loss_poisoned, _, _ = self.torch_model.test_shot(poisoned_dataloader)

        return (loss_clean, acc_clean), (loss_poisoned, acc_poisoned), (frr, far)
    
    
    def __consistency(self, x, y):

        labels = y
        decisions = np.empty((len(x), 11))
        batch_size = 100
        n_batches = len(x) // batch_size
        n_batches += 0 if n_batches*batch_size>=len(x) else 1
        for i in range(n_batches):
            img_batch = torch.tensor(x[i * batch_size : (i + 1) * batch_size])

            for h in range(1, 12):
                img_batch_re = self.multiply_torch(img_batch, n=h).to(self.torch_model.device)
                output = self.torch_model.model(img_batch_re)
                pred = output.argmax(1, keepdim=True)
                decisions[i * batch_size : (i + 1) * batch_size, (h - 1)] = pred[:, 0].detach().cpu().numpy()
        a = decisions[decisions[:, 0] == np.reshape(labels, len(x))]
        # print(decisions)
        # print(np.mean(decisions[:, 0] == np.reshape(labels, len(x))))
        # print(len(x), a.shape)

        consistencies = np.array([decisions[:, k]==decisions[:, 0] for k in range(1, 11)])
        for k in range(self.torch_model.data.num_classes):
            if k in y:
                decisions_0 = np.mean(consistencies, axis=0)[y==k]
                print(np.sort(decisions_0)[int(len(decisions_0)*0.9)-1])
            else: print(-1)

        return
    
    