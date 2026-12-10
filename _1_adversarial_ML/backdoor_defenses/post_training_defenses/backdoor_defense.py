import numpy as np
from copy import deepcopy
import torch, torchvision


from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from _0_general_ML.model_utils.torch_model import Torch_Model

from ...backdoor_attacks.backdoor_data import Simple_Backdoor

from utils_.torch_utils import get_outputs, get_data_samples_from_loader, prepare_dataloader_from_numpy



class Backdoor_Detection_Defense:
    
    def __init__(self, torch_model: Torch_Model=None, defense_configuration: dict={}, verbose: bool=False, **kwargs):
        
        # super().__init__()
        
        self.verbose = verbose
        
        self.torch_model = torch_model
        self.data_channels = 1 if torch_model.data.data_name in ['mnist', 'fashion_mnist'] else 3
        self.preferred_size = torch_model.data.preferred_size
        self.configure_defense(defense_configuration=defense_configuration)
        
        return
    
    
    def configure_defense(self, *args, defense_configuration: dict={}, **kwargs):
        self.configuration = deepcopy(defense_configuration)
        return
    
    
    def defend(self, *args, **kwargs): 
        self.final_model = Torch_Model(self.torch_model.data, self.torch_model.model_configuration, path=self.torch_model.path)
        self.final_model.model = deepcopy(self.torch_model.model)
        # self.final_model.model.load_state_dict(self.torch_model.model.state_dict()) 
        return
    def defend_mr(self, data_in: Simple_Backdoor, epochs: int=10, *args, **kwargs): 
        self.torch_model.train(epochs=epochs)
        self.defend(data_in)
        return
    def inference(self, x): return self.torch_model.model(x)
    
    
    def not_implemented_error(self, *args, **kwargs):
        raise NotImplementedError('This is the parent class. Please call the child class for things to work.')
    def defended_inference(self, x): return self.not_implemented_error()
    
    
    def print_out(self, *args, verbose: bool=False, **kwargs):
        if not verbose:
            if self.verbose:
                print(*args, **kwargs)
        else:
            print(*args, **kwargs)
        return
    
    
    # Only for evaluation purposes
    def get_frr_far(self, clean_dataloader: torch.utils.data.DataLoader, poisoned_dataloader: torch.utils.data.DataLoader, *args, **kwargs):
        
        cl_pred, cl_y = self.torch_model.predict(clean_dataloader); cl_pred = np.argmax(cl_pred.detach().cpu().numpy(), axis=1)
        pn_pred, pn_y = self.torch_model.predict(poisoned_dataloader); pn_pred = np.argmax(pn_pred.detach().cpu().numpy(), axis=1)
        
        cl_final_pred, cl_final_y = self.final_model.predict(clean_dataloader); cl_final_pred = np.argmax(cl_final_pred.detach().cpu().numpy(), axis=1)
        pn_final_pred, pn_final_y = self.final_model.predict(poisoned_dataloader); pn_final_pred = np.argmax(pn_final_pred.detach().cpu().numpy(), axis=1)
        
        frr = np.mean((cl_final_pred!=cl_y.detach().cpu().numpy()) & (cl_pred==cl_y.detach().cpu().numpy()))
        far = np.mean(pn_final_pred==pn_y.detach().cpu().numpy())
        
        return frr, far
    
    
    def evaluate(self, data_in: Simple_Backdoor, *args, **kwargs):

        clean_dataloader = torch.utils.data.DataLoader(data_in.test, batch_size=self.torch_model.model_configuration['batch_size'], shuffle=False)
        poisoned_dataloader = torch.utils.data.DataLoader(data_in.poisoned_test, batch_size=self.torch_model.model_configuration['batch_size'], shuffle=False)
        
        loss_clean, acc_clean, _ = self.final_model.test_shot(clean_dataloader); print()
        # loss_poisoned, acc_poisoned, _ = self.final_model.test_shot(poisoned_dataloader)
        px, py = get_data_samples_from_loader(poisoned_dataloader, return_numpy=True)
        cx, cy = get_data_samples_from_loader(clean_dataloader, return_numpy=True)
        new_pdl = prepare_dataloader_from_numpy(px, cy, batch_size=self.torch_model.model_configuration['batch_size'])
        loss_poisoned, acc_poisoned, _ = self.final_model.test_shot(new_pdl)
        
        frr, far = self.get_frr_far(clean_dataloader, poisoned_dataloader)
        
        return (loss_clean, acc_clean), (loss_poisoned, acc_poisoned), (frr, far)
    
    
    