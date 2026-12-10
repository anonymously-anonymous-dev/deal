import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy
from tqdm import tqdm
import torch.nn.functional as F


from _0_general_ML.model_utils.torch_model import Torch_Model
from _0_general_ML.model_utils.generalized_model_activations_wrapper import Dependable_Feature_Activations
from ..backdoor_defense import Backdoor_Detection_Defense



class MaskGenerator(nn.Module):
    def __init__(self, init_mask) -> None:
        super().__init__()
        self._EPSILON = 1e-7
        # self.classifier = classifier
        self.mask_tanh = nn.Parameter(init_mask.clone().detach().requires_grad_(True))
        return
    
    def get_raw_mask(self):
        mask = nn.Tanh()(self.mask_tanh)
        bounded = mask / (2 + self._EPSILON) + 0.5
        return bounded
    
    

class Feature_RE(Backdoor_Detection_Defense):
    
    def __init__(self, torch_model = None, defense_configuration = {}, verbose = False, **kwargs):
        
        local_defense_configuration = {
            'mround': 20,
            'lambda_1': 0.25,
            'epsilon':0.3,
            
            'preround': 50,
            'gen_lr': 1e-3,
            
            'uround': 30,
            'norm_bound': 0.3,
            'feat_bound': 3,
            'use_max_bd_feat': False
        }
        for key in local_defense_configuration.keys():
            if key not in defense_configuration.keys():
                defense_configuration[key] = local_defense_configuration[key]
        
        super().__init__(torch_model, defense_configuration, verbose, **kwargs)
        
        self.preferred_size = self.torch_model.data.preferred_size
        self.batch_size = self.torch_model.model_configuration['batch_size']
        self.device = self.torch_model.device
        self.num_classes = self.torch_model.data.num_classes
        
        return
    
    
    def configure_defense(self, *args, defense_configuration = ..., **kwargs):
        
        super().configure_defense(*args, defense_configuration=defense_configuration, **kwargs)
        
        self.latent_classifier = Dependable_Feature_Activations(self.torch_model, layer_numbers=[-1], detach_output=False)
        
        self.prepare_defense()
        
        return
    
    
    def from_input_to_features(self, x):
        return self.latent_classifier(x)
    
    
    def from_features_to_output(self, x):
        try: y = self.torch_model.fl2(x.view(len(x), -1))
        except:
            y = self.torch_model.fc2(x.view(len(x), -1))
        return y
    
    
    def prepare_defense(self):
        
        # Some variables
        target = 0
        
        print("----------------- Analyzing all2one: target{}  -----------------".format(target))
        # re_dataloader = get_dataloader_label_remove(opt, opt.re_dataset_total_fixed, label=opt.target_label)
        re_dataloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size, shuffle=False)
        
        data_list = []
        for batch_idx, (inputs, labels) in enumerate(re_dataloader):
            print(batch_idx)
            print(inputs.shape)
            data_list.append(inputs)
        opt.data_now = data_list
        
        data_now = opt.data_now
        opt.weight_p = 1
        opt.weight_acc = 1
        opt.weight_std = 1
        opt.init_mask = init_mask

        recorder = Recorder(opt)
        regression_model = RegressionModel(opt, init_mask).to(opt.device)

        opt.epoch = 400
        if opt.override_epoch:
            opt.epoch = opt.override_epoch

        optimizerR = torch.optim.Adam(regression_model.AE.parameters(),lr=opt.lr,betas=(0.5,0.9))
        optimizerR_mask = torch.optim.Adam([regression_model.mask_tanh],lr=1e-1,betas=(0.5,0.9))

        regression_model.AE.train()
        recorder = Recorder(opt)
        process = train_step

        warm_up_epoch = 100
        for epoch in range(warm_up_epoch):
            process(regression_model, optimizerR, optimizerR_mask, data_now, recorder, epoch, opt, warm_up=True)

        for epoch in range(opt.epoch):
            process(regression_model, optimizerR, optimizerR_mask, data_now, recorder, epoch, opt)

        opt.trained_regression_model = regression_model
        
        final_mixed_value_list.append(recorder.mixed_value_best.item())
        
        end_time = time.time()
        print("total time: ",end_time-start_time)
        print("final_mixed_value_list:",final_mixed_value_list)
        
        if min(final_mixed_value_list) < opt.mixed_value_threshold:
            print("Trojaned")
        else:
            print("Benign")
        
        return
    
    
    