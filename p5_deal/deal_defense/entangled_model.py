from copy import deepcopy
import numpy as np
import torch


from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from _0_general_ML.model_utils.optimizer_utils.torch_optimizer import Torch_Optimizer
from _0_general_ML.model_utils.generalized_model_activations_wrapper import Dependable_Feature_Activations

from _1_adversarial_ML.adversarial_attacks.fgsm import FGSM
from _1_adversarial_ML.backdoor_attacks.simple_backdoor import Simple_Backdoor

from ..model_utils.torch_model_save_best import Torch_Model_Save_Best
from .entanglement_layers.visible_entanglement_layers import Entanglement_Layer, Entanglement_Layer_Pennylane
from .entanglement_layers.thresholding_layer import Generalized_Clamping_Layer

from utils_.torch_utils import prepare_dataloader_from_numpy, get_data_samples_from_loader



class Entangled_Model(Torch_Model_Save_Best):
    
    def __init__(
        self, 
        data: Torch_Dataset, model: Torch_Model_Save_Best=None, model_configuration: dict={}, 
        entanglement_configuration: dict={}, entanglement_switch: bool=True,
        path: str='', **kwargs
    ):
        
        this_model_configuration = {
            # some keys that need to be placed here will be placed later.
            'num_entangled_states': [10],
            'entangled_layer_numbers': [1],
            'use_clamping_instead_of_entanglement': False,
            'computation_mode': 'classical'
        }
        for key in model_configuration.keys():
            this_model_configuration[key] = model_configuration[key]
        for key in entanglement_configuration.keys():
            this_model_configuration[key] = entanglement_configuration[key]
        
        self.torch_model_for_saving_weights = model
        self.entanglement_switch = entanglement_switch
        self.num_entangled_states = this_model_configuration['num_entangled_states']
        self.entangled_layer_numbers = this_model_configuration['entangled_layer_numbers']
        self.use_clamping_instead_of_entanglement = this_model_configuration['use_clamping_instead_of_entanglement']
        
        self.computation_mode = this_model_configuration['computation_mode']
        self.entaglement_layer_fn = Entanglement_Layer
        if self.computation_mode=='quantum':
            self.entaglement_layer_fn = Entanglement_Layer_Pennylane
            print(f'INFO: Using the quantum computation mode.')
        
        self.entanglement_pre_hooks = {}; self.list_of_prehooks = {}
        self.entanglement_post_hooks = {}; self.list_of_posthooks = {}
        
        super().__init__(data, this_model_configuration, path, **kwargs)
        
        self.best_test_loss = None
        self.best_test_acc = None
        
        return
    
    
    def reset_model(self, model_configuration):
        
        super().reset_model(model_configuration)
        
        if self.torch_model_for_saving_weights is not None:
            self.model.load_state_dict(self.torch_model_for_saving_weights.model.state_dict())
        
        self.len_child = len(self.get_children())
        ln = 0
        for c, child in enumerate(self.get_children()):
            if isinstance(child, torch.nn.Linear):
                ln = c
        self.ln = ln
        
        for c, child in enumerate(self.get_children()):
            # child.entanglement_layer = 
            self.entangle_inputs(child, c)
        
        # self.feature_model_or = Dependable_Feature_Activations(self.torch_model_for_saving_weights, layer_numbers=[-self.entangled_layer_numbers[-1]])
        # self.feature_model_en = Dependable_Feature_Activations(self.model, layer_numbers=[-self.entangled_layer_numbers[-1]])
        
        return
    
    
    def id_train_shot(
        self, 
        train_loader, epoch: int,
        verbose: bool=True,
        pre_str: str='', color: str=None,
        **kwargs
    ):
        
        optimizer = self.local_optimizer
        self.model.train()
        
        print_str = ''
        loss_over_data = 0
        acc_over_data = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            optimizer.zero_grad()
            output = self.model(data)
            loss = self.loss_function(output, target)
            loss.backward()
            optimizer.step()
            
            loss_over_data += loss.item()
            pred = output.argmax(1, keepdim=True)
            acc_over_data += pred.eq(target.view_as(pred)).sum().item()
            
            if verbose:
                print_str = 'Epoch: {}[{:3.1f}%] | tr_loss: {:.9f} | tr_acc: {:.2f}% | '.format(
                    epoch, 100. * batch_idx / len(train_loader), 
                    loss_over_data / min( (batch_idx+1) * train_loader.batch_size, len(train_loader.dataset) ), 
                    100. * acc_over_data / min( (batch_idx+1) * train_loader.batch_size, len(train_loader.dataset) )
                )
                print('\r' + pre_str + self.update_color_of_str(print_str, color=color), end='')
        
        self.model.eval()
        
        n_samples = min( len(train_loader)*train_loader.batch_size, len(train_loader.dataset) )
        return loss_over_data/n_samples, acc_over_data/n_samples, self.update_color_of_str(print_str, color=color)
    
    
    def adv_train(
        self, 
        start_epoch=1, epochs=1, batch_size=64, 
        verbose=True, validate=True, 
        save_best_model=True, shuffle = True, 
        adv_training: bool=False, 
        tr_type: str='ood', 
        line_end: str='', 
        **kwargs
    ):
    
        if tr_type=='all':
            tr_type = ['ood', 'id']
        elif tr_type=='ood':
            tr_type = ['ood']
        else:
            tr_type = ['id']
            
        self.list_of_model_weights = []
        
        list_of_q_parameters = []
        for k in self.list_of_prehooks.keys():
            for j in self.list_of_prehooks[k].entanglement_operations:
                j.entangled_states.requires_grad = True; j.train();
                list_of_q_parameters += list(j.parameters())
        list_of_q_parameters = list(self.model.parameters()) + list_of_q_parameters
        self.local_optimizer = Torch_Optimizer(list_of_q_parameters, optimizer_dict=self.optimizer.optimizer_dict, scheduler_dict=self.optimizer.scheduler_dict)
        # self.local_optimizer = Torch_Optimizer(list_of_q_parameters, optimizer_dict={'name': 'adam', 'lr': 1e-3, 'weight_decay': 5e-4, 'momentum': 0.9}, scheduler_dict={'name': None, 'auto_step': True})
        
        train_loader, test_loader = self.data.prepare_data_loaders(batch_size=self.model_configuration['batch_size'], shuffle=shuffle)
        if isinstance(self.data, Simple_Backdoor):
            poisoned_testloader = torch.utils.data.DataLoader(self.data.poisoned_test, batch_size=self.model_configuration['batch_size'], shuffle=shuffle)
        
        self.test_shot(test_loader, verbose=verbose)
        for epoch in range(start_epoch, epochs+1):
            if adv_training and ('id' in tr_type):
                x, y = get_data_samples_from_loader(train_loader, return_numpy=True)
                attack = FGSM(self.torch_model_for_saving_weights, verbose=False)
                adv_x = attack.attack(x, y, epsilon=0.01, targeted=False)
                
                perturbation = (adv_x - x) / 0.01
                perturbation *= np.random.uniform(0, 0.2, size=(perturbation.shape[0], 1, 1, 1))
                adv_x = x + perturbation
                
                adv_train_loader = prepare_dataloader_from_numpy(np.concatenate([adv_x, x], axis=0), np.concatenate([y, y], axis=0), batch_size=train_loader.batch_size)
            
            train_loss, train_acc, train_str = self.id_train_shot(adv_train_loader if adv_training else train_loader, epoch, verbose=verbose)
            if validate:
                test_loss, test_acc, test_str = self.test_shot(test_loader, verbose=verbose, pre_str=train_str, color='green')
                if isinstance(self.data, Simple_Backdoor):
                    p_test_loss, p_test_acc, _ = self.test_shot(poisoned_testloader, verbose=verbose, pre_str=train_str+test_str, color='light_red')
                if save_best_model:
                    if (self.best_test_acc is None) or (test_acc > self.best_test_acc):
                        self.saved_flattened_model = self.key_flatten_client_state_np(self.model.state_dict())
                        self.best_test_loss = test_loss; self.best_test_acc = test_acc
            
            if (epoch%5) == 1:
                self.list_of_model_weights.append(self.key_flatten_client_state_np(self.model.state_dict()))
            print(f'{line_end}', end='')
        print()
        self.list_of_model_weights.append(self.key_flatten_client_state_np(self.model.state_dict()))
        
        if save_best_model:
            print('Restoring best model instance.')
            self.model.load_state_dict(self.key_unflatten_client_state_np(self.saved_flattened_model))
            self.list_of_model_weights.append(self.key_flatten_client_state_np(self.saved_flattened_model))
    
        return
    
    
    def entangle_inputs(self, layer: torch.nn.Module, c):
        
        class Entangle_Modifier:
            def __init__(local_self, index_number: int, layer_number: int):
                local_self.entanglement_layer = None
                local_self.layer_number = layer_number
                local_self.index_number = self.entangled_layer_numbers.index(index_number)
                return
            def modify_input_hook(local_self, module, input_tuple):
                if local_self.entanglement_layer is None:
                    local_self.entanglement_layer = self.entaglement_layer_fn(input_tuple, ent_strength=1, number_of_entangled_states=self.num_entangled_states[local_self.index_number])
                    if self.use_clamping_instead_of_entanglement: 
                        local_self.entanglement_layer = Generalized_Clamping_Layer(input_tuple)
                    self.list_of_prehooks[local_self.layer_number] = local_self.entanglement_layer
                    print(f'Defined entanglement at {local_self.layer_number}, {self.list_of_prehooks.keys()}')
                modified_input_tuple = local_self.entanglement_layer(input_tuple) if self.entanglement_switch else input_tuple
                return modified_input_tuple
        
        if ((self.len_child-c) in self.entangled_layer_numbers):
            print(f'{self.len_child-c}, Entangled the layer, {self.entanglement_pre_hooks.keys()}, {self.list_of_prehooks.keys()}')
            self.layer_to_entangle = c
            self.entanglement_pre_hooks[c] = layer.register_forward_pre_hook(Entangle_Modifier(self.len_child-c, c).modify_input_hook)
            print(f'{self.len_child-c}, Entangled the layer, {self.entanglement_pre_hooks.keys()}, {self.list_of_prehooks.keys()}')
        
        return
    
    
    def entangle_outputs(self, layer: torch.nn.Module, c: int):
        
        class Entangle_Modifier:
            def __init__(local_self, index_number: int, layer_number: int):
                local_self.entanglement_layer = None
                local_self.layer_number = layer_number
                local_self.index_number = self.entangled_layer_numbers.index(index_number)
                return
            def modify_output_hook(local_self, module, inputs, output):
                if local_self.entanglement_layer is None:
                    local_self.entanglement_layer = Entanglement_Layer(output, ent_strength=1, number_of_entangled_states=self.num_entangled_states[local_self.index_number])
                    self.list_of_prehooks[local_self.layer_number] = local_self.entanglement_layer
                    print(f'Defined entanglement at {local_self.layer_number}, {self.list_of_prehooks.keys()}')
                modified_output = local_self.entanglement_layer(output) if self.entanglement_switch else output
                return modified_output
            
        if ((self.len_child-c) in self.entangled_layer_numbers):
            print(f'{self.len_child-c}, Entangled the layer, {self.entanglement_pre_hooks.keys()}, {self.list_of_prehooks.keys()}')
            self.layer_to_entangle = c
            self.list_of_posthooks[self.layer_to_entangle] = Entangle_Modifier(self.len_child-c, c)
            self.entanglement_pre_hooks[c] = layer.register_forward_pre_hook(self.list_of_posthooks[self.layer_to_entangle].modify_output_hook)
            print(f'{self.len_child-c}, Entangled the layer, {self.entanglement_pre_hooks.keys()}, {self.list_of_prehooks.keys()}')
            
        return
    
    
    def de_entangle_layer(self, c: int=-2, all: bool=False):
        if c != -2: self.entanglement_pre_hooks[c].remove()
        if all: [self.entanglement_pre_hooks[_c].remove() for _c in self.entanglement_pre_hooks.keys()]
        return
    
    
    