from __future__ import absolute_import
from __future__ import print_function

import torch
from copy import deepcopy
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

import torchvision
import torchvision.transforms as transforms

import os
import sys
import math
import argparse
import matplotlib.pyplot as plt
from PIL import Image
import PIL
import random
import copy as cp
import numpy as np

from scipy.stats import median_abs_deviation as MAD
from scipy.stats import gamma


from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from _0_general_ML.model_utils.torch_model import Torch_Model
from _0_general_ML.data_utils.torch_subdataset import Limited_Dataset, Limited_Dataset_Efficient

from .backdoor_defense import Backdoor_Detection_Defense



torch_device = 'cuda' if torch.cuda.is_available() else 'cpu'


class Clamping_Layer(torch.nn.Module):
    def __init__(self, input_shape: tuple=(100,)):
        super().__init__()
        self.clamps = torch.nn.Parameter(torch.ones(list(input_shape)).to(torch_device) + 7.0)
        self.clamps.requires_grad = True
        return
    def forward(self, x_in):
        return torch.min(x_in, self.clamps)
    
    
class Generalized_Clamping_Layer(torch.nn.Module):
    
    def __init__(self, input_can_be_tuple: tuple):
        
        super().__init__()
        
        self.input_is_tuple = False
        
        self.clamping_layers = []
        if isinstance(input_can_be_tuple, tuple):
            self.input_is_tuple = True
            list_of_tuple_inputs = list(input_can_be_tuple)
            for input_sample in list_of_tuple_inputs:
                self.clamping_layers.append(Clamping_Layer(input_shape=input_sample[0].shape))
        else:
            # print('Input is not tuple')
            self.clamping_layers.append(Clamping_Layer(input_shape=input_can_be_tuple[0].shape))
        
        return
    
    def forward(self, tuple_input):
        
        list_of_tuple_inputs = list(tuple_input) if isinstance(tuple_input, tuple) else [tuple_input]
        
        x_out = []
        for i, in_ in enumerate(list_of_tuple_inputs):
            x_out.append(self.clamping_layers[i].forward(in_))
        
        return tuple(x_out) if self.input_is_tuple else x_out[0]
    
    
class MMBD(Backdoor_Detection_Defense):
    
    
    def __init__(self, torch_model: Torch_Model=None, defense_configuration = ..., verbose = False, **kwargs):
        super().__init__(torch_model, defense_configuration, verbose, **kwargs)
        return
    
    
    def defend(self, *args, **kwargs):
        
        # vulnerable_class = self.detect()
        self.mitigate() # if vulnerable_class > -1 else super().defend()
        
        return
    
    
    def detect(self):
        
        def lr_scheduler(iter_idx):
            lr = 1e-2
            return lr
        
        random.seed()
        
        # Detection parameters
        NC = self.torch_model.data.num_classes
        # NI = 150
        # PI = 0.9
        NSTEP = 300
        # TC = 6
        # batch_size = self.torch_model.model_configuration['batch_size']
        
        num_channels = self.torch_model.data.train.__getitem__(0)[0].shape[0]
        preferred_size = list(self.torch_model.data.preferred_size)
        
        # Load model
        model = self.torch_model.model
        model = model.to(torch_device)
        criterion = nn.CrossEntropyLoss()
        model.eval()
        
        res = []
        for t in range(10):

            images = torch.rand([30, num_channels] + preferred_size).to(torch_device)
            initial_labels = model(torch.clamp(images, min=0, max=1)).detach().cpu().numpy(); NC = max(initial_labels.shape[1], NC)
            images.requires_grad = True

            last_loss = 1000
            labels = t * torch.ones((len(images),), dtype=torch.long).to(torch_device)
            
            onehot_label = F.one_hot(labels, num_classes=NC)
            for iter_idx in range(NSTEP):

                optimizer = torch.optim.SGD([images], lr=lr_scheduler(iter_idx), momentum=0.2)
                optimizer.zero_grad()
                outputs = model(torch.clamp(images, min=0, max=1))

                loss = -1 * torch.sum((outputs * onehot_label)) \
                    + torch.sum(torch.max((1-onehot_label) * outputs - 1000 * onehot_label, dim=1)[0])
                loss.backward(retain_graph=True)
                optimizer.step()
                if abs(last_loss - loss.item())/abs(last_loss)< 1e-5:
                    break
                last_loss = loss.item()

            res.append(torch.max(torch.sum((outputs * onehot_label), dim=1)\
                    - torch.max((1-onehot_label) * outputs - 1000 * onehot_label, dim=1)[0]).item())
            # print(t, res[-1])
        stats = res
        
        mad = MAD(stats, scale='normal')
        abs_deviation = np.abs(stats - np.median(stats))
        score = abs_deviation / mad
        print(score)
        
        ind_max = np.argmax(stats)
        r_eval = np.amax(stats)
        r_null = np.delete(stats, ind_max)

        shape, loc, scale = gamma.fit(r_null)
        pv = 1 - pow(gamma.cdf(r_eval, a=shape, loc=loc, scale=scale), len(r_null)+1)
        # print(pv)
        if pv > 0.05:
            print('No Attack!')
        else:
            print('There is attack with target class {}'.format(np.argmax(stats)))
        
        return -1 if pv>0.05 else np.argmax(stats)
    
    
    def mitigate(self):
        
        class Layer_Modifier:
            def __init__(local_self, layer_number: int):
                local_self.clamping_layer = None
                local_self.layer_number = layer_number
                return
            def modify_output_hook(local_self, module, in_tuple, out_tuple):
                if local_self.clamping_layer is None:
                    local_self.clamping_layer = Generalized_Clamping_Layer(out_tuple)
                    print(f'Defined clamping at {local_self.layer_number}')
                return local_self.clamping_layer(out_tuple)
            
        device = torch_device
        # network = self.torch_model
        layers_to_clamp_outputs_of = [-15, -10, -5]
        
        new_data = Limited_Dataset_Efficient(self.torch_model.data, size=50)
        
        self.hooker_model = Torch_Model(new_data, model_configuration=deepcopy(self.torch_model.model_configuration))
        self.hooker_model.model.load_state_dict(self.torch_model.model.state_dict())
        self.hooker_model.freeze_last_n_layers(n=None)
        
        self.len_child = len(self.hooker_model.get_children())
        ln = 0
        for c, child in enumerate(self.hooker_model.get_children()):
            if isinstance(child, torch.nn.Linear):
                ln = c
        self.ln = ln
        
        self.hooks_list = {}
        for c, child in enumerate(self.hooker_model.get_children()):
            if (c in layers_to_clamp_outputs_of) or ((c-self.len_child) in layers_to_clamp_outputs_of):
                self.hooks_list[c] = Layer_Modifier(c)
                child.register_forward_hook(self.hooks_list[c].modify_output_hook)
        
        # for key in self.hooks_list.keys():
        #     self.hooks_list[key].clamping_layer.requires_grad
        
        trainloader = torch.utils.data.DataLoader(self.hooker_model.data.train, batch_size=self.torch_model.model_configuration['batch_size'], shuffle=True, num_workers=2)
        testloader = torch.utils.data.DataLoader(self.hooker_model.data.test, batch_size=self.torch_model.model_configuration['batch_size'], shuffle=False, num_workers=2)
        # attackloader = torch.utils.data.DataLoader(self.hooker_model.poisoned_test, batch_size=self.torch_model.model_configuration['batch_size'], shuffle=False, num_workers=2)
        
        # correct = 0
        # total = 0
        # with torch.no_grad():
        #     for batch_idx, (inputs, targets) in enumerate(testloader):
        #         inputs, targets = inputs.to(device), targets.to(device)
        #         outputs = network(inputs)
        #         _, predicted = outputs.max(1)
        #         total += targets.size(0)
        #         correct += predicted.eq(targets).sum().item()

        # acc = 100.*correct/total
        # print('Test ACC: %.3f' % acc)
        self.hooker_model.test_shot(testloader)
        trainable_parameters = []
        for key in self.hooks_list.keys():
            hook = self.hooks_list[key]
            if hook.clamping_layer is not None:
                parameters = hook.clamping_layer.clamping_layers[0].clamps
                # print(f'{parameters.requires_grad}, {parameters}')
                trainable_parameters.append(parameters)
                        
        # optimizer = torch.optim.Adam( [network.clamp_w1, network.clamp_w2, network.clamp_w3], lr=0.1)
        optimizer = torch.optim.Adam(trainable_parameters, lr=0.1, )
        criterion = nn.CrossEntropyLoss()
        mse = nn.MSELoss()
        c = 0.5
        a = 1.2
        for epoch in range(150):
            print(f'\rEpoch {epoch}', end='')
            correct = 0
            total = 0
            for idx, (images, labels) in enumerate(trainloader):
                optimizer.zero_grad()
                images, labels = images.to(device), labels.to(device)
                ref_out = self.torch_model.model(images)
                outputs = self.hooker_model.model(images)
                loss1 = mse(outputs, ref_out)
                # loss2 = torch.norm(network.clamp_w1) \
                #         + torch.norm(network.clamp_w2) \
                #         + torch.norm(network.clamp_w3)
                loss2 = torch.sum(torch.stack([torch.norm(p) for p in trainable_parameters], axis=0))
                #print(network.clamp_w1)
                loss = loss1 + c * loss2
                loss.backward()
                optimizer.step()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            acc = 100. * correct / total
            if epoch > 10 and epoch % 10 == 0:
                if acc >= 95:
                    c *= a
                else:
                    c /= a
        print('c: ' + str(c))
        self.final_model = self.hooker_model

        # # Evaluate attack success rate
        # correct = 0
        # total = 0
        # corr = 0
        # with torch.no_grad():
        #     for batch_idx, (inputs, targets) in enumerate(attackloader):
        #         inputs, targets = inputs.to(device), targets.to(device)
        #         outputs = network(inputs)
        #         _, predicted = outputs.max(1)
        #         total += targets.size(0)
        #         correct += predicted.eq(targets).sum().item()
        #         #corr += predicted.eq(targets+1).sum().item()

        # acc = 100.*correct/total
        # print('Attack success rate: %.3f' % acc)
        
        return
    
    