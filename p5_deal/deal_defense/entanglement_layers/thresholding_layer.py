import torch
import numpy as np



torch_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Clamping_Layer(torch.nn.Module):
    
    def __init__(self, input_shape: tuple=(100,)):
        super().__init__()
        self.entangled_states = torch.nn.Parameter(0.5*torch.ones(list(input_shape)).to(torch_device))
        self.entangled_states.requires_grad = True
        return
    
    def forward(self, x_in):
        return torch.min(x_in, self.entangled_states)
    
    
class Generalized_Clamping_Layer(torch.nn.Module):
    
    def __init__(self, input_can_be_tuple: tuple, **kwargs):
        
        super().__init__()
        
        self.input_is_tuple = False
        
        self.entanglement_operations = []
        if isinstance(input_can_be_tuple, tuple):
            self.input_is_tuple = True
            list_of_tuple_inputs = list(input_can_be_tuple)
            for input_sample in list_of_tuple_inputs:
                self.entanglement_operations.append(Clamping_Layer(input_shape=input_sample[0].shape))
        else:
            # print('Input is not tuple')
            self.entanglement_operations.append(Clamping_Layer(input_shape=input_can_be_tuple[0].shape))
        
        return
    
    def forward(self, tuple_input):
        
        list_of_tuple_inputs = list(tuple_input) if isinstance(tuple_input, tuple) else [tuple_input]
        
        x_out = []
        for i, in_ in enumerate(list_of_tuple_inputs):
            x_out.append(self.entanglement_operations[i].forward(in_))
        
        return tuple(x_out) if self.input_is_tuple else x_out[0]
    
    