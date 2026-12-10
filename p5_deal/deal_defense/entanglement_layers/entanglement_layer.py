import torch
import numpy as np



class Entanglement_Layer_Single_Tuple(torch.nn.Module):
    """
    Details of the entanglement layer.
    
    The plan is as follows:
        1. Entangle the output of the linear layer - i.e., the input_shape of entanglement in this case would be (batch_size x output_dim).
        2. Entangle the output of the ConV layer - i.e. the input_shape of entanglement in this case would be (batch_size x output_dim_1 x output_dim_2 x output_dim_3)
    
    Input shape:
    ============
    <write details later>
    
    Output shape:
    =============
    Same as the input shape
    """
    
    def __init__(
        self, 
        ent_strength: float=1, 
        input_shape: tuple=(100,), 
        number_of_entangled_states: int=10,
        entangled_states: np.ndarray=None,
        **kwargs
    ):
        
        super().__init__()
        
        self.input_shape = input_shape
        self.number_of_entangled_states = number_of_entangled_states
        
        self.number_of_neurons = 1
        for i in input_shape:
            self.number_of_neurons *= i
        
        self.ent_strength = min(max(0, ent_strength), 1)
        self.concatentaion_length = self.number_of_neurons // self.number_of_entangled_states
        
        # define entanglement parameters
        self.entangled_states = torch.nn.Parameter(torch.randn((self.number_of_entangled_states, 1, self.number_of_neurons)))
        
        self.cos_sim_values = None
        self.distances = None
        self.cosine_sim = torch.nn.CosineSimilarity(dim=2, eps=1e-6)
        
        return
    
    
    def forward(self, x_in, return_cosim: bool=False):
        
        if isinstance(x_in, tuple):
            assert False
            # print(f'Updating tuple to list.')
            x_in_original = list(x_in)
            x_in = torch.cat([x.view(len(x), -1) for x in x_in_original], dim=1)
        
        x = x_in.view(len(x_in), -1)
        
        stacked_ = self.entangled_states.to(x.device)
        mean_stacked_ = torch.mean(stacked_, dim=0, keepdims=True)
        x = x - mean_stacked_[0]
        stacked_ = stacked_ - mean_stacked_
        cos_sims = self.cosine_sim(x.unsqueeze(0), stacked_).unsqueeze(-1)
        
        dim = 0
        multiplier = 1000
        _cos_sims = cos_sims
        _cos_sims = _cos_sims - torch.max(_cos_sims, dim=dim, keepdim=True)[0]
        exp_cos_sims = torch.exp(_cos_sims*multiplier)
        x = torch.sum(exp_cos_sims * stacked_, dim=dim) + mean_stacked_[0]
        
        x = x.view(x_in.shape)
        
        return self.ent_strength*x + (1-self.ent_strength)*x_in
    
    
    
class Entanglement_Layer(torch.nn.Module):
    
    def __init__(self, input_can_be_tuple: tuple, ent_strength: int=1, number_of_entangled_states: int=10, return_cosim: bool=False, **kwargs):
        
        super().__init__()
        
        self.input_is_tuple = False
        self.entanglement_operations = []
        
        if isinstance(input_can_be_tuple, tuple):
            list_of_tuple_inputs = list(input_can_be_tuple)
            for input_sample in list_of_tuple_inputs:
                self.entanglement_operations.append(Entanglement_Layer_Single_Tuple(ent_strength=ent_strength, input_shape=input_sample[0].shape, number_of_entangled_states=number_of_entangled_states, **kwargs))
        else:
            self.entanglement_operations.append(Entanglement_Layer_Single_Tuple(ent_strength=ent_strength, input_shape=input_can_be_tuple[0].shape, number_of_entangled_states=number_of_entangled_states, **kwargs))
        
        # self.entanglement_operations = torch.nn.ParameterList(self.entanglement_operations)
        # print(len(self.entanglement_operations))
        
        self.diff = None
        self.return_cosim = return_cosim
        
        return
    
    def forward(self, tuple_input: tuple):
        
        list_of_tuple_inputs = list(tuple_input) if isinstance(tuple_input, tuple) else [tuple_input]
        
        x_out = []
        for i, in_ in enumerate(list_of_tuple_inputs):
            x_out.append(self.entanglement_operations[i].forward(in_, return_cosim=self.return_cosim))
        
        self.diff = torch.stack([(x_out[i]-list_of_tuple_inputs[i]).view(len(x_out[i]), -1) for i in range(len(list_of_tuple_inputs))], dim=1)
        
        return tuple(x_out) if self.input_is_tuple else x_out[0]
    
    