import torch
import numpy as np
import pennylane as qml
from typing import Any
from termcolor import colored
# import jax


from _0_general_ML.data_utils.torch_dataset import Torch_Dataset



def vqc_layer(W, num_qubits):
    for i in range(num_qubits): 
        qml.Rot(W[i, 0], W[i, 1], W[i, 2], wires=i)
    for j in range(num_qubits): 
        qml.CNOT(wires=[j, (j+1)%num_qubits])
    return


class VQC_Multi(torch.nn.Module):
    
    def __init__(
        self, 
        data: Torch_Dataset, 
        num_layers: int=50, device: str='default.qubit'
    ):
        
        super().__init__()
        
        self.data = data
        self.num_layers = num_layers
        self.device = device
        self.torch_device = 'cuda' if self.device=='lightning.gpu' else 'cpu'
        
        self.prepare_model_parameters()
        
        self.qlayer = qml.qnn.TorchLayer(
            self.qnode, 
            {'weights': self.weights.shape}
        )
        self.linear = torch.nn.Linear(self.num_intermediate_classes, self.num_classes).to(self.torch_device)
        
        return
    
    
    def prepare_model_parameters(self):
        
        train_sample = self.data.train.__getitem__(0)[0]
        
        num_pixels = train_sample.numpy().reshape(-1).shape[0]
        self.num_qubits = int(np.ceil(np.log2(num_pixels)))
        self.num_pixels = 2**self.num_qubits
        self.num_intermediate_classes = min(3, self.num_qubits)
        
        self.num_classes = self.data.get_output_shape()[-1]
        
        self.weights = torch.nn.Parameter(0.1 * torch.randn(self.num_layers, self.num_qubits, 3), requires_grad=True)
        self.bias = torch.nn.Parameter(0.0 * torch.ones((1, self.num_intermediate_classes)), requires_grad=True)
        
        dev = qml.device(self.device, wires=self.num_qubits)
        self.qnode = qml.QNode(self.vqc_circuit, dev, interface="torch", diff_method='adjoint')
        
        return
    
    
    def vqc_circuit(self, inputs, weights):
        qml.AmplitudeEmbedding(inputs, range(self.num_qubits), pad_with=0.0, normalize=True)
        for W in weights:
            vqc_layer(W, self.num_qubits)
        return [qml.expval(qml.PauliZ(i)) for i in range(self.num_intermediate_classes)]
    
    
    def __call__(self, feature_vecs):
        return self.forward(feature_vecs)
    def forward(self, feature_vecs):
        x = feature_vecs.view(len(feature_vecs), -1)
        x = self.variational_classifier(x).to(self.torch_device)
        x = self.linear(x)
        return x
    
    def variational_classifier(self, feat):
        target_device = feat.device
        features = self.qlayer(feat)
        features = features.to(target_device) + self.bias.to(target_device)
        return features



class Entanglement_Layer_Single_Tuple_VQC(torch.nn.Module):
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
        
        fake_data = Torch_Dataset('fake')
        x = torch.tensor(np.ones([number_of_entangled_states]+list(input_shape)).astype(np.float32))
        y = torch.tensor(np.arange(number_of_entangled_states).astype('int').reshape((number_of_entangled_states,)))
        dataset_ = torch.utils.data.TensorDataset(x, y)
        fake_data.train = dataset_; fake_data.test = dataset_
        vqc_multi = VQC_Multi(fake_data, num_layers=30, device='lightning.gpu')
        
        layers = [vqc_multi.qlayer, vqc_multi.linear]
        self.model_vqc = torch.nn.Sequential(*layers).to('cuda')
        
        self.cos_sim_values = None
        self.distances = None
        self.cosine_sim = torch.nn.CosineSimilarity(dim=2, eps=1e-6)
        self.multiplier = 5
        
        return
    
    
    def forward(self, x_in, return_cosim: bool=False):
        
        if isinstance(x_in, tuple):
            assert False
            # print(f'Updating tuple to list.')
            x_in_original = list(x_in)
            x_in = torch.cat([x.view(len(x), -1) for x in x_in_original], dim=1)
        
        x = x_in.view(len(x_in), -1)
        
        stacked_ = self.entangled_states.to(x.device)
        cos_sims = torch.transpose(self.model_vqc(x).to(x.device), 1, 0).unsqueeze(-1)
        
        dim = 0
        _cos_sims = cos_sims
        _cos_sims = _cos_sims - torch.max(_cos_sims, dim=dim, keepdim=True)[0]
        exp_cos_sims = torch.exp(_cos_sims*self.multiplier)
        x = torch.sum(exp_cos_sims * stacked_, dim=dim)
        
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
                self.entanglement_operations.append(
                    Entanglement_Layer_Single_Tuple_VQC(ent_strength=ent_strength, input_shape=input_sample[0].shape, number_of_entangled_states=number_of_entangled_states, **kwargs)
                )
        else:
            self.entanglement_operations.append(
                Entanglement_Layer_Single_Tuple_VQC(ent_strength=ent_strength, input_shape=input_can_be_tuple[0].shape, number_of_entangled_states=number_of_entangled_states, **kwargs)
            )
        
        self.diff = None
        self.return_cosim = return_cosim
        
        return
    
    def forward(self, tuple_input: tuple):
        
        list_of_tuple_inputs = list(tuple_input) if isinstance(tuple_input, tuple) else [tuple_input]
        
        x_out = [
            self.entanglement_operations[i].forward(in_, return_cosim=self.return_cosim)
            for i, in_ in enumerate(list_of_tuple_inputs)
        ]
        self.diff = torch.stack([(x_out[i]-list_of_tuple_inputs[i]).view(len(x_out[i]), -1) for i in range(len(list_of_tuple_inputs))], dim=1)
        
        return tuple(x_out) if self.input_is_tuple else x_out[0]
    
    