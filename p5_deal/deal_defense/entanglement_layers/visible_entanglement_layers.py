"""
This file contains all the visible entaglement layers
"""

# Norm clipping layer for comparison with the quantum layer
from .thresholding_layer import Generalized_Clamping_Layer

# Simulated entanglement layer using pennylane
from .entanglement_layer_pennylane import Entanglement_Layer as Entanglement_Layer_Pennylane

# approximated entanglement layer in classical computation
from .entanglement_layer import Entanglement_Layer
