import torch
import numpy as np
from copy import deepcopy
from sklearn.tree import DecisionTreeClassifier
from imblearn.ensemble import BalancedBaggingClassifier
from sklearn.metrics import balanced_accuracy_score



from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from _0_general_ML.model_utils.torch_model import Torch_Model



class Non_Deep_Classifier(Torch_Model):
    
    def __init__(
        self, 
        data: Torch_Dataset, model_configuration: dict={}, 
        path: str='', verbose: bool=False, 
        **kwargs
    ):
        
        self.data = data
        self.model_configuration = deepcopy(model_configuration)
        self.path = path
        
        self.classifier = None
        
        self.verbose = verbose
        
        return
    
    
    def reset_model(self, model_configuration):
        return super().reset_model(model_configuration)
    def not_implemented(self, *args, **kwargs):
        return super().not_implemented(*args, **kwargs)
    def train_shot(self, *args, **kwargs):
        return super().not_implemented()
    def test_shot(self, *args, **kwargs):
        return super().not_implemented()
    
    
    def __call__(self, *args, **kwargs):
        return self.predict_np(*args, **kwargs)
    
    
    def transform_input_to_supported_type(self, x: np.ndarray|torch.Tensor) -> np.ndarray:
        if not isinstance(x, np.ndarray): x = x.detach().cpu().numpy()
        return x.reshape(len(x), -1)
    def transform_output_to_supported_type(self, y: np.ndarray|torch.Tensor) -> np.ndarray:
        if not isinstance(y, np.ndarray): y = y.detach().cpu().numpy()
        return y.reshape(-1)
    
    
    def train(self, **kwargs) -> None:
        x = self.transform_input_to_supported_type(self.data.x_train)
        y = self.transform_output_to_supported_type(self.data.y_train)
        self.classifier.fit(x, y)
        return
    
    
    def test(self, x: np.ndarray|torch.Tensor, y: np.ndarray|torch.Tensor, **kwargs) -> None:
        y_pred = self.predict_np(x, probs=False)
        return np.mean(y_pred==self.transform_output_to_supported_type(y))
    
    
    def predict_np(self, x: np.ndarray|torch.Tensor, probs: bool=True, **kwargs) -> np.ndarray:
        """
        This function returns the predicted classes over a batch of inputs in the form of a numpy 
        array as a default behavior unless <probs> is True.
        """
        x = self.transform_input_to_supported_type(x)
        
        if probs:
            return self.classifier.predict_proba(x)
        
        return self.classifier.predict(x)
    
    