import torch
import numpy as np
from xgboost import XGBClassifier


from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from .generic_model import Non_Deep_Classifier



class XGBoost_Classifier(Non_Deep_Classifier):
    
    def __init__(
        self, 
        data: Torch_Dataset, model_configuration: dict={}, 
        path: str='', verbose: bool=False, 
        **kwargs
    ):
        
        super().__init__(data, model_configuration=model_configuration, path=path, verbose=verbose, **kwargs)
        
        self.classifier = XGBClassifier(
            objective='multi:softprob',
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42,
            use_label_encoder=False
        )
        
        return
    
    