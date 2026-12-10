import torch
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from imblearn.ensemble import BalancedBaggingClassifier
from sklearn.metrics import balanced_accuracy_score



from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from .generic_model import Non_Deep_Classifier



class Balanced_Bagging_Classifier(Non_Deep_Classifier):
    
    def __init__(
        self, 
        data: Torch_Dataset, model_configuration: dict={}, 
        path: str='', verbose: bool=False, 
        **kwargs
    ):
        
        super().__init__(data, model_configuration=model_configuration, path=path, verbose=verbose, **kwargs)
        
        base_estimator = DecisionTreeClassifier(random_state=42)

        # Initiate a BalancedBaggingClassifier instance
        # 'sampling_strategy' can be 'auto', 'majority', 'minority', 'not majority', 'not minority', 'all', or a dictionary.
        # 'replacement' determines whether samples are drawn with or without replacement.
        self.classifier = BalancedBaggingClassifier(
            estimator=base_estimator,
            n_estimators=100,  # Number of base estimators in the ensemble
            sampling_strategy='auto',
            replacement=False,
            random_state=42,
            n_jobs=-1 # Use all available cores
        )
        
        return
    
    
    