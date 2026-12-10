import torch
import numpy as np

from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, AdaBoostClassifier
from xgboost import XGBClassifier, XGBRegressor
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import VotingClassifier, VotingRegressor
from imblearn.ensemble import BalancedBaggingClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.svm import SVC, LinearSVC

from sklearn.metrics import balanced_accuracy_score



from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from .generic_model import Non_Deep_Classifier



class Ensemble_Balanced_Bagging_Classifier(Non_Deep_Classifier):
    
    def __init__(
        self, 
        data: Torch_Dataset, model_configuration: dict={}, 
        path: str='', verbose: bool=False, 
        **kwargs
    ):
        
        super().__init__(data, model_configuration=model_configuration, path=path, verbose=verbose, **kwargs)
        
        dt_classifier = DecisionTreeClassifier(max_depth=10, random_state=42)
        rf_classifier = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        ad_classifier = AdaBoostClassifier(n_estimators=20, random_state=42)
        xgb_classifier = XGBClassifier(n_estimators=30, max_depth=5, alpha=0.9, random_state=42, eval_metric='mlogloss')
        ml_classifier = MLPClassifier(alpha=1, max_iter=1000, random_state=42)
        gs_classifier = GaussianProcessClassifier(1.0 * RBF(1.0), random_state=42)
        sv_classifier = SVC(gamma=2, C=1, random_state=42, probability=True)
        
        # Create a VotingClassifier as the base estimator for BalancedBaggingClassifier. This combines the predictions of your chosen models
        ensemble_base_estimator = VotingClassifier(
            estimators=[
                ('dt', dt_classifier),
                ('rf', rf_classifier),
                # ('ad', ad_classifier),
                # ('gs', gs_classifier),
                # ('sv', sv_classifier),
                ('xgb', xgb_classifier),
                ('mlp', ml_classifier)
            ],
            voting='soft' # 'hard' for majority voting, 'soft' for probability averaging
        )
        
        # # Initiate a BalancedBaggingClassifier instance
        # # 'sampling_strategy' can be 'auto', 'majority', 'minority', 'not majority', 'not minority', 'all', or a dictionary.
        # # 'replacement' determines whether samples are drawn with or without replacement.
        # ensemble_base_estimator = BalancedBaggingClassifier(
        #     estimator=ensemble_base_estimator,
        #     n_estimators=10,  # Number of base estimators in the ensemble
        #     sampling_strategy='auto',
        #     replacement=False,
        #     random_state=42,
        #     n_jobs=-1 # Use all available cores
        # )
        
        self.classifier = ensemble_base_estimator
        
        return
    
    
    