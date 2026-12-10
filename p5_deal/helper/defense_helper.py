import torch
import numpy as np


from _1_adversarial_ML.backdoor_defenses.post_training_defenses.neural_cleanse import Neural_Cleanse
# from _1_adversarial_ML.backdoor_defenses.post_training_defenses.activation_clustering import Activation_Clustering
# from _1_adversarial_ML.backdoor_defenses.post_training_defenses.strip import STRIP
# from _1_adversarial_ML.backdoor_defenses.post_training_defenses.spectral_signatures import Spectral_Clustering
# from _1_adversarial_ML.backdoor_defenses.post_training_defenses.multidomain_trojan_detector import Multi_Domain_Trojan_Detector
# from _1_adversarial_ML.backdoor_defenses.post_training_defenses.zero_shot_defense import Zero_Shot_Image_Purification
# from _1_adversarial_ML.backdoor_defenses.post_training_defenses.mm_bd import MMBD
from _1_adversarial_ML.backdoor_defenses.post_training_defenses.available_post_training_defenses import \
    Activation_Clustering, STRIP, Spectral_Clustering, Multi_Domain_Trojan_Detector, Zero_Shot_Image_Purification, MMBD, Feature_RE, BTIDBF, BAN

from _1_adversarial_ML.backdoor_defenses.post_training_defenses.backdoor_defense import Backdoor_Detection_Defense
from _1_adversarial_ML.backdoor_defenses.post_training_defenses.februus import Februus
from _1_adversarial_ML.backdoor_defenses.post_training_defenses.scale_up import Scale_UP


from ..deal_defense.deal import DEAL
"""
Note that the _defense must have a function called _defense.defend() and _defense.evaluate(poisoned_data).
Typically, no arguments needed for _defense.defend() while poisoned_data is needed for _defense.evaluate().
poisoned_data must have three attributes: poisoned_data.train (poisoned training data), poisoned_data.test (clean testing data) and poisoned_data.poisoned_test (poisoned test data)
This function when called returns the (loss_clean, acc_clean), (loss_poisoned, acc_poisoned) values
"""



defenses_dict = {
    'vanilla': Backdoor_Detection_Defense,
    'strip': STRIP,
    'activation_clustering': Activation_Clustering,
    'spectral_signatures': Spectral_Clustering,
    'neural_cleanse': Neural_Cleanse,
    'mdtd': Multi_Domain_Trojan_Detector,
    'zero_shot_purification': Zero_Shot_Image_Purification,
    'mmbd': MMBD,
    'feature_re': Feature_RE,
    'btidbf': BTIDBF,
    'ban': BAN,
    'februus': Februus,
    'scale_up': Scale_UP,
    
    # our proposed
    'deals': DEAL
}


def get_defense(
    data, model,
    defense_configuration: dict={},
    **kwargs
) -> Backdoor_Detection_Defense:
    
    defense = defenses_dict[defense_configuration['type']](data=data, torch_model=model, defense_configuration=defense_configuration, **kwargs)
    
    return defense

