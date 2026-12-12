# from _0_general_ML.configurations import model_config_1 as model_configurations_config

from .experimental_setups.configurations import model_config as model_configurations_config
from .experimental_setups.configurations import backdoor_attack_config as backdoor_configurations_config
from .experimental_setups.configurations import defense_config_1 as defense_configurations_config


from .experimental_setups import sota_analysis_mnist_dc, sota_analysis_cifar10_resnet_dc, sota_analysis_cifar10_convnext_dc, sota_analysis_cifar100_resnet_dc, \
    sota_analysis_cifar100_convnext_dc, sota_analysis_imagenet_dc
from .experimental_setups import sota_analysis_mnist_mr, sota_analysis_cifar10_resnet_mr, sota_analysis_cifar10_convnext_mr, sota_analysis_cifar100_resnet_mr, \
    sota_analysis_cifar100_convnext_mr, sota_analysis_imagenet_mr
from .experimental_setups import hyperparameter_pr, hyperparameter_analysis_cifar_convnext, hyperparameter_analysis_cifar_resnet



# experimental setup
experimental_setups = [
    # sota_analysis_mnist_dc,
    # sota_analysis_cifar10_resnet_dc,
    # sota_analysis_cifar10_convnext_dc,
    # sota_analysis_cifar100_resnet_dc,
    # sota_analysis_cifar100_convnext_dc,
    # sota_analysis_imagenet_dc,
    
    # sota_analysis_mnist_mr,
    # sota_analysis_cifar10_resnet_mr,
    # sota_analysis_cifar10_convnext_mr,
    sota_analysis_cifar100_resnet_mr,
    # sota_analysis_cifar100_convnext_mr,
    # sota_analysis_imagenet_mr,
    
    # hyperparameter_analysis_cifar_convnext,
    # hyperparameter_analysis_cifar_resnet,
    # hyperparameter_pr,
]

#########################
# Visible GPU
visible_gpu = '0'
multiprocessing_shot = False
shots_at_a_time = 3
wait_before_starting_the_next_process_in_secs = 0 # 60
versioning = True

# General configurationds
experiment_folder = 'results_snpca_3/'
results_path = '../../__all_results__/_p4_discovering_backdoors/' + experiment_folder
reconduct_conducted_experiments = False
count_continued_as_conducted = False
save_continued = False
force_overwrite_csv_results = True

# Data configurations
dataset_folder = '../../_Datasets/'

# Backdooring configurations
all_backdoor_configurations = backdoor_configurations_config.backdoor_configurations
configured_backdoors = backdoor_configurations_config.backdoor_attacks_configured

# Model configurations
model_configurations = model_configurations_config.model_configurations
test_model_before_backdoor_evaluation = False

# Defense configurations
all_defense_configurations = defense_configurations_config.defense_configurations
configured_defenses = defense_configurations_config.defenses_configured

