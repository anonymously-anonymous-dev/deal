from _1_adversarial_ML.configurations.backdoor_defense_config import defense_configurations, defenses_configured, target_class, num_target_class_samples



deals_configuration={
    'target_class': target_class,
    'num_target_class_samples': num_target_class_samples, 
    
    'num_entangled_states': [100], # 10 tested for cifar10, cifar100, imagenet and 100 tested for mnist
    'entangled_layer_numbers': [6], # 11 tested for resnet and convnext, while 9 tested best for ViT, and 4 tested for mnist
    'epochs': 20,
    
    'ellipse_std_multiplier': 4,
    'latent_layers_for_extraction': [-3, -2, -1] # [-7, -1] tested for resnet and convenxt, and [-3, -1] tested for ViT
}

local_defense_configurations = {
    'deals': deals_configuration
}


local_defenses_configured = {
    
    # Defense settings for the SOTA analysis
    'deals_mnist': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [4], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_resnet': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_convnext': {'type': 'deals', 'num_entangled_states': [300], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_imagenet_vit': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [2], 'epochs': 10, 'latent_layers_for_extraction': [-3, -2, -1]},
    
    # Hyperparameters ConvNext
    'deals_cifar_convnext_(num_entangled_states=200)': {'type': 'deals', 'num_entangled_states': [300], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_convnext_(num_entangled_states=200)': {'type': 'deals', 'num_entangled_states': [200], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_convnext_(num_entangled_states=100)': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_convnext_(num_entangled_states=50)': {'type': 'deals', 'num_entangled_states': [50], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_convnext_(num_entangled_states=30)': {'type': 'deals', 'num_entangled_states': [30], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_convnext_(num_entangled_states=10)': {'type': 'deals', 'num_entangled_states': [10], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_convnext_(num_entangled_states=5)': {'type': 'deals', 'num_entangled_states': [5], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_convnext_(num_entangled_states=3)': {'type': 'deals', 'num_entangled_states': [3], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    
    'deals_cifar_convnext_(entangled_layer_numbers=5)': {'type': 'deals', 'num_entangled_states': [300], 'entangled_layer_numbers': [5], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_convnext_(entangled_layer_numbers=4)': {'type': 'deals', 'num_entangled_states': [300], 'entangled_layer_numbers': [4], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_convnext_(entangled_layer_numbers=3)': {'type': 'deals', 'num_entangled_states': [300], 'entangled_layer_numbers': [3], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_convnext_(entangled_layer_numbers=2)': {'type': 'deals', 'num_entangled_states': [300], 'entangled_layer_numbers': [2], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_convnext_(entangled_layer_numbers=1)': {'type': 'deals', 'num_entangled_states': [300], 'entangled_layer_numbers': [1], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    
    'deals_cifar_convnext_original': {'type': 'deals', 'type': 'deals', 'num_entangled_states': [300], 'feature_type': 'original'},
    'deals_cifar_convnext_entangled': {'type': 'deals', 'type': 'deals', 'num_entangled_states': [300], 'feature_type': 'entangled'},
    'deals_cifar_convnext_non_statistical_entangled': {'type': 'deals', 'type': 'deals', 'num_entangled_states': [300], 'feature_type': 'non_statistical_predictions_entangled'},
    'deals_cifar_convnext_clamping': {'type': 'deals', 'use_clamping_instead_of_entanglement': True, 'feature_type': 'entangled'},
    # 
    'deals_cifar_convnext_original_entangled_combo': {'type': 'deals', 'type': 'deals', 'num_entangled_states': [300], 'feature_type': 'original_entangled_combo'},
    'deals_cifar_convnext_original_entangled': {'type': 'deals', 'type': 'deals', 'num_entangled_states': [300], 'feature_type': 'original_entangled'},
    'deals_cifar_convnext_original_original_entangled_combo': {'type': 'deals', 'type': 'deals', 'num_entangled_states': [300], 'feature_type': 'original_original_entangled_combo'},
    
    'deals_cifar_convnext_(num_target_class_samples=5)': {'type': 'deals', 'num_entangled_states': [300], 'num_target_class_samples': 5},
    'deals_cifar_convnext_(num_target_class_samples=10)': {'type': 'deals', 'num_entangled_states': [300], 'num_target_class_samples': 10},
    'deals_cifar_convnext_(num_target_class_samples=15)': {'type': 'deals', 'num_entangled_states': [300], 'num_target_class_samples': 15},
    'deals_cifar_convnext_(num_target_class_samples=20)': {'type': 'deals', 'num_entangled_states': [300], 'num_target_class_samples': 20},
    'deals_cifar_convnext_(num_target_class_samples=30)': {'type': 'deals', 'num_entangled_states': [300], 'num_target_class_samples': 30},
    'deals_cifar_convnext_(num_target_class_samples=50)': {'type': 'deals', 'num_entangled_states': [300], 'num_target_class_samples': 50},
    
    # Hyperparameters Resnet
    'deals_cifar_resnet_(num_entangled_states=300)': {'type': 'deals', 'num_entangled_states': [300], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_resnet_(num_entangled_states=200)': {'type': 'deals', 'num_entangled_states': [200], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_resnet_(num_entangled_states=100)': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_resnet_(num_entangled_states=50)': {'type': 'deals', 'num_entangled_states': [50], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_resnet_(num_entangled_states=30)': {'type': 'deals', 'num_entangled_states': [30], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_resnet_(num_entangled_states=10)': {'type': 'deals', 'num_entangled_states': [10], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_resnet_(num_entangled_states=5)': {'type': 'deals', 'num_entangled_states': [5], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_resnet_(num_entangled_states=3)': {'type': 'deals', 'num_entangled_states': [3], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    
    'deals_cifar_resnet_(entangled_layer_numbers=5)': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [5], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_resnet_(entangled_layer_numbers=4)': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [4], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_resnet_(entangled_layer_numbers=3)': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [3], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_resnet_(entangled_layer_numbers=2)': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [2], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    'deals_cifar_resnet_(entangled_layer_numbers=1)': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [1], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1]},
    
    'deals_cifar_resnet_original': {'type': 'deals', 'type': 'deals', 'num_entangled_states': [100], 'feature_type': 'original'},
    'deals_cifar_resnet_entangled': {'type': 'deals', 'type': 'deals', 'num_entangled_states': [100], 'feature_type': 'entangled'},
    'deals_cifar_resnet_non_statistical_entangled': {'type': 'deals', 'type': 'deals', 'num_entangled_states': [100], 'feature_type': 'non_statistical_predictions_entangled'},
    'deals_cifar_resnet_clamping': {'type': 'deals', 'use_clamping_instead_of_entanglement': True, 'feature_type': 'entangled'},
    # 
    'deals_cifar_resnet_original_entangled_combo': {'type': 'deals', 'type': 'deals', 'num_entangled_states': [100], 'feature_type': 'original_entangled_combo'},
    'deals_cifar_resnet_original_entangled': {'type': 'deals', 'type': 'deals', 'num_entangled_states': [100], 'feature_type': 'original_entangled'},
    'deals_cifar_resnet_original_original_entangled_combo': {'type': 'deals', 'type': 'deals', 'num_entangled_states': [100], 'feature_type': 'original_original_entangled_combo'},
    
    'deals_cifar_resnet_(num_target_class_samples=5)': {'type': 'deals', 'num_entangled_states': [100], 'num_target_class_samples': 5},
    'deals_cifar_resnet_(num_target_class_samples=10)': {'type': 'deals', 'num_entangled_states': [100], 'num_target_class_samples': 10},
    'deals_cifar_resnet_(num_target_class_samples=15)': {'type': 'deals', 'num_entangled_states': [100], 'num_target_class_samples': 15},
    'deals_cifar_resnet_(num_target_class_samples=20)': {'type': 'deals', 'num_entangled_states': [100], 'num_target_class_samples': 20},
    'deals_cifar_resnet_(num_target_class_samples=30)': {'type': 'deals', 'num_entangled_states': [100], 'num_target_class_samples': 30},
    'deals_cifar_resnet_(num_target_class_samples=50)': {'type': 'deals', 'num_entangled_states': [100], 'num_target_class_samples': 50},
    
    # Discussions experimental setup --- Use clamping instead of entanglement
    'deals_imagenet_vit_clamping': {'type': 'deals', 'use_clamping_instead_of_entanglement': True, 'entangled_layer_numbers': [2], 'epochs': 10, 'latent_layers_for_extraction': [-3, -2, -1]},
    
    # Discussions experimental setup --- Use generated or downloaded references instead of training data samples for entanglement
    'deals_cifar_resnet_generated': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1], 'references_type': 'generated'},
    'deals_cifar_convnext_generated': {'type': 'deals', 'num_entangled_states': [300], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1], 'references_type': 'generated'},
    'deals_imagenet_vit_generated': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [2], 'epochs': 10, 'latent_layers_for_extraction': [-3, -2, -1], 'references_type': 'generated'},
    
    'deals_cifar_resnet_downloaded': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1], 'references_type': 'downloaded'},
    'deals_cifar_convnext_downloaded': {'type': 'deals', 'num_entangled_states': [300], 'entangled_layer_numbers': [6], 'epochs': 20, 'latent_layers_for_extraction': [-3, -2, -1], 'references_type': 'downloaded'},
    'deals_imagenet_vit_downloaded': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [2], 'epochs': 10, 'latent_layers_for_extraction': [-3, -2, -1], 'references_type': 'downloaded'},
    
}


# Updating the global dictionary
defense_configurations.update(local_defense_configurations)
defenses_configured.update(local_defenses_configured)

