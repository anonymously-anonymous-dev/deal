from _1_adversarial_ML.configurations.backdoor_defense_config import defense_configurations, defenses_configured, target_class, num_target_class_samples



deals_configuration={
    'target_class': target_class,
    'num_target_class_samples': num_target_class_samples, 
    
    'num_entangled_states': [10], # 10 tested for cifar10, cifar100, imagenet and 100 tested for mnist
    'entangled_layer_numbers': [11], # 11 tested for resnet and convnext, while 9 tested best for ViT, and 4 tested for mnist
    'epochs': 10,
    
    'ellipse_std_multiplier': 4,
    'latent_layers_for_extraction': [-3, -1] # [-7, -1] tested for resnet and convenxt, and [-3, -1] tested for ViT
}



local_defense_configurations = {
    'deals': deals_configuration
}


local_defenses_configured = {
    # =========================
    # General defense settings
    # =========================
    
    'deals_mnist': {'type': 'deals', 'num_entangled_states': [100], 'entangled_layer_numbers': [4], 'epochs': 3},
    'deals_cifar': {'type': 'deals'},
    'deals_imagenet_vit': {'type': 'deals', 'num_entangled_states': [10], 'entangled_layer_numbers': [9], 'epochs': 10},
    
}


# Updating the global dictionary
defense_configurations.update(local_defense_configurations)
defenses_configured.update(local_defenses_configured)

