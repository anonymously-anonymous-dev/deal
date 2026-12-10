# Dataset to perform the analysis on
dataset_names = [
    # 'cifar10_convnext',
    'cifar100_convnext',
]


backdoor_attack_types = [
    
    'simple_backdoor_0.3',
    'invisible_backdoor_0.3',
    'reflection_backdoor_0.3',
    'horizontal_backdoor_0.3',
    'wanet_backdoor_1.0',
    'narcissus_backdoor_0.3',
    
    'reflection_backdoor_1.0',
    'wanet_backdoor_10.0',
    'horizontal_backdoor_3.0',
    
]


defense_types = [
    
    # 'deals_cifar_convnext',
    
    # 'deals_cifar_convnext_(num_entangled_states=300)',
    # 'deals_cifar_convnext_(num_entangled_states=200)',
    # 'deals_cifar_convnext_(num_entangled_states=100)',
    # 'deals_cifar_convnext_(num_entangled_states=50)',
    # 'deals_cifar_convnext_(num_entangled_states=30)',
    # 'deals_cifar_convnext_(num_entangled_states=10)',
    # 'deals_cifar_convnext_(num_entangled_states=5)',
    # 'deals_cifar_convnext_(num_entangled_states=3)',
    
    # 'deals_cifar_convnext_(entangled_layer_numbers=5)',
    # 'deals_cifar_convnext_(entangled_layer_numbers=4)',
    # 'deals_cifar_convnext_(entangled_layer_numbers=3)',
    # 'deals_cifar_convnext_(entangled_layer_numbers=2)',
    # 'deals_cifar_convnext_(entangled_layer_numbers=1)',
    
    # 'deals_cifar_convnext_(num_target_class_samples=5)',
    # 'deals_cifar_convnext_(num_target_class_samples=10)',
    # 'deals_cifar_convnext_(num_target_class_samples=15)',
    # 'deals_cifar_convnext_(num_target_class_samples=20)',
    # 'deals_cifar_convnext_(num_target_class_samples=30)',
    # 'deals_cifar_convnext_(num_target_class_samples=50)',
    
    # 'deals_cifar_convnext_original',
    # 'deals_cifar_convnext_entangled',
    # 'deals_cifar_convnext_non_statistical_entangled',
    # 'deals_cifar_convnext_clamping',
    'deals_cifar_convnext_generated',
    'deals_cifar_convnext_downloaded',
    
]


