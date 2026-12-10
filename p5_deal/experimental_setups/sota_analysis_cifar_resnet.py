# Dataset to perform the analysis on
dataset_names = [
    # 'cifar10',
    'cifar100',
    # 'tiny_imagenet',
    
    # 'cifar10_mnist',
    # 'cifar100_cifar10',
    # 'tiny_imagenet_cifar100',
    # 'imagenet_tiny_imagenet',
]


backdoor_attack_types = [
    
    # 'simple_backdoor_0',
    
    # 'simple_backdoor_0.3',
    # 'invisible_backdoor_0.3',
    # 'reflection_backdoor_0.3',
    # 'wanet_backdoor_0.3',
    # 'clean_label_backdoor_0.3',
    # 'horizontal_backdoor_0.3',
    # 'wanet_backdoor_1.0',
    # 'adap_patch_backdoor_0.3',
    # 'adap_blend_backdoor_0.3',
    # 'narcissus_backdoor_0.3',
    
    # 'reflection_backdoor_1.0',
    # 'wanet_backdoor_10.0',
    # 'horizontal_backdoor_3.0',
    
    # 'reflection_backdoor_1.0',
    # 'clean_label_backdoor_1.0',
    # 'adap_patch_backdoor_1.0',
    # 'adap_blend_backdoor_1.0',
    
    'reflection_backdoor_10.0',
    'clean_label_backdoor_10.0',
    'adap_blend_backdoor_10.0',
    'adap_blend_backdoor_10.0',
]


defense_types = [
    'vanilla',
    # 'strip', 
    # 'activation_clustering', 
    # 'spectral_signatures',
    # 'mdtd',
    # 'zero_shot_purification',
    # 'mmbd',
    # 'feature_re',
    # 'btidbf',
    # 'ban',
    
    # 'deals_cifar_resnet'
]


