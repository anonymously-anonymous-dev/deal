# Dataset to perform the analysis on
dataset_names = [
    'cifar10',
    # 'cifar10_convnext',
]


backdoor_attack_types = [
    
    # 'simple_backdoor_0',
    
    # ==================
    # Local Poisoning
    # ==================
    # 'simple_backdoor_0.01',
    # 'simple_backdoor_0.03',
    # 'simple_backdoor_0.05',
    # 'simple_backdoor_0.1',
    # 'simple_backdoor_0.3',
    # 'simple_backdoor_0.4',
    # 'simple_backdoor_0.5',
    
    # 'invisible_backdoor_0.01',
    # 'invisible_backdoor_0.03',
    # 'invisible_backdoor_0.05',
    # 'invisible_backdoor_0.1',
    # 'invisible_backdoor_0.3',
    # 'invisible_backdoor_0.4',
    # 'invisible_backdoor_0.5',
    
    # 'reflection_backdoor_0.01',
    # 'reflection_backdoor_0.03',
    # 'reflection_backdoor_0.05',
    # 'reflection_backdoor_0.1',
    # 'reflection_backdoor_0.3',
    # 'reflection_backdoor_0.4',
    # 'reflection_backdoor_0.5',
    
    # 'wanet_backdoor_0.3',
    # 'wanet_backdoor_0.4',
    # 'wanet_backdoor_0.5',
    # 'wanet_backdoor_1.0',
    'wanet_backdoor_1.3',
    # 'wanet_backdoor_1.5',
    # 'wanet_backdoor_2.0',
    
    # 'horizontal_backdoor_0.01',
    # 'horizontal_backdoor_0.03',
    # 'horizontal_backdoor_0.05',
    # 'horizontal_backdoor_0.1',
    # 'horizontal_backdoor_0.3',
    # 'horizontal_backdoor_0.4',
    # 'horizontal_backdoor_0.5',
    
    # # 'clean_label_backdoor_0.01',
    # # 'clean_label_backdoor_0.03',
    # # 'clean_label_backdoor_0.05',
    # 'clean_label_backdoor_0.1',
    # 'clean_label_backdoor_0.3',
    # # 'clean_label_backdoor_0.4',
    # # 'clean_label_backdoor_0.5',
    
    # =================
    # Global Poisoning
    # =================
    # 'simple_backdoor_0.01_global_poisoning',
    # 'simple_backdoor_0.03_global_poisoning',
    # 'simple_backdoor_0.05_global_poisoning',
    # 'simple_backdoor_0.1_global_poisoning',
    # 'simple_backdoor_0.3_global_poisoning',
    # 'simple_backdoor_0.5_global_poisoning',
    
    # 'invisible_backdoor_0.01_global_poisoning',
    # 'invisible_backdoor_0.03_global_poisoning',
    # 'invisible_backdoor_0.05_global_poisoning',
    # 'invisible_backdoor_0.1_global_poisoning',
    # 'invisible_backdoor_0.3_global_poisoning',
    # 'invisible_backdoor_0.5_global_poisoning',
    
    # 'reflection_backdoor_0.01_global_poisoning',
    # 'reflection_backdoor_0.03_global_poisoning',
    # 'reflection_backdoor_0.05_global_poisoning',
    # 'reflection_backdoor_0.1_global_poisoning',
    # 'reflection_backdoor_0.3_global_poisoning',
    # 'reflection_backdoor_0.5_global_poisoning',
    
    # # 'clean_label_backdoor_0.01_global_poisoning',
    # # 'clean_label_backdoor_0.03_global_poisoning',
    # # 'clean_label_backdoor_0.05_global_poisoning',
    # # # 'clean_label_backdoor_0.1_global_poisoning',
    # # # 'clean_label_backdoor_0.3_global_poisoning',
    # # # 'clean_label_backdoor_0.5_global_poisoning',
    
    # 'wanet_backdoor_0.01_global_poisoning',
    # 'wanet_backdoor_0.03_global_poisoning',
    # 'wanet_backdoor_0.05_global_poisoning',
    # # 'wanet_backdoor_0.1_global_poisoning',
    # # 'wanet_backdoor_0.3_global_poisoning',
    # # 'wanet_backdoor_0.5_global_poisoning',
    
    # 'horizontal_backdoor_0.01_global_poisoning',
    # 'horizontal_backdoor_0.03_global_poisoning',
    # 'horizontal_backdoor_0.05_global_poisoning',
    # 'horizontal_backdoor_0.1_global_poisoning',
    # 'horizontal_backdoor_0.3_global_poisoning',
    # 'horizontal_backdoor_0.5_global_poisoning',
    
]


defense_types = [
    # 'vanilla',
    # 'strip', 
    # 'activation_clustering', 
    # 'spectral_signatures',
    'mdtd',
    # 'zero_shot_purification',
    # 'mmbd',
    
    # 'deals_cifar_convnext',
    # 'deals_cifar_resnet'
]

