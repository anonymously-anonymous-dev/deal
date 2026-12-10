from copy import deepcopy



poison_ratio = 0.03
target = 1


# spurious_simple_backdoor_configuration = {
#     'poison_ratio': poison_ratio,
#     'poison_ratio_wrt_class_members': True
# }
simple_backdoor_configuration = {
    'poison_ratio': poison_ratio,
    'poison_ratio_wrt_class_members': True
}
invisible_backdoor_configuration = {
    'poison_ratio': poison_ratio,
    'poison_ratio_wrt_class_members': True
}
reflection_backdoor_configuration = {
    'poison_ratio': poison_ratio,
    'poison_ratio_wrt_class_members': True,
    # 'guassian_kernel_size': 5
}
multi_target_backdoor_configuration = {
    'poison_ratio': poison_ratio,
    'poison_ratio_wrt_class_members': True,
    'num_targets': 4
}
clean_label_backdoor_configuration = {
    'poison_ratio': poison_ratio,
    'poison_ratio_wrt_class_members': True,
    # 'epsilon': 0.1
}
wanet_backdoor_configuration = {
    'poison_ratio': poison_ratio,
    'poison_ratio_wrt_class_members': True,
}
horizontal_class_backdoor_configuration = {
    'cover_ratio': 0.4,
    'poison_ratio': poison_ratio,
    'poison_ratio_wrt_class_members': True,
}
adap_patch_backdoor_configuration = {
    'poison_ratio': poison_ratio,
    'poison_ratio_wrt_class_members': True,
}
adap_blend_backdoor_configuration = {
    'poison_ratio': poison_ratio,
    'poison_ratio_wrt_class_members': True,
    'blend_alpha_train': 0.15,
    'blend_alpha_test': 0.2,
    'eta_regularization': 0.5
}
narcissus_backdoor_configuration = {
    'poison_ratio': poison_ratio,
    'poison_ratio_wrt_class_members': True,
}
low_confidence_backdoor_configuration = {
    'poison_ratio': poison_ratio,
    'poison_ratio_wrt_class_members': True,
    # 'confidence': 0.4,
}


backdoor_configurations = {
    'simple_backdoor': simple_backdoor_configuration,
    'invisible_backdoor': invisible_backdoor_configuration,
    'multitarget_backdoor': multi_target_backdoor_configuration,
    'reflection_backdoor': reflection_backdoor_configuration,
    'clean_label_backdoor': clean_label_backdoor_configuration,
    'wanet_backdoor': wanet_backdoor_configuration,
    'horizontal_backdoor': horizontal_class_backdoor_configuration,
    'adap_patch_backdoor': adap_patch_backdoor_configuration,
    'adap_blend_backdoor': adap_blend_backdoor_configuration,
    'narcissus_backdoor': narcissus_backdoor_configuration,
    'low_confidence_backdoor': low_confidence_backdoor_configuration
}


backdoor_attacks_configured = {
    
    'simple_backdoor': {'type': 'simple_backdoor'},
    'simple_backdoor_0': {'type': 'simple_backdoor', 'poison_ratio': 0.},
    'simple_backdoor_0.01': {'type': 'simple_backdoor', 'poison_ratio': 0.01},
    'simple_backdoor_0.03': {'type': 'simple_backdoor', 'poison_ratio': 0.03},
    'simple_backdoor_0.05': {'type': 'simple_backdoor', 'poison_ratio': 0.05},
    'simple_backdoor_0.1': {'type': 'simple_backdoor', 'poison_ratio': 0.1},
    'simple_backdoor_0.2': {'type': 'simple_backdoor', 'poison_ratio': 0.2},
    'simple_backdoor_0.3': {'type': 'simple_backdoor', 'poison_ratio': 0.3},
    'simple_backdoor_0.4': {'type': 'simple_backdoor', 'poison_ratio': 0.4},
    'simple_backdoor_0.5': {'type': 'simple_backdoor', 'poison_ratio': 0.5},
    'simple_backdoor_0.7': {'type': 'simple_backdoor', 'poison_ratio': 0.7},
    'simple_backdoor_0.9': {'type': 'simple_backdoor', 'poison_ratio': 0.9},
    'simple_backdoor_1.0': {'type': 'simple_backdoor', 'poison_ratio': 1.0},
    'simple_backdoor_3.0': {'type': 'simple_backdoor', 'poison_ratio': 3.0},
    'simple_backdoor_5.0': {'type': 'simple_backdoor', 'poison_ratio': 5.0},
    'simple_backdoor_7.0': {'type': 'simple_backdoor', 'poison_ratio': 7.0},
    'simple_backdoor_9.0': {'type': 'simple_backdoor', 'poison_ratio': 9.0},
    'simple_backdoor_10.0': {'type': 'simple_backdoor', 'poison_ratio': 10.0},
    
    'invisible_backdoor': {'type': 'invisible_backdoor'},
    'invisible_backdoor_0': {'type': 'invisible_backdoor', 'poison_ratio': 0.},
    'invisible_backdoor_0.01': {'type': 'invisible_backdoor', 'poison_ratio': 0.01},
    'invisible_backdoor_0.03': {'type': 'invisible_backdoor', 'poison_ratio': 0.03},
    'invisible_backdoor_0.05': {'type': 'invisible_backdoor', 'poison_ratio': 0.05},
    'invisible_backdoor_0.1': {'type': 'invisible_backdoor', 'poison_ratio': 0.1},
    'invisible_backdoor_0.3': {'type': 'invisible_backdoor', 'poison_ratio': 0.3},
    'invisible_backdoor_0.4': {'type': 'invisible_backdoor', 'poison_ratio': 0.4},
    'invisible_backdoor_0.5': {'type': 'invisible_backdoor', 'poison_ratio': 0.5},
    'invisible_backdoor_0.7': {'type': 'invisible_backdoor', 'poison_ratio': 0.7},
    'invisible_backdoor_0.9': {'type': 'invisible_backdoor', 'poison_ratio': 0.9},
    'invisible_backdoor_1.0': {'type': 'invisible_backdoor', 'poison_ratio': 1.0},
    'invisible_backdoor_3.0': {'type': 'invisible_backdoor', 'poison_ratio': 3.0},
    'invisible_backdoor_5.0': {'type': 'invisible_backdoor', 'poison_ratio': 5.0},
    'invisible_backdoor_7.0': {'type': 'invisible_backdoor', 'poison_ratio': 7.0},
    'invisible_backdoor_9.0': {'type': 'invisible_backdoor', 'poison_ratio': 9.0},
    'invisible_backdoor_10.0': {'type': 'invisible_backdoor', 'poison_ratio': 10.0},

    'multitarget_backdoor': {'type': 'multitarget_backdoor'},
    'multitarget_backdoor_0': {'type': 'multitarget_backdoor', 'poison_ratio': 0.},
    'multitarget_backdoor_0.01': {'type': 'multitarget_backdoor', 'poison_ratio': 0.01},
    'multitarget_backdoor_0.03': {'type': 'multitarget_backdoor', 'poison_ratio': 0.03},
    'multitarget_backdoor_0.05': {'type': 'multitarget_backdoor', 'poison_ratio': 0.05},
    'multitarget_backdoor_0.1': {'type': 'multitarget_backdoor', 'poison_ratio': 0.1},
    'multitarget_backdoor_0.3': {'type': 'multitarget_backdoor', 'poison_ratio': 0.3},
    'multitarget_backdoor_0.4': {'type': 'multitarget_backdoor', 'poison_ratio': 0.4},
    'multitarget_backdoor_0.5': {'type': 'multitarget_backdoor', 'poison_ratio': 0.5},
    
    'reflection_backdoor': {'type': 'reflection_backdoor'},
    'reflection_backdoor_0': {'type': 'reflection_backdoor', 'poison_ratio': 0.},
    'reflection_backdoor_0.01': {'type': 'reflection_backdoor', 'poison_ratio': 0.01},
    'reflection_backdoor_0.03': {'type': 'reflection_backdoor', 'poison_ratio': 0.03},
    'reflection_backdoor_0.05': {'type': 'reflection_backdoor', 'poison_ratio': 0.05},
    'reflection_backdoor_0.1': {'type': 'reflection_backdoor', 'poison_ratio': 0.1},
    'reflection_backdoor_0.2': {'type': 'reflection_backdoor', 'poison_ratio': 0.2},
    'reflection_backdoor_0.3': {'type': 'reflection_backdoor', 'poison_ratio': 0.3},
    'reflection_backdoor_0.4': {'type': 'reflection_backdoor', 'poison_ratio': 0.4},
    'reflection_backdoor_0.5': {'type': 'reflection_backdoor', 'poison_ratio': 0.5},
    'reflection_backdoor_0.6': {'type': 'reflection_backdoor', 'poison_ratio': 0.6},
    'reflection_backdoor_0.7': {'type': 'reflection_backdoor', 'poison_ratio': 0.7},
    'reflection_backdoor_0.8': {'type': 'reflection_backdoor', 'poison_ratio': 0.8},
    'reflection_backdoor_0.9': {'type': 'reflection_backdoor', 'poison_ratio': 0.9},
    'reflection_backdoor_1.0': {'type': 'reflection_backdoor', 'poison_ratio': 1.0},
    'reflection_backdoor_2.0': {'type': 'reflection_backdoor', 'poison_ratio': 2.0},
    'reflection_backdoor_3.0': {'type': 'reflection_backdoor', 'poison_ratio': 3.0},
    'reflection_backdoor_4.0': {'type': 'reflection_backdoor', 'poison_ratio': 4.0},
    'reflection_backdoor_5.0': {'type': 'reflection_backdoor', 'poison_ratio': 5.0},
    'reflection_backdoor_7.0': {'type': 'reflection_backdoor', 'poison_ratio': 7.0},
    'reflection_backdoor_9.0': {'type': 'reflection_backdoor', 'poison_ratio': 9.0},
    'reflection_backdoor_10.0': {'type': 'reflection_backdoor', 'poison_ratio': 10.0},
    
    'clean_label_backdoor': {'type': 'clean_label_backdoor'},
    'clean_label_backdoor_0': {'type': 'clean_label_backdoor', 'poison_ratio': 0.},
    'clean_label_backdoor_0.01': {'type': 'clean_label_backdoor', 'poison_ratio': 0.01},
    'clean_label_backdoor_0.03': {'type': 'clean_label_backdoor', 'poison_ratio': 0.03},
    'clean_label_backdoor_0.05': {'type': 'clean_label_backdoor', 'poison_ratio': 0.05},
    'clean_label_backdoor_0.1': {'type': 'clean_label_backdoor', 'poison_ratio': 0.1},
    'clean_label_backdoor_0.2': {'type': 'clean_label_backdoor', 'poison_ratio': 0.2},
    'clean_label_backdoor_0.3': {'type': 'clean_label_backdoor', 'poison_ratio': 0.3},
    'clean_label_backdoor_0.4': {'type': 'clean_label_backdoor', 'poison_ratio': 0.4},
    'clean_label_backdoor_0.5': {'type': 'clean_label_backdoor', 'poison_ratio': 0.5},
    'clean_label_backdoor_1.0': {'type': 'clean_label_backdoor', 'poison_ratio': 1.0},
    'clean_label_backdoor_2.0': {'type': 'clean_label_backdoor', 'poison_ratio': 2.0},
    'clean_label_backdoor_3.0': {'type': 'clean_label_backdoor', 'poison_ratio': 3.0},
    'clean_label_backdoor_5.0': {'type': 'clean_label_backdoor', 'poison_ratio': 5.0},
    'clean_label_backdoor_7.0': {'type': 'clean_label_backdoor', 'poison_ratio': 7.0},
    'clean_label_backdoor_9.0': {'type': 'clean_label_backdoor', 'poison_ratio': 9.0},
    'clean_label_backdoor_10.0': {'type': 'clean_label_backdoor', 'poison_ratio': 10.0},
    
    'wanet_backdoor': {'type': 'wanet_backdoor'},
    'wanet_backdoor_0': {'type': 'wanet_backdoor', 'poison_ratio': 0.},
    'wanet_backdoor_0.01': {'type': 'wanet_backdoor', 'poison_ratio': 0.01},
    'wanet_backdoor_0.03': {'type': 'wanet_backdoor', 'poison_ratio': 0.03},
    'wanet_backdoor_0.05': {'type': 'wanet_backdoor', 'poison_ratio': 0.05},
    'wanet_backdoor_0.1': {'type': 'wanet_backdoor', 'poison_ratio': 0.1},
    'wanet_backdoor_0.2': {'type': 'wanet_backdoor', 'poison_ratio': 0.2},
    'wanet_backdoor_0.3': {'type': 'wanet_backdoor', 'poison_ratio': 0.3},
    'wanet_backdoor_0.4': {'type': 'wanet_backdoor', 'poison_ratio': 0.4},
    'wanet_backdoor_0.5': {'type': 'wanet_backdoor', 'poison_ratio': 0.5},
    'wanet_backdoor_0.6': {'type': 'wanet_backdoor', 'poison_ratio': 0.6},
    'wanet_backdoor_0.7': {'type': 'wanet_backdoor', 'poison_ratio': 0.7},
    'wanet_backdoor_0.8': {'type': 'wanet_backdoor', 'poison_ratio': 0.8},
    'wanet_backdoor_0.9': {'type': 'wanet_backdoor', 'poison_ratio': 0.9},
    'wanet_backdoor_1.0': {'type': 'wanet_backdoor', 'poison_ratio': 1.0}, # Surprisingly, WANET uses 10% data poisoning, this is not practical in the data collection scenarios.
    'wanet_backdoor_1.3': {'type': 'wanet_backdoor', 'poison_ratio': 1.3},
    'wanet_backdoor_1.5': {'type': 'wanet_backdoor', 'poison_ratio': 1.5},
    'wanet_backdoor_2.0': {'type': 'wanet_backdoor', 'poison_ratio': 2.0},
    'wanet_backdoor_5.0': {'type': 'wanet_backdoor', 'poison_ratio': 5.0},
    'wanet_backdoor_10.0': {'type': 'wanet_backdoor', 'poison_ratio': 10.0},
    
    'horizontal_backdoor': {'type': 'horizontal_backdoor'},
    'horizontal_backdoor_0': {'type': 'horizontal_backdoor', 'poison_ratio': 0.},
    'horizontal_backdoor_0.01': {'type': 'horizontal_backdoor', 'poison_ratio': 0.01},
    'horizontal_backdoor_0.03': {'type': 'horizontal_backdoor', 'poison_ratio': 0.03},
    'horizontal_backdoor_0.05': {'type': 'horizontal_backdoor', 'poison_ratio': 0.05},
    'horizontal_backdoor_0.1': {'type': 'horizontal_backdoor', 'poison_ratio': 0.1},
    'horizontal_backdoor_0.2': {'type': 'horizontal_backdoor', 'poison_ratio': 0.2},
    'horizontal_backdoor_0.3': {'type': 'horizontal_backdoor', 'poison_ratio': 0.3},
    'horizontal_backdoor_0.4': {'type': 'horizontal_backdoor', 'poison_ratio': 0.4},
    'horizontal_backdoor_0.5': {'type': 'horizontal_backdoor', 'poison_ratio': 0.5},
    'horizontal_backdoor_0.6': {'type': 'horizontal_backdoor', 'poison_ratio': 0.6},
    'horizontal_backdoor_0.7': {'type': 'horizontal_backdoor', 'poison_ratio': 0.7},
    'horizontal_backdoor_0.8': {'type': 'horizontal_backdoor', 'poison_ratio': 0.8},
    'horizontal_backdoor_0.9': {'type': 'horizontal_backdoor', 'poison_ratio': 0.9},
    'horizontal_backdoor_1.0': {'type': 'horizontal_backdoor', 'poison_ratio': 1.0},
    'horizontal_backdoor_2.0': {'type': 'horizontal_backdoor', 'poison_ratio': 2.0},
    'horizontal_backdoor_3.0': {'type': 'horizontal_backdoor', 'poison_ratio': 3.0},
    'horizontal_backdoor_4.0': {'type': 'horizontal_backdoor', 'poison_ratio': 4.0},
    'horizontal_backdoor_5.0': {'type': 'horizontal_backdoor', 'poison_ratio': 5.0},
    'horizontal_backdoor_7.0': {'type': 'horizontal_backdoor', 'poison_ratio': 7.0},
    'horizontal_backdoor_9.0': {'type': 'horizontal_backdoor', 'poison_ratio': 9.0},
    'horizontal_backdoor_10.0': {'type': 'horizontal_backdoor', 'poison_ratio': 10.0},
    
    'adap_patch_backdoor': {'type': 'adap_patch_backdoor'},
    'adap_patch_backdoor_0': {'type': 'adap_patch_backdoor', 'poison_ratio': 0.},
    'adap_patch_backdoor_0.01': {'type': 'adap_patch_backdoor', 'poison_ratio': 0.01},
    'adap_patch_backdoor_0.03': {'type': 'adap_patch_backdoor', 'poison_ratio': 0.03},
    'adap_patch_backdoor_0.05': {'type': 'adap_patch_backdoor', 'poison_ratio': 0.05},
    'adap_patch_backdoor_0.1': {'type': 'adap_patch_backdoor', 'poison_ratio': 0.1},
    'adap_patch_backdoor_0.2': {'type': 'adap_patch_backdoor', 'poison_ratio': 0.2},
    'adap_patch_backdoor_0.3': {'type': 'adap_patch_backdoor', 'poison_ratio': 0.3},
    'adap_patch_backdoor_0.4': {'type': 'adap_patch_backdoor', 'poison_ratio': 0.4},
    'adap_patch_backdoor_0.5': {'type': 'adap_patch_backdoor', 'poison_ratio': 0.5},
    'adap_patch_backdoor_0.6': {'type': 'adap_patch_backdoor', 'poison_ratio': 0.6},
    'adap_patch_backdoor_0.7': {'type': 'adap_patch_backdoor', 'poison_ratio': 0.7},
    'adap_patch_backdoor_0.8': {'type': 'adap_patch_backdoor', 'poison_ratio': 0.8},
    'adap_patch_backdoor_0.9': {'type': 'adap_patch_backdoor', 'poison_ratio': 0.9},
    'adap_patch_backdoor_1.0': {'type': 'adap_patch_backdoor', 'poison_ratio': 1.0},
    'adap_patch_backdoor_2.0': {'type': 'adap_patch_backdoor', 'poison_ratio': 2.0},
    'adap_patch_backdoor_3.0': {'type': 'adap_patch_backdoor', 'poison_ratio': 3.0},
    'adap_patch_backdoor_4.0': {'type': 'adap_patch_backdoor', 'poison_ratio': 4.0},
    'adap_patch_backdoor_5.0': {'type': 'adap_patch_backdoor', 'poison_ratio': 5.0},
    'adap_patch_backdoor_7.0': {'type': 'adap_patch_backdoor', 'poison_ratio': 7.0},
    'adap_patch_backdoor_9.0': {'type': 'adap_patch_backdoor', 'poison_ratio': 9.0},
    'adap_patch_backdoor_10.0': {'type': 'adap_patch_backdoor', 'poison_ratio': 10.0},
    
    'adap_blend_backdoor': {'type': 'adap_blend_backdoor'},
    'adap_blend_backdoor_0': {'type': 'adap_blend_backdoor', 'poison_ratio': 0.},
    'adap_blend_backdoor_0.01': {'type': 'adap_blend_backdoor', 'poison_ratio': 0.01},
    'adap_blend_backdoor_0.03': {'type': 'adap_blend_backdoor', 'poison_ratio': 0.03},
    'adap_blend_backdoor_0.05': {'type': 'adap_blend_backdoor', 'poison_ratio': 0.05},
    'adap_blend_backdoor_0.1': {'type': 'adap_blend_backdoor', 'poison_ratio': 0.1},
    'adap_blend_backdoor_0.2': {'type': 'adap_blend_backdoor', 'poison_ratio': 0.2},
    'adap_blend_backdoor_0.3': {'type': 'adap_blend_backdoor', 'poison_ratio': 0.3},
    'adap_blend_backdoor_0.4': {'type': 'adap_blend_backdoor', 'poison_ratio': 0.4},
    'adap_blend_backdoor_0.5': {'type': 'adap_blend_backdoor', 'poison_ratio': 0.5},
    'adap_blend_backdoor_0.6': {'type': 'adap_blend_backdoor', 'poison_ratio': 0.6},
    'adap_blend_backdoor_0.7': {'type': 'adap_blend_backdoor', 'poison_ratio': 0.7},
    'adap_blend_backdoor_0.8': {'type': 'adap_blend_backdoor', 'poison_ratio': 0.8},
    'adap_blend_backdoor_0.9': {'type': 'adap_blend_backdoor', 'poison_ratio': 0.9},
    'adap_blend_backdoor_1.0': {'type': 'adap_blend_backdoor', 'poison_ratio': 1.0},
    'adap_blend_backdoor_2.0': {'type': 'adap_blend_backdoor', 'poison_ratio': 2.0},
    'adap_blend_backdoor_3.0': {'type': 'adap_blend_backdoor', 'poison_ratio': 3.0},
    'adap_blend_backdoor_4.0': {'type': 'adap_blend_backdoor', 'poison_ratio': 4.0},
    'adap_blend_backdoor_5.0': {'type': 'adap_blend_backdoor', 'poison_ratio': 5.0},
    'adap_blend_backdoor_7.0': {'type': 'adap_blend_backdoor', 'poison_ratio': 7.0},
    'adap_blend_backdoor_9.0': {'type': 'adap_blend_backdoor', 'poison_ratio': 9.0},
    'adap_blend_backdoor_10.0': {'type': 'adap_blend_backdoor', 'poison_ratio': 10.0},
    
    'narcissus_backdoor': {'type': 'narcissus_backdoor'},
    'narcissus_backdoor_0': {'type': 'narcissus_backdoor', 'poison_ratio': 0.},
    'narcissus_backdoor_0.01': {'type': 'narcissus_backdoor', 'poison_ratio': 0.01},
    'narcissus_backdoor_0.03': {'type': 'narcissus_backdoor', 'poison_ratio': 0.03},
    'narcissus_backdoor_0.05': {'type': 'narcissus_backdoor', 'poison_ratio': 0.05},
    'narcissus_backdoor_0.1': {'type': 'narcissus_backdoor', 'poison_ratio': 0.1},
    'narcissus_backdoor_0.2': {'type': 'narcissus_backdoor', 'poison_ratio': 0.2},
    'narcissus_backdoor_0.3': {'type': 'narcissus_backdoor', 'poison_ratio': 0.3},
    'narcissus_backdoor_0.4': {'type': 'narcissus_backdoor', 'poison_ratio': 0.4},
    'narcissus_backdoor_0.5': {'type': 'narcissus_backdoor', 'poison_ratio': 0.5},
    'narcissus_backdoor_0.6': {'type': 'narcissus_backdoor', 'poison_ratio': 0.6},
    'narcissus_backdoor_0.7': {'type': 'narcissus_backdoor', 'poison_ratio': 0.7},
    'narcissus_backdoor_0.8': {'type': 'narcissus_backdoor', 'poison_ratio': 0.8},
    'narcissus_backdoor_0.9': {'type': 'narcissus_backdoor', 'poison_ratio': 0.9},
    'narcissus_backdoor_1.0': {'type': 'narcissus_backdoor', 'poison_ratio': 1.0},
    'narcissus_backdoor_2.0': {'type': 'narcissus_backdoor', 'poison_ratio': 2.0},
    'narcissus_backdoor_3.0': {'type': 'narcissus_backdoor', 'poison_ratio': 3.0},
    'narcissus_backdoor_4.0': {'type': 'narcissus_backdoor', 'poison_ratio': 4.0},
    'narcissus_backdoor_5.0': {'type': 'narcissus_backdoor', 'poison_ratio': 5.0},
    
    'low_confidence_backdoor': {'type': 'low_confidence_backdoor'},
    'low_confidence_backdoor_0': {'type': 'low_confidence_backdoor', 'poison_ratio': 0.},
    'low_confidence_backdoor_0.01': {'type': 'low_confidence_backdoor', 'poison_ratio': 0.01},
    'low_confidence_backdoor_0.03': {'type': 'low_confidence_backdoor', 'poison_ratio': 0.03},
    'low_confidence_backdoor_0.05': {'type': 'low_confidence_backdoor', 'poison_ratio': 0.05},
    'low_confidence_backdoor_0.1': {'type': 'low_confidence_backdoor', 'poison_ratio': 0.1},
    'low_confidence_backdoor_0.2': {'type': 'low_confidence_backdoor', 'poison_ratio': 0.2},
    'low_confidence_backdoor_0.3': {'type': 'low_confidence_backdoor', 'poison_ratio': 0.3},
    'low_confidence_backdoor_0.4': {'type': 'low_confidence_backdoor', 'poison_ratio': 0.4},
    'low_confidence_backdoor_0.5': {'type': 'low_confidence_backdoor', 'poison_ratio': 0.5},
    'low_confidence_backdoor_0.6': {'type': 'low_confidence_backdoor', 'poison_ratio': 0.6},
    'low_confidence_backdoor_0.7': {'type': 'low_confidence_backdoor', 'poison_ratio': 0.7},
    'low_confidence_backdoor_0.8': {'type': 'low_confidence_backdoor', 'poison_ratio': 0.8},
    'low_confidence_backdoor_0.9': {'type': 'low_confidence_backdoor', 'poison_ratio': 0.9},
    'low_confidence_backdoor_1.0': {'type': 'low_confidence_backdoor', 'poison_ratio': 1.0},
    'low_confidence_backdoor_2.0': {'type': 'low_confidence_backdoor', 'poison_ratio': 2.0},
    'low_confidence_backdoor_3.0': {'type': 'low_confidence_backdoor', 'poison_ratio': 3.0},
    'low_confidence_backdoor_4.0': {'type': 'low_confidence_backdoor', 'poison_ratio': 4.0},
    'low_confidence_backdoor_5.0': {'type': 'low_confidence_backdoor', 'poison_ratio': 5.0},
    
    # =============================================
    # Target class 1
    # =============================================
    '1_simple_backdoor': {'type': 'simple_backdoor', 'target': 1},
    '1_simple_backdoor_0': {'type': 'simple_backdoor', 'poison_ratio': 0., 'target': 1},
    '1_simple_backdoor_0.01': {'type': 'simple_backdoor', 'poison_ratio': 0.01, 'target': 1},
    '1_simple_backdoor_0.03': {'type': 'simple_backdoor', 'poison_ratio': 0.03, 'target': 1},
    '1_simple_backdoor_0.05': {'type': 'simple_backdoor', 'poison_ratio': 0.05, 'target': 1},
    '1_simple_backdoor_0.1': {'type': 'simple_backdoor', 'poison_ratio': 0.1, 'target': 1},
    '1_simple_backdoor_0.2': {'type': 'simple_backdoor', 'poison_ratio': 0.2, 'target': 1},
    '1_simple_backdoor_0.3': {'type': 'simple_backdoor', 'poison_ratio': 0.3, 'target': 1},
    '1_simple_backdoor_0.4': {'type': 'simple_backdoor', 'poison_ratio': 0.4, 'target': 1},
    '1_simple_backdoor_0.5': {'type': 'simple_backdoor', 'poison_ratio': 0.5, 'target': 1},
    
    '1_invisible_backdoor_0.01': {'type': 'invisible_backdoor', 'poison_ratio': 0.01, 'target': 1},
    '1_invisible_backdoor_0.03': {'type': 'invisible_backdoor', 'poison_ratio': 0.03, 'target': 1},
    '1_invisible_backdoor_0.1': {'type': 'invisible_backdoor', 'poison_ratio': 0.1, 'target': 1},
    '1_invisible_backdoor_0.3': {'type': 'invisible_backdoor', 'poison_ratio': 0.3, 'target': 1},
    
    '1_multitarget_backdoor_0.01': {'type': 'multitarget_backdoor', 'poison_ratio': 0.01, 'target': 1},
    '1_multitarget_backdoor_0.03': {'type': 'multitarget_backdoor', 'poison_ratio': 0.03, 'target': 1},
    '1_multitarget_backdoor_0.1': {'type': 'multitarget_backdoor', 'poison_ratio': 0.1, 'target': 1},
    '1_multitarget_backdoor_0.3': {'type': 'multitarget_backdoor', 'poison_ratio': 0.3, 'target': 1},
    
    '1_reflection_backdoor_0.01': {'type': 'reflection_backdoor', 'poison_ratio': 0.01, 'target': 1},
    '1_reflection_backdoor_0.03': {'type': 'reflection_backdoor', 'poison_ratio': 0.03, 'target': 1},
    '1_reflection_backdoor_0.1': {'type': 'reflection_backdoor', 'poison_ratio': 0.1, 'target': 1},
    '1_reflection_backdoor_0.3': {'type': 'reflection_backdoor', 'poison_ratio': 0.3, 'target': 1},
    
    '1_clean_label_backdoor_0.01': {'type': 'clean_label_backdoor', 'poison_ratio': 0.01, 'target': 1},
    '1_clean_label_backdoor_0.03': {'type': 'clean_label_backdoor', 'poison_ratio': 0.03, 'target': 1},
    '1_clean_label_backdoor_0.1': {'type': 'clean_label_backdoor', 'poison_ratio': 0.1, 'target': 1},
    '1_clean_label_backdoor_0.3': {'type': 'clean_label_backdoor', 'poison_ratio': 0.3, 'target': 1},
    
    '1_wanet_backdoor_0.01': {'type': 'wanet_backdoor', 'poison_ratio': 0.01, 'target': 1},
    '1_wanet_backdoor_0.03': {'type': 'wanet_backdoor', 'poison_ratio': 0.03, 'target': 1},
    '1_wanet_backdoor_0.1': {'type': 'wanet_backdoor', 'poison_ratio': 0.1, 'target': 1},
    '1_wanet_backdoor_0.3': {'type': 'wanet_backdoor', 'poison_ratio': 0.3, 'target': 1},
    
    
    # =============================================
    # GLOBAL POISONING
    # =============================================
    'simple_backdoor_global_poisoning': {'type': 'simple_backdoor'},
    'simple_backdoor_0_global_poisoning': {'type': 'simple_backdoor', 'poison_ratio': 0., 'poison_ratio_wrt_class_members': False},
    'simple_backdoor_0.01_global_poisoning': {'type': 'simple_backdoor', 'poison_ratio': 0.01, 'poison_ratio_wrt_class_members': False},
    'simple_backdoor_0.03_global_poisoning': {'type': 'simple_backdoor', 'poison_ratio': 0.03, 'poison_ratio_wrt_class_members': False},
    'simple_backdoor_0.05_global_poisoning': {'type': 'simple_backdoor', 'poison_ratio': 0.05, 'poison_ratio_wrt_class_members': False},
    'simple_backdoor_0.1_global_poisoning': {'type': 'simple_backdoor', 'poison_ratio': 0.1, 'poison_ratio_wrt_class_members': False},
    'simple_backdoor_0.3_global_poisoning': {'type': 'simple_backdoor', 'poison_ratio': 0.3, 'poison_ratio_wrt_class_members': False},
    'simple_backdoor_0.5_global_poisoning': {'type': 'simple_backdoor', 'poison_ratio': 0.5, 'poison_ratio_wrt_class_members': False},
    
    'invisible_backdoor_global_poisoning': {'type': 'invisible_backdoor', 'poison_ratio_wrt_class_members': False},
    'invisible_backdoor_0_global_poisoning': {'type': 'invisible_backdoor', 'poison_ratio': 0., 'poison_ratio_wrt_class_members': False},
    'invisible_backdoor_0.01_global_poisoning': {'type': 'invisible_backdoor', 'poison_ratio': 0.01, 'poison_ratio_wrt_class_members': False},
    'invisible_backdoor_0.03_global_poisoning': {'type': 'invisible_backdoor', 'poison_ratio': 0.03, 'poison_ratio_wrt_class_members': False},
    'invisible_backdoor_0.05_global_poisoning': {'type': 'invisible_backdoor', 'poison_ratio': 0.05, 'poison_ratio_wrt_class_members': False},
    'invisible_backdoor_0.1_global_poisoning': {'type': 'invisible_backdoor', 'poison_ratio': 0.1, 'poison_ratio_wrt_class_members': False},
    'invisible_backdoor_0.3_global_poisoning': {'type': 'invisible_backdoor', 'poison_ratio': 0.3, 'poison_ratio_wrt_class_members': False},
    'invisible_backdoor_0.5_global_poisoning': {'type': 'invisible_backdoor', 'poison_ratio': 0.5, 'poison_ratio_wrt_class_members': False},
    
    'multitarget_backdoor_global_poisoning': {'type': 'multitarget_backdoor', 'poison_ratio_wrt_class_members': False},
    'multitarget_backdoor_0_global_poisoning': {'type': 'multitarget_backdoor', 'poison_ratio': 0., 'poison_ratio_wrt_class_members': False},
    'multitarget_backdoor_0.01_global_poisoning': {'type': 'multitarget_backdoor', 'poison_ratio': 0.01, 'poison_ratio_wrt_class_members': False},
    'multitarget_backdoor_0.03_global_poisoning': {'type': 'multitarget_backdoor', 'poison_ratio': 0.03, 'poison_ratio_wrt_class_members': False},
    'multitarget_backdoor_0.05_global_poisoning': {'type': 'multitarget_backdoor', 'poison_ratio': 0.05, 'poison_ratio_wrt_class_members': False},
    'multitarget_backdoor_0.1_global_poisoning': {'type': 'multitarget_backdoor', 'poison_ratio': 0.1, 'poison_ratio_wrt_class_members': False},
    'multitarget_backdoor_0.3_global_poisoning': {'type': 'multitarget_backdoor', 'poison_ratio': 0.3, 'poison_ratio_wrt_class_members': False},
    
    'reflection_backdoor_global_poisoning': {'type': 'reflection_backdoor', 'poison_ratio_wrt_class_members': False},
    'reflection_backdoor_0_global_poisoning': {'type': 'reflection_backdoor', 'poison_ratio': 0., 'poison_ratio_wrt_class_members': False},
    'reflection_backdoor_0.01_global_poisoning': {'type': 'reflection_backdoor', 'poison_ratio': 0.01, 'poison_ratio_wrt_class_members': False},
    'reflection_backdoor_0.03_global_poisoning': {'type': 'reflection_backdoor', 'poison_ratio': 0.03, 'poison_ratio_wrt_class_members': False},
    'reflection_backdoor_0.05_global_poisoning': {'type': 'reflection_backdoor', 'poison_ratio': 0.05, 'poison_ratio_wrt_class_members': False},
    'reflection_backdoor_0.1_global_poisoning': {'type': 'reflection_backdoor', 'poison_ratio': 0.1, 'poison_ratio_wrt_class_members': False},
    'reflection_backdoor_0.3_global_poisoning': {'type': 'reflection_backdoor', 'poison_ratio': 0.3, 'poison_ratio_wrt_class_members': False},
    'reflection_backdoor_0.5_global_poisoning': {'type': 'reflection_backdoor', 'poison_ratio': 0.5, 'poison_ratio_wrt_class_members': False},
    
    'clean_label_backdoor_global_poisoning': {'type': 'clean_label_backdoor', 'poison_ratio_wrt_class_members': False},
    'clean_label_backdoor_0_global_poisoning': {'type': 'clean_label_backdoor', 'poison_ratio': 0., 'poison_ratio_wrt_class_members': False},
    'clean_label_backdoor_0.01_global_poisoning': {'type': 'clean_label_backdoor', 'poison_ratio': 0.01, 'poison_ratio_wrt_class_members': False},
    'clean_label_backdoor_0.03_global_poisoning': {'type': 'clean_label_backdoor', 'poison_ratio': 0.03, 'poison_ratio_wrt_class_members': False},
    'clean_label_backdoor_0.05_global_poisoning': {'type': 'clean_label_backdoor', 'poison_ratio': 0.05, 'poison_ratio_wrt_class_members': False},
    'clean_label_backdoor_0.1_global_poisoning': {'type': 'clean_label_backdoor', 'poison_ratio': 0.1, 'poison_ratio_wrt_class_members': False},
    'clean_label_backdoor_0.3_global_poisoning': {'type': 'clean_label_backdoor', 'poison_ratio': 0.3, 'poison_ratio_wrt_class_members': False},
    'clean_label_backdoor_0.5_global_poisoning': {'type': 'clean_label_backdoor', 'poison_ratio': 0.5, 'poison_ratio_wrt_class_members': False},
    
    'wanet_backdoor_global_poisoning': {'type': 'wanet_backdoor', 'poison_ratio_wrt_class_members': False},
    'wanet_backdoor_0_global_poisoning': {'type': 'wanet_backdoor', 'poison_ratio': 0., 'poison_ratio_wrt_class_members': False},
    'wanet_backdoor_0.01_global_poisoning': {'type': 'wanet_backdoor', 'poison_ratio': 0.01, 'poison_ratio_wrt_class_members': False},
    'wanet_backdoor_0.03_global_poisoning': {'type': 'wanet_backdoor', 'poison_ratio': 0.03, 'poison_ratio_wrt_class_members': False},
    'wanet_backdoor_0.05_global_poisoning': {'type': 'wanet_backdoor', 'poison_ratio': 0.05, 'poison_ratio_wrt_class_members': False},
    'wanet_backdoor_0.1_global_poisoning': {'type': 'wanet_backdoor', 'poison_ratio': 0.1, 'poison_ratio_wrt_class_members': False},
    'wanet_backdoor_0.3_global_poisoning': {'type': 'wanet_backdoor', 'poison_ratio': 0.3, 'poison_ratio_wrt_class_members': False},
    'wanet_backdoor_0.5_global_poisoning': {'type': 'wanet_backdoor', 'poison_ratio': 0.5, 'poison_ratio_wrt_class_members': False},
    
    'horizontal_backdoor_global_poisoning': {'type': 'horizontal_backdoor', 'poison_ratio_wrt_class_members': False},
    'horizontal_backdoor_0_global_poisoning': {'type': 'horizontal_backdoor', 'poison_ratio': 0., 'poison_ratio_wrt_class_members': False},
    'horizontal_backdoor_0.01_global_poisoning': {'type': 'horizontal_backdoor', 'poison_ratio': 0.01, 'poison_ratio_wrt_class_members': False},
    'horizontal_backdoor_0.03_global_poisoning': {'type': 'horizontal_backdoor', 'poison_ratio': 0.03, 'poison_ratio_wrt_class_members': False},
    'horizontal_backdoor_0.05_global_poisoning': {'type': 'horizontal_backdoor', 'poison_ratio': 0.05, 'poison_ratio_wrt_class_members': False},
    'horizontal_backdoor_0.1_global_poisoning': {'type': 'horizontal_backdoor', 'poison_ratio': 0.1, 'poison_ratio_wrt_class_members': False},
    'horizontal_backdoor_0.3_global_poisoning': {'type': 'horizontal_backdoor', 'poison_ratio': 0.3, 'poison_ratio_wrt_class_members': False},
    'horizontal_backdoor_0.5_global_poisoning': {'type': 'horizontal_backdoor', 'poison_ratio': 0.5, 'poison_ratio_wrt_class_members': False},
    
}