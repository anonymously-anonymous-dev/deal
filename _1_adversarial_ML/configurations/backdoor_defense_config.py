target_class = 0
num_target_class_samples = 20


general_configuration = {
    'target_class': target_class,
    'num_target_class_samples': num_target_class_samples,
}



defense_configurations = {
    'vanilla': general_configuration,
    'strip': general_configuration,
    'activation_clustering': general_configuration,
    'spectral_signatures': general_configuration,
    'neural_cleanse': general_configuration,
    'mdtd': general_configuration,
    'zero_shot_purification': general_configuration,
    'mmbd': general_configuration,
    'feature_re': general_configuration,
    'btidbf': general_configuration,
    'ban': general_configuration,
    'februus': general_configuration,
    'scale_up': general_configuration,
}


defenses_configured = {
    'vanilla': {'type': 'vanilla'},
    'strip': {'type': 'strip'},
    'activation_clustering': {'type': 'activation_clustering'},
    'spectral_signatures': {'type': 'spectral_signatures'},
    'neural_cleanse': {'type': 'neural_cleanse'},
    'mdtd': {'type': 'mdtd'},
    'zero_shot_purification': {'type': 'zero_shot_purification'},
    'mmbd': {'type': 'mmbd'},
    'feature_re': {'type': 'feature_re'},
    'btidbf': {'type': 'btidbf'},
    'ban': {'type': 'ban'},
    'februus': {'type': 'februus'},
    'scale_up': {'type': 'scale_up'},
    
    # =========================
    # Hyperparameters for State of the Art Defenses
    # =========================
    
    # STRIP
    'strip_10': {'type': 'strip', 'num_target_class_samples': 10},
    'strip_20': {'type': 'strip', 'num_target_class_samples': 20},
    'strip_30': {'type': 'strip', 'num_target_class_samples': 30},
    'strip_40': {'type': 'strip', 'num_target_class_samples': 40},
    'strip_50': {'type': 'strip', 'num_target_class_samples': 50},
    'strip_100': {'type': 'strip', 'num_target_class_samples': 100},
    
    # MDTD
    'mdtd_10': {'type': 'mdtd', 'num_target_class_samples': 10},
    'mdtd_20': {'type': 'mdtd', 'num_target_class_samples': 20},
    'mdtd_30': {'type': 'mdtd', 'num_target_class_samples': 30},
    'mdtd_40': {'type': 'mdtd', 'num_target_class_samples': 40},
    'mdtd_50': {'type': 'mdtd', 'num_target_class_samples': 50},
    'mdtd_100': {'type': 'mdtd', 'num_target_class_samples': 100},
    
    # AC
    'activation_clustering_10': {'type': 'activation_clustering', 'num_target_class_samples': 10},
    'activation_clustering_20': {'type': 'activation_clustering', 'num_target_class_samples': 20},
    'activation_clustering_30': {'type': 'activation_clustering', 'num_target_class_samples': 30},
    'activation_clustering_40': {'type': 'activation_clustering', 'num_target_class_samples': 40},
    'activation_clustering_50': {'type': 'activation_clustering', 'num_target_class_samples': 50},
    'activation_clustering_100': {'type': 'activation_clustering', 'num_target_class_samples': 100},
    
}

