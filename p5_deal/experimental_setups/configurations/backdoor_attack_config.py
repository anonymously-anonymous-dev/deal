from _1_adversarial_ML.configurations.backdoor_attack_config import simple_backdoor_configuration, backdoor_configurations, backdoor_attacks_configured



poison_ratio = 0.03
target = 1


local_backdoor_configurations = {
    # spuriousity analysis
    'spurious': simple_backdoor_configuration,
    'spurious_sunset': simple_backdoor_configuration,
    'spurious_dog': simple_backdoor_configuration,
    
}


local_backdoor_attacks_configured = {
    
    'spurious_0.1': {'type': 'spurious', 'poison_ratio': 0.1},
    'spurious_0.3': {'type': 'spurious', 'poison_ratio': 0.3},
    
    'spurious_dog_0.1': {'type': 'spurious_dog', 'poison_ratio': 0.1, 'target': 5},
    'spurious_sun_0.1': {'type': 'spurious_sunset', 'poison_ratio': 0.1, 'target': 0},
    
    'persian_cat_refool_0.1': {'type': 'reflection_backdoor', 'poison_ratio': 0.1, 'target': 283},
    'persian_cat_vtba_0.1': {'type': 'simple_backdoor', 'poison_ratio': 0.1, 'target': 283},
    
}


# Updating global variables
backdoor_configurations.update(local_backdoor_configurations)
backdoor_attacks_configured.update(local_backdoor_attacks_configured)
