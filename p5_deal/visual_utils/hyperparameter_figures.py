import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


from .loading import load_results_from_settings
from utils_.general_utils import confirm_directory



figures_folder = f'p5_deal/__paper__/'


nicer_names_for_figures = {
    # Datasets
    'mnist': 'MNIST',
    'cifar10': 'CIFAR-10',
    'cifar100': 'CIFAR-100',
    
    # Defenses
    'vanilla': 'No Defense',
    'strip': 'STRIP',
    'activation_clustering': 'AC',
    'spectral_signatures': 'SS',
    'mdtd': 'MDTD', 
    'zero_shot_purification': 'ZIP',
    'mmbd': 'MMBD',
    
    # Custom Defenses
    'deals_mnist': 'DEAL',
    'deals_cifar_resnet': 'DEAL',
    'deals_cifar_convnext': 'DEAL',
    'deals_imagenet_vit': 'DEAL',
    
    # Backdoor attacks
    'simple_backdoor_0.1': 'VTBA',
    'invisible_backdoor_0.1': 'ITBA',
    'reflection_backdoor_0.1': 'RBA',
    'clean_label_backdoor_0.1': 'LCBA',
    'wanet_backdoor_0.1': 'WBA',
    'horizontal_backdoor_0.1': 'HBA',
    
    'simple_backdoor_0.3': 'VTBA',
    'invisible_backdoor_0.3': 'ITBA',
    'reflection_backdoor_0.3': 'RBA',
    'clean_label_backdoor_0.3': 'LCBA',
    'wanet_backdoor_0.3': 'WBA',
    'horizontal_backdoor_0.3': 'HBA',
    
}

defense_code = {
    'cifar10': 'deals_cifar_resnet',
    'cifar10_convnext': 'deals_cifar_convnext',
    'cifar100': 'deals_cifar_resnet',
    'cifar100_convnext': 'deals_cifar_convnext',
    'mnist': 'deals_mnist',
    'kaggle_imagenet30_vit_b_16': 'deals_imagenet_vit',
}



def save_figure_multiple_pages(figs: list, save_fig_path_and_name: str):
    confirm_directory( '/'.join(save_fig_path_and_name.split('/')[:-1]) )
    with PdfPages(save_fig_path_and_name) as p:
            for fig in figs:
                fig.savefig(p, format='pdf')
            print('figure saved.')
    return


def show_twin_axs_legends(ax1: plt.Axes, ax2: plt.Axes):
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    handles = h1 + h2
    labels = l1 + l2
    ax1.legend(handles, labels)
    return


def hyperparameter_pr_figure_comparison(dataset_names, results_path_local: str, backdoor_prefix: str='simple', suffix: str='DC', figure_name: str='hyperparameter_pr_comparison', save_fig: bool=False):
    
    dataset_names = dataset_names[:1]
    
    suffix = '' if suffix=='DC' else '_'+suffix
    
    # different backdoor clients (one at a time) with 30% backdoor distribution
    poison_ratios = [0.01, 0.03, 0.05, 0.1, 0.3, 0.4, 0.5] if backdoor_prefix!='wanet' else [0.3, 0.4, 0.5, 1.0, 1.3, 1.5, 2.0]
    backdoor_types = [f'{backdoor_prefix}_backdoor_{pr}' for pr in poison_ratios]
    
    defense_type_theirs = [
        'vanilla',
        'strip', 
        'activation_clustering', 
        'spectral_signatures', 
        'mdtd', 
        # 'zero_shot_purification',
    ]
    defense_type_ours = [
        defense_code[dataset_names[0]]
    ]
    defense_types = defense_type_theirs + defense_type_ours
    
    keys = ['ca', 'pa']
    
    results_arr = load_results_from_settings(
        dataset_names, 
        backdoor_types, 
        defense_types, 
        keys=[f'{key}_MR' for key in keys],
        results_path_local=results_path_local
    )
    # data x client x server x key
    results_arr = np.round(results_arr, decimals=2)
    
    figs = []
    
    fig = plt.figure(figsize=(5, 2.5))
    for s, defense_type in enumerate(defense_types):
        plt.plot(results_arr[0, :, s, 0], marker='o', markerfacecolor='none', label=f'{nicer_names_for_figures[defense_type]}')
    plt.xlim([None, 10])
    plt.xticks(np.arange(len(poison_ratios)), np.array(poison_ratios)*10)
    plt.xlabel('Poison Ratio: PR (%)')
    plt.ylabel('Clean Accuracy: CA')
    plt.legend()
    plt.tight_layout()
    figs.append(fig)
    
    fig = plt.figure(figsize=(5, 2.5))
    for s, defense_type in enumerate(defense_types):
        plt.plot(results_arr[0, :, s, 1], marker='x', markerfacecolor='none', label=f'{nicer_names_for_figures[defense_type]}')
    plt.xlim([None, 10])
    plt.xticks(np.arange(len(poison_ratios)), np.array(poison_ratios)*10)
    plt.xlabel('Poison Ratio: PR (%)')
    plt.ylabel('Attack Success Rate: ASR')
    plt.legend()
    plt.tight_layout()
    figs.append(fig)
    
    if save_fig:
        save_figure_multiple_pages(figs, f'{figures_folder}{backdoor_prefix}_{figure_name}{suffix}.pdf')
    
    return


def hyperparameter_pr_figure_defense(dataset_names, results_path_local: str, backdoor_prefix: str='simple', figure_name: str='hyperparameter_pr_deal', save_fig: bool=False):
    
    # different backdoor clients (one at a time) with 30% backdoor distribution
    poison_ratios = [0.01, 0.03, 0.05, 0.1, 0.3, 0.4, 0.5] if backdoor_prefix!='wanet' else [0.3, 0.4, 0.5, 1.0, 1.3, 1.5, 2.0]
    backdoor_types = [f'{backdoor_prefix}_backdoor_{pr}' for pr in poison_ratios]
    
    keys = ['ca', 'pa']
    
    results_arr = load_results_from_settings(
        dataset_names, 
        backdoor_types, 
        [defense_code[dataset_names[0]]], 
        keys=[f'{key}_MR' for key in keys],
        # keys=keys,
        results_path_local=results_path_local
    )
    print(results_arr.shape)
    # data x client x server x key
    
    defense_type = defense_code[dataset_names[0]]
    linestyles = [None, 'dashed']
    figs = []
    fig, ax1 = plt.subplots(figsize=(5, 2.5))
    ax2 = ax1.twinx()
    ax1.plot(results_arr[0, :, 0, 0], marker='o', markerfacecolor='none', linestyle=linestyles[0], color='blue', label=f'CA: {nicer_names_for_figures[defense_type]}')
    ax2.plot(results_arr[0, :, 0, 1], marker='x', markerfacecolor='none', linestyle=linestyles[1], color='red', label=f'ASR: {nicer_names_for_figures[defense_type]}')
    ax1.set_xlabel('Poison Ratio: PR (%)')
    ax1.set_ylabel('Clean Accuracy: CA', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax2.set_ylabel('Attack Success Rate: ASR', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax1.set_xticks(np.arange(len(poison_ratios)), np.array(poison_ratios)*10)
    show_twin_axs_legends(ax1, ax2)
    plt.tight_layout()
    figs.append(fig)
    
    if save_fig:
        save_figure_multiple_pages(figs, f'{figures_folder}{backdoor_prefix}_{figure_name}.pdf')
    
    return


def hyperparameter_number_entangled_states_figure_defense(dataset_names, results_path_local: str, backdoor_prefix: str='simple', poisoning_ratio: float=0.3, figure_name: str='hyperparameter_n_deal', save_fig: bool=False):
    
    # different backdoor clients (one at a time) with 30% backdoor distribution
    n_states = [3, 5, 10, 30, 50, 100, 300]
    backdoor_types = [f'{backdoor_prefix}_backdoor_{poisoning_ratio}']
    
    defense_types_id = [f'{defense_code[dataset_names[0]]}_(num_entangled_states={rp})' if rp!=300 else defense_code[dataset_names[0]] for rp in n_states]
    
    keys = ['ca', 'pa']
    
    results_arr = load_results_from_settings(
        dataset_names, 
        backdoor_types, 
        defense_types_id, 
        keys=[f'{key}_MR' for key in keys],
        results_path_local=results_path_local
    )
    
    figs = []
    markers = ['o', 'x']; linestyles = [None, 'dashed']
    fig, ax1 = plt.subplots(figsize=(5, 2.5))
    ax2 = ax1.twinx()
    defense_type = defense_code[dataset_names[0]]
    ax1.plot(results_arr[0, 0, :, 0], marker=markers[0], markerfacecolor='none', color='blue', linestyle=linestyles[0], label=f'CA: {nicer_names_for_figures[defense_type]}')
    ax2.plot(results_arr[0, 0, :, 1], marker=markers[1], markerfacecolor='none', color='red', linestyle=linestyles[1], label=f'ASR: {nicer_names_for_figures[defense_type]}')
        
    plt.xticks(np.arange(len(n_states)), n_states)
    ax1.set_xlabel('Number of Entangled States: $n$')
    ax1.set_ylabel('Clean Accuracy: CA', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax2.set_ylabel('Attack Success Rate: ASR', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    # plt.legend(loc='center right')
    show_twin_axs_legends(ax1, ax2)
    plt.tight_layout()
    figs.append(fig)
    
    if save_fig:
        save_figure_multiple_pages(figs, f'{figures_folder}{backdoor_prefix}_{figure_name}.pdf')
    
    return


def hyperparameter_entangled_layer_number_figure_defense(dataset_names, results_path_local: str, backdoor_prefix: str='simple', poisoning_ratio: float=0.3, figure_name: str='hyperparameter_l_deal', save_fig: bool=False):
    
    # different backdoor clients (one at a time) with 30% backdoor distribution
    ent_layer_numbers = [6, 5, 4, 1]
    backdoor_types = [f'{backdoor_prefix}_backdoor_{poisoning_ratio}']
    
    defense_types_id = [f'{defense_code[dataset_names[0]]}_(entangled_layer_numbers={rp})' if rp!=6 else defense_code[dataset_names[0]] for rp in ent_layer_numbers]
    
    keys = ['ca', 'pa']
    
    results_arr = load_results_from_settings(
        dataset_names, 
        backdoor_types, 
        defense_types_id, 
        keys=[f'{key}_MR' for key in keys],
        results_path_local=results_path_local
    )
    defense_type = defense_code[dataset_names[0]]
    
    figs = []
    markers = ['o', 'x']; linestyles = [None, 'dashed']
    fig, ax1 = plt.subplots(figsize=(5, 2.5))
    ax2 = ax1.twinx()
    ax1.plot(results_arr[0, 0, :, 0], marker=markers[0], markerfacecolor='none', color='blue', linestyle=linestyles[0], label=f'CA: {nicer_names_for_figures[defense_type]}')
    ax2.plot(results_arr[0, 0, :, 1], marker=markers[1], markerfacecolor='none', color='red', linestyle=linestyles[1], label=f'ASR: {nicer_names_for_figures[defense_type]}')
    plt.xticks(np.arange(len(ent_layer_numbers)), [-l for l in ent_layer_numbers])
    ax1.set_xlabel('Entangled Layer Number: $l$')
    ax1.set_ylabel('Clean Accuracy: CA', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax2.set_ylabel('Attack Success Rate: ASR', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    # plt.legend(loc='center right')
    show_twin_axs_legends(ax1, ax2)
    plt.tight_layout()
    figs.append(fig)
    
    if save_fig:
        save_figure_multiple_pages(figs, f'{figures_folder}{backdoor_prefix}_{figure_name}.pdf')
    
    return


def hyperparameter_type_of_feature_defense(dataset_names, results_path_local: str, backdoor_prefix: str='simple', poisoning_ratio: float=0.3, figure_name: str='hyperparameter_feature_type_deal', save_fig: bool=False):
    
    nicer_feature_names = {
        'original': 'DEAL-1',
        'entangled': 'DEAL-2',
        'clamping': 'DEAL-3',
        'non_statistical_entangled': 'DEAL-4',
        'original_entangled': '$f_+$, $f_q$',
        'all': 'DEAL'
    }
    
    # different backdoor clients (one at a time) with 30% backdoor distribution
    # features = ['original', 'entangled', 'original_entangled_combo', 'original_entangled', 'original_original_entangled_combo', 'all']
    features = ['original', 'entangled', 'clamping', 'non_statistical_entangled', 'all']
    backdoor_types = [f'{backdoor_prefix}_backdoor_{poisoning_ratio}']
    
    defense_types_id = [f'{defense_code[dataset_names[0]]}_{rp}' if rp!='all' else defense_code[dataset_names[0]] for rp in features]
    
    keys = ['ca', 'pa']
    
    results_arr = load_results_from_settings(
        dataset_names, 
        backdoor_types, 
        defense_types_id, 
        keys=[f'{key}_MR' for key in keys],
        results_path_local=results_path_local
    )
    defense_type = defense_code[dataset_names[0]]
    
    figs = []
    markers = ['o', 'x']; linestyles = [None, 'dashed']
    fig, ax1 = plt.subplots(figsize=(5, 2.5))
    ax2 = ax1.twinx()
    ax1.plot(results_arr[0, 0, :, 0], marker=markers[0], markerfacecolor='none', color='blue', linestyle=linestyles[0], label=f'CA: {nicer_names_for_figures[defense_type]}')
    ax2.plot(results_arr[0, 0, :, 1], marker=markers[1], markerfacecolor='none', color='red', linestyle=linestyles[1], label=f'ASR: {nicer_names_for_figures[defense_type]}')
    plt.xticks(np.arange(len(features)), [nicer_feature_names[f] for f in features])
    ax1.set_xlabel('Feature type in Step 2')
    ax1.set_ylabel('Clean Accuracy: CA', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax2.set_ylabel('Attack Success Rate: ASR', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    # plt.legend(loc='center right')
    show_twin_axs_legends(ax1, ax2)
    plt.tight_layout()
    figs.append(fig)
    
    if save_fig:
        save_figure_multiple_pages(figs, f'{figures_folder}{backdoor_prefix}_{figure_name}.pdf')
    
    return


def hyperparameter_subsetpopulation(dataset_names, results_path_local: str, backdoor_prefix: str='simple', poisoning_ratio: float=0.3, figure_name: str='hyperparameter_dr_deal', save_fig: bool=False):
    
    # different backdoor clients (one at a time) with 30% backdoor distribution
    population = [5, 10, 15, 20, 30, 50]
    backdoor_types = [f'{backdoor_prefix}_backdoor_{poisoning_ratio}']
    
    defense_types_id = [f'{defense_code[dataset_names[0]]}_(num_target_class_samples={rp})' if rp!=20 else defense_code[dataset_names[0]] for rp in population]
    
    keys = ['ca', 'pa']
    
    results_arr = load_results_from_settings(
        dataset_names, 
        backdoor_types, 
        defense_types_id, 
        keys=[f'{key}_MR' for key in keys],
        results_path_local=results_path_local
    )
    defense_type = defense_code[dataset_names[0]]
    
    figs = []
    markers = ['o', 'x']; linestyles = [None, 'dashed']
    fig, ax1 = plt.subplots(figsize=(5, 2.5))
    ax2 = ax1.twinx()
    ax1.plot(results_arr[0, 0, :, 0], marker=markers[0], markerfacecolor='none', color='blue', linestyle=linestyles[0], label=f'CA: {nicer_names_for_figures[defense_type]}')
    ax2.plot(results_arr[0, 0, :, 1], marker=markers[1], markerfacecolor='none', color='red', linestyle=linestyles[1], label=f'ASR: {nicer_names_for_figures[defense_type]}')
    ax1.set_ylabel('Clean Accuracy: CA', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax2.set_ylabel('Attack Success Rate: ASR', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax1.set_xlabel('Reference Dataset Size: $m$')
    plt.xticks(np.arange(len(population)), population)
    show_twin_axs_legends(ax1, ax2)
    plt.tight_layout()
    figs.append(fig)
    
    if save_fig:
        save_figure_multiple_pages(figs, f'{figures_folder}{backdoor_prefix}_{figure_name}.pdf')
    
    return


