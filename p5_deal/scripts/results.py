from ..config import results_path

from ..visual_utils.make_tables import comparison_with_sota_dc, comparison_with_sota_mr, comparison_with_sota_mf



def generate_sota_analysis_tables_dc():
    
    identifier_string = 'DC'
    fn_to_call = comparison_with_sota_dc
    
    print('\n\n\\multirow{10}{*}{\\rotatebox[origin=c]{90}{MNIST}}')
    print(fn_to_call('mnist', results_path))
    
    print('\n\n\\multirow{11}{*}{\\rotatebox[origin=c]{90}{CIFAR-10}}')
    print(fn_to_call('cifar10', results_path))
    
    print('\n\n\\multirow{11}{*}{\\rotatebox[origin=c]{90}{CIFAR-10 ConvNeXT}}')
    print(fn_to_call('cifar10_convnext', results_path))
    
    print('\n\n\\multirow{11}{*}{\\rotatebox[origin=c]{90}{CIFAR-100}}')
    print(fn_to_call('cifar100', results_path))
    
    print('\n\n\\multirow{11}{*}{\\rotatebox[origin=c]{90}{CIFAR-100 ConvNeXT}}')
    print(fn_to_call('cifar100_convnext', results_path))
    
    print('\n\n\\multirow{8}{*}{\\rotatebox[origin=c]{90}{ImageNet-30 ViT}}')
    print(fn_to_call('kaggle_imagenet30_vit_b_16', results_path))
    
    return


def generate_sota_analysis_tables_mr():
    
    identifier_string = 'MR'
    fn_to_call = comparison_with_sota_mr
    
    print('\n\n\\multirow{10}{*}{\\rotatebox[origin=c]{90}{MNIST}}')
    print(fn_to_call('mnist', results_path))
    
    print('\n\n\\multirow{11}{*}{\\rotatebox[origin=c]{90}{CIFAR-10}}')
    print(fn_to_call('cifar10', results_path))
    
    print('\n\n\\multirow{11}{*}{\\rotatebox[origin=c]{90}{CIFAR-10 ConvNeXT}}')
    print(fn_to_call('cifar10_convnext', results_path))
    
    print('\n\n\\multirow{11}{*}{\\rotatebox[origin=c]{90}{CIFAR-100}}')
    print(fn_to_call('cifar100', results_path))
    
    print('\n\n\\multirow{11}{*}{\\rotatebox[origin=c]{90}{CIFAR-100 ConvNeXT}}')
    print(fn_to_call('cifar100_convnext', results_path))
    
    print('\n\n\\multirow{8}{*}{\\rotatebox[origin=c]{90}{ImageNet-30 ViT}}')
    print(fn_to_call('kaggle_imagenet30_vit_b_16', results_path))
    
    # print(f'\n\Tiny Imagenet {identifier_string}:')
    # print(fn_to_call('tiny_imagenet', results_path))
    
    return


def generate_sota_analysis_tables_mf():
    
    identifier_string = 'MF'
    fn_to_call = comparison_with_sota_mf
    
    print('\n\n\\multirow{11}{*}{\\rotatebox[origin=c]{90}{MNIST}}')
    print(fn_to_call('cifar10_mnist', results_path))
    
    print('\n\n\\multirow{11}{*}{\\rotatebox[origin=c]{90}{CIFAR-10}}')
    print(fn_to_call('cifar100_cifar10', results_path))
    
    print('\n\n\\multirow{11}{*}{\\rotatebox[origin=c]{90}{CIFAR-100}}')
    print(fn_to_call('tiny_imagenet_cifar100', results_path))
    
    # print(f'\n\nResults TinyImagenet {identifier_string}:')
    # print(fn_to_call('imagenet_tiny_imagenet', results_path))
    
    return


def main(scenario: str='DC'):
    
    if scenario == 'DC':
        print('\n\n\nResults for the DC: Data collection scenario.')
        generate_sota_analysis_tables_dc()
    
    elif scenario == 'MR':
        print('\n\n\nResults for the MR: Model reuse scenario.')
        generate_sota_analysis_tables_mr()
    
    elif scenario == 'MF':
        print('\n\n\nResults for the MF: Model finetune scenario.')
        generate_sota_analysis_tables_mf()
    
    return

