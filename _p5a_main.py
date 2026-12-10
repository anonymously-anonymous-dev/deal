from p5_deal.config import visible_gpu
import os
os.environ['CUDA_VISIBLE_DEVICES'] = visible_gpu
default_n_threads = 1
os.environ['OPENBLAS_NUM_THREADS'] = f"{default_n_threads}"
os.environ['MKL_NUM_THREADS'] = f"{default_n_threads}"
os.environ['OMP_NUM_THREADS'] = f"{default_n_threads}"

import argparse


from p5_deal.scripts.train_poisoned_multi import main as main_train
from p5_deal.scripts.evaluation_multi import main as main_evaluation
from p5_deal.scripts.results import main as main_results




if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(description='DEAL')
    parser.add_argument('--train', action='store_true', default=False, help='Trains new models if not found in the directory.')
    parser.add_argument('--evaluate', action='store_true', default=False, help='Evaluates all the defenses in the config.')
    parser.add_argument('--threat_model', type=str, default='DC', choices=['DC', 'MR', 'MF', 'DCMR', 'all'], help='The threat model to use.')
    parser.add_argument('--results', action='store_true', default=False, help='Prints tables in the terminal in latex format and saves results figures.')
    all_arguments = parser.parse_args()
    
    
    if all_arguments.train:
        threat_models = ['DC', 'MR'] if all_arguments.threat_model not in ['DC', 'MR'] else [all_arguments.threat_model]
        main_train(threat_models=threat_models)
    
    if all_arguments.evaluate:
        threat_models = ['DC', 'MR', 'MF'] if all_arguments.threat_model=='all' else [all_arguments.threat_model]
        threat_models = ['DC', 'MR'] if all_arguments.threat_model=='DCMR' else threat_models
        [main_evaluation(scenario=threat_model) for threat_model in threat_models]
        # main_evaluation(scenario='DC')
        # main_evaluation(scenario='MR')
        # main_evaluation(scenario='MF')
    
    if all_arguments.results:
        threat_models = ['DC', 'MR', 'MF'] if all_arguments.threat_model=='all' else [all_arguments.threat_model]
        threat_models = ['DC', 'MR'] if all_arguments.threat_model=='DCMR' else threat_models
        [main_results(scenario=threat_model) for threat_model in threat_models]
    
    print()
    
    