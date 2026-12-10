# DEAL
**DEAL: Detecting Backdoor Attacks Post-training by Entangling Activations in the Latent Space of the Classifier**

## Necessary Instructions

Please note that the code is able to execute in multiprocessing mode, where the total number of processes can be controlled by changing the ```shots_at_a_time``` variable in the ```p5_deal/config.py``` file.


## Setting up your enviornment
1. Download and install miniconda
```
source install_conda.sh
```

2. After restaring the shell, create a conda environment using deal_env.yml and install all dependencies:
```
source install_deal_env.sh
```

## Running the code
1. Use p5_deal/config.py to set your experiment configurations. All standard configurations are already there (you might need to enable them by uncommenting them in the list named `experimental_setups`).

2. To train your models from scratch, use (this generates a unique name for each model depending on the configuration hyperparameters in `p5_deal/experimental_setups/configurations/model_config.py`.):
```
python _p5a_main.py --train
```

4. Once the models are trained, evaluate and compile results for different threat models:
```
python _p5a_main.py --evaluate --threat_model DC
python _p5a_main.py --evaluate --threat_model MR
python _p5a_main.py --evaluate --threat_model MF
```

5. Once the results are compiled, print results tables (latex format) in the terminal using:
```
python _p5a_main.py --results --threat_model DC
python _p5a_main.py --results --threat_model MR
python _p5a_main.py --results --threat_model MF
```

6. Step 5 will print all the results for SOTA analysis (we will shortly update the code to also save the hyperparameter figures).

## Cite as
```
Blinded
```

