#!/usr/bin/env bash

conda create -n deal_env python=3.12
conda activate deal_env
conda env update --name deal_env --file deal_env.yml
conda deactivate
conda activate deal_env
