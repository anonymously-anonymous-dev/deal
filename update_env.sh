#!/usr/bin/env bash

conda activate deal_env
conda env export | grep -v "^prefix: " > deal_env.yml
