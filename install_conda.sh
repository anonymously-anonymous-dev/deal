#!/usr/bin/env bash

echo "Downloading miniconda to setup environments"
mkdir -p ~/miniconda3
if [ "$1" -eq "mac"]; then
    curl https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh -o ~/miniconda3/miniconda.sh
else
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
fi
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm -rf ~/miniconda3/miniconda.sh

# if ["$1" -eq "mac"]; then
#     echo "Miniconda downloaded"
# else
echo "Miniconda downloaded"
~/miniconda3/bin/conda init bash
~/miniconda3/bin/conda init zsh
bash Miniconda3-latest-Linux-x86_64.sh -b -p "$HOME/miniconda"
echo "You need to reboot the shell after installation in order to use conda."
# fi

source "$HOME/miniconda/bin/activate"
# if ["$1" -eq "mac"]; then
conda init --all
# else
    # conda init
conda list
conda info --envs
conda update -n base -c defaults conda
