#!/bin/bash

#SBATCH -t 1:00:00
#SBATCH -J "Poisson_LSNet"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu-highvram
#SBATCH --gpus=a100:1
#SBATCH --mem=8G
#SBATCH --chdir=/home/hzheng1_umassd_edu/Documents/unity-projects/ReBaNO/Poisson/lsnet
#SBATCH --output=/home/hzheng1_umassd_edu/Documents/unity-projects/ReBaNO/Poisson/lsnet/logs/Poisson_LSNet.%J.out
#SBATCH --error=/home/hzheng1_umassd_edu/Documents/unity-projects/ReBaNO/Poisson/lsnet/logs/Poisson_LSNet.%J.err

set -e

module load conda/latest
conda activate myNN
python -u learnLSNet.py
python -u evalLSNet.py
