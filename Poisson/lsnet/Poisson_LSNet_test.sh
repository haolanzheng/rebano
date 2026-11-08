#!/bin/bash

#SBATCH -t 00:10:00
#SBATCH -J "Poisson_LSNet_test"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu-highvram
#SBATCH --gpus=a100:1
#SBATCH --mem=8G
#SBATCH --chdir=/home/hzheng1_umassd_edu/Documents/unity-projects/ReBaNO/Poisson/lsnet
#SBATCH --output=/home/hzheng1_umassd_edu/Documents/unity-projects/ReBaNO/Poisson/lsnet/logs/Poisson_LSNet_test.%J.out
#SBATCH --error=/home/hzheng1_umassd_edu/Documents/unity-projects/ReBaNO/Poisson/lsnet/logs/Poisson_LSNet_test.%J.err

set -e

module load conda/latest
conda activate myNN
python -u evalLSNet.py
