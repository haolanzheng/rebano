#!/bin/bash

#SBATCH -t 2:00:00
#SBATCH -J "Darcy_LSNet"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu-highvram
#SBATCH --gpus=a100:1
#SBATCH --mem=16G
#SBATCH --chdir=/home/hzheng1_umassd_edu/Documents/unity-projects/ReBaNO/Darcy/lsnet
#SBATCH --output=/home/hzheng1_umassd_edu/Documents/unity-projects/ReBaNO/Darcy/lsnet/logs/Darcy_LSNet.%J.out
#SBATCH --error=/home/hzheng1_umassd_edu/Documents/unity-projects/ReBaNO/Darcy/lsnet/logs/Darcy_LSNet.%J.err

set -e

module load conda/latest
conda activate myNN
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

python -u learnLSNet.py
python -u evalLSNet.py
