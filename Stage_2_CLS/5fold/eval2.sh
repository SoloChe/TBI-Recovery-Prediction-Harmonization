#!/bin/bash

#SBATCH -N 1            # number of nodes
#SBATCH -c 5           # number of cores
#SBATCH --mem=16G        # amount of memory
#SBATCH -G a100:1      # GPU
#SBATCH -t 0-02:00:00   # time in d-hh-mm-ss
#SBATCH -p general      # partition
#SBATCH -q public       # QOS
#SBATCH -o mri_classification/scripts/sbatch/sbatch_logs/output/slurm.%j.out # file to save job's STDOUT (%j = JobId)
#SBATCH -e mri_classification/scripts/sbatch/sbatch_logs/error/slurm.%j.err # file to save job's STDERR (%j = JobId)
#SBATCH --export=NONE   # Purge the job-submitting shell environment

module purge
module load mamba/latest
source activate torch_base


# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-2
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-3
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-4
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-5
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-6
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-2
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-3
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-4
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-5
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-6

# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-4 --wdecay=1e-2
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-4 --wdecay=1e-3
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-4 --wdecay=1e-4
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-4 --wdecay=1e-5
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-4 --wdecay=1e-6
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-5 --wdecay=1e-2
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-5 --wdecay=1e-3
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-5 --wdecay=1e-4
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-5 --wdecay=1e-5
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-5 --wdecay=1e-6

~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-2
~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-3
~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-4
~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-5
~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-6
~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-2
~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-3
~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-4
~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-5
~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-6


# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-2
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-3
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-4
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-5
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-6
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-2
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-3
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-4
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-5
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-6

# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-4 --wdecay=1e-2
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-4 --wdecay=1e-3
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-4 --wdecay=1e-4
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-4 --wdecay=1e-5
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-4 --wdecay=1e-6
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-5 --wdecay=1e-2
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-5 --wdecay=1e-3
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-5 --wdecay=1e-4
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-5 --wdecay=1e-5
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Real' --mr_type='Fake' --opt='Adam' --lr=1e-5 --wdecay=1e-6

# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-2
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-3
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-4
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-5
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-4 --wdecay=1e-6
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-2
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-3
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-4
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-5
# ~/.conda/envs/torch_base/bin/python bi_5fold_ensemble_eval.py --ct_type='Fake' --mr_type='Real' --opt='Adam' --lr=1e-5 --wdecay=1e-6