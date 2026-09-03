#!/bin/bash
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 8
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --mem 32gb
#SBATCH --time 48:00:00
#SBATCH --output=solubilize_%A.log
CONDA_BASE=$(conda info --base)
source ${CONDA_BASE}/bin/activate ${CONDA_BASE}/envs/Solubilization

python -u solubilization.py \
        --params /work/lpdi/users/hilditch/software/params \
        --working_dir ./output_pmt_sc_loss_input_seq \
        --input_pdb ./input/1gzm_parsed.pdb \
        --num_backbones 10 \
        --nseq 50 \
        --fix_pos '72,76,110,113,114,117,118,121,122,125,134,135,136,138,139,178,179,180,181,182,183,184,186,187,188,189,191,192,207,208,212,246,247,250,253,261,265,268,269,272,292,293,295,296,310,312' \
        --use_pmt True \
        --sidechain_loss_pos '113,114,117,118,121,122,125,181,186,187,188,189,191,207,208,211,212,261,265,268,269,292,293,295,296' \
        --input_sequences ./input/input_sequences.txt
