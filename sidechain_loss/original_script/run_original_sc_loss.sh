#!/bin/bash
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 8
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --mem 32gb
#SBATCH --time 48:00:00
#SBATCH --output=solubilize_original_sc_loss_%A.log

# Archived script, kept for reference: --sidechain_loss_pos has no effect on the design
# (see the docstring of solubilization_archive_sc_loss.py). Submit from the repository root:
#   sbatch sidechain_loss/original_script/run_original_sc_loss.sh

CONDA_BASE=$(conda info --base)
source ${CONDA_BASE}/bin/activate ${CONDA_BASE}/envs/Solubilization

python -u sidechain_loss/original_script/solubilization_archive_sc_loss.py \
        --params path/to/params \
        --working_dir ./output_original_sc_loss \
        --input_pdb ./input/1gzm_parsed.pdb \
        --num_backbones 10 \
        --nseq 50 \
        --fix_pos '72,76,110,113,114,117,118,121,122,125,134,135,136,138,139,178,179,180,181,182,183,184,186,187,188,189,191,192,207,208,211,212,246,247,250,253,261,265,268,269,272,292,293,295,296,310,312' \
        --sidechain_loss_pos '113,114,117,118,121,122,125,181,186,187,188,189,191,207,208,211,212,261,265,268,269,292,293,295,296' \
        --rmsd_pos '113,114,117,118,121,122,125,181,186,187,188,189,191,207,208,211,212,261,265,268,269,292,293,295,296'
