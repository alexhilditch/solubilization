#!/bin/bash
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 8
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --mem 32gb
#SBATCH --time 48:00:00
#SBATCH --output=solubilize_sc_loss_%A.log

# Design with the (working) side-chain loss on the RMSD positions. Submit from the repository root:
#   sbatch sidechain_loss/working_implementation/run_solubilization_sc_loss.sh
#
# --sc_loss_pos must be a subset of --fix_pos ('fix_pos' = all fixed positions); leave it out
# to run without the loss. --sc_eval_pos sets the positions whose side-chain RMSD is reported,
# so runs with and without the loss can be compared. Weight 0.1 (the default) stops the
# designs from folding; 0.01 is shown here.

CONDA_BASE=$(conda info --base)
source ${CONDA_BASE}/bin/activate ${CONDA_BASE}/envs/Solubilization

python -u sidechain_loss/working_implementation/solubilization_sc_loss.py \
        --params path/to/params \
        --working_dir ./output_sc_loss \
        --input_pdb ./input/1gzm_parsed.pdb \
        --num_backbones 10 \
        --nseq 50 \
        --fix_pos '72,76,110,113,114,117,118,121,122,125,134,135,136,138,139,178,179,180,181,182,183,184,186,187,188,189,191,192,207,208,211,212,246,247,250,253,261,265,268,269,272,292,293,295,296,310,312' \
        --rmsd_pos '113,114,117,118,121,122,125,181,186,187,188,189,191,207,208,211,212,261,265,268,269,292,293,295,296' \
        --sc_loss_pos '113,114,117,118,121,122,125,181,186,187,188,189,191,207,208,211,212,261,265,268,269,292,293,295,296' \
        --sc_eval_pos '113,114,117,118,121,122,125,181,186,187,188,189,191,207,208,211,212,261,265,268,269,292,293,295,296' \
        --sc_rmsd_weight 0.01 \
        --sc_fape_weight 0.01
