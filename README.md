# Solubilization

## Overview

An end-to-end pipeline for designing a soluble analogue of a membrane protein using AF2seq

## Installation

First you clone this repository. Replace [install_folder] with the path where you want to install it.

```bash
git clone https://github.com/alexhilditch/solubilization [install_folder]
```

AF2seq requires a CUDA-compatible NVIDIA graphics card to run. This was tested on CUDA version 12.4 on an H100 graphics card.

Installation can be done through Conda, or an alternative package manager. Note that this script installs PyRosetta, which requires a licence for commercial use.

Then follow the following installation steps to create a Conda environment:

```bash
conda create --name Solubilization python=3.10 -y

conda activate Solubilization

CONDA_OVERRIDE_CUDA="12.4" conda install pip pandas matplotlib numpy"<2.0.0" biopython scipy pdbfixer seaborn libgfortran5 tqdm jupyter ffmpeg pyrosetta fsspec py3dmol chex dm-haiku flax"<0.10.0" dm-tree joblib ml-collections immutabledict optax jaxlib=*=*cuda12* jax cuda-nvcc cudnn -c conda-forge -c nvidia  --channel https://conda.rosettacommons.org -y

pip install git+https://github.com/sokrypton/ColabDesign.git --no-deps

pip install alphafold-colabfold
```

We will also need to download the AF2 weights. Note this requires approx 5.3 GB

```bash
mkdir params
curl -fsSL https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar | tar x -C params
```

## Usage

There is an example submission script run_solubilization.sh provided for reference, created for use with a
SLURM job scheduler. Further example commands for the inputs in `input/` are in `examples/`.

Run the pipeline using the provided SLURM submission script, or directly in the terminal with:

```bash
conda activate Solubilization

python -u solubilization.py --input_pdb 'path/to/input/pdb/1JGJ.pdb' --working_dir '/path/to/output/directory' --params '/path/to/params'
```

Note that the backpropagation step is by far the slowest step in the pipeline. 

A good place to start could be to make 10 backbones, and approximately 50 sequences per backbone with MPNN.

Input arguments:

```bash
--working_dir        - (required) the directory to work in
--input_pdb          - (required) the path to the input pdb file
--params             - (required) the path to ColabDesign AF params
--fix_pos            - the positions to be fixed during design, in input PDB numbering (e.g. '10,12,20-25')
--num_backbones      - the number of backbones to generate by AF2 backpropagation
--nseq               - the number of MPNN generated sequences to sample and predict per backbone
--chain_id           - the chain ID to be designed
--mpnn_temp          - the sampling temperature for MPNN: T=0.0 means taking argmax, T>>1.0 means sampling randomly
--mpnn_model         - the model weights to use for MPNN, the soluble model is selected by default
--backbone_noise     - the level of backbone noise for mpnn
--rmsd_pos           - positions to calculate a specific CA RMSD for, in input PDB numbering
--use_pmt            - use the input structure as a template, masked at the non-fixed positions (partial templates), e.g. --use_pmt True. If not set, AF2 runs without templates
--input_sequences    - a file with one sequence per line, used as starting points during backpropagation
```

## Inputs

The only input is a protein structure in PDB format. You can assign positions to be fixed during design (optional), and positions to calculate a separate RMSD on (optional).

The pipeline writes its outputs to `--working_dir`:

```bash
01_af2_seq_bbs            - AF2seq backpropagation designs (fasta + pdb), scores in 01_backprop_scores.csv
02_bb_repredictions       - AF2 re-predictions of the designed sequences, Amber relaxed
03_sol_mpnn               - soluble ProteinMPNN sequences for each relaxed backbone
04_af2_final_predictions  - final AF2 predictions, scores in 02_final_prediction_scores.csv
```

Each stage is checkpointed, so an interrupted run can be resumed by re-running the same command.

## Scores

Each of the designed sequences is evaluated by Alphafold2 and in PyRosetta creating the following scores:

```bash
plddt               - mean pLDDT confidence score of AF2 complex prediction, normalised to 0-1
top_model_plddt     - pLDDT confidence score of the best AF2 model
pae                 - mean predicted alignment error of the AF2 prediction, in Angstrom
ptm                 - pTM confidence score of AF2 complex prediction, normalised to 0-1
ca_rmsd             - The Ca root mean square deviation between the final AF2 model and the designed chain of the input PDB
rmsd_pos            - The Ca RMSD over the positions given with --rmsd_pos
surf_apolar_frac    - The surface hydrophobicity fraction for the designed protein
```

There is no filtering implimented in the pipeline, and this is up to the user to decide. However, a good place to start would
be to select for models with a high pLDDT (>80) and a low RMSD to the input (ideally, <2 or 3). There are analysis notebooks provided to help guide and compare runs (analysis.ipynb, analysis_run_comparison.ipynb).

## Acknowledgements

Thanks to Casper Goverde and Nicolas Goldbach for help with code generation. In addition, this repository uses code from: 

- Sergey Ovchinnikov's ColabDesign (https://github.com/sokrypton/ColabDesign)
- Martin Pacesa's BindCraft (https://github.com/martinpacesa/BindCraft)
- Justas Dauparas's ProteinMPNN (https://github.com/dauparas/ProteinMPNN)
- PyRosetta (https://github.com/RosettaCommons/PyRosetta.notebooks)