"""
An end-to-end pipeline for designing a soluble analogue of a membrane protein

ARCHIVED VERSION, KEPT FOR REFERENCE ONLY - the side-chain loss in this script does nothing.

The --sidechain_loss_pos positions are passed to af_model.prep_inputs(use_sidechains=True, pos=...)
of a ColabDesign 'fixbb' model. Only the 'partial' protocol implements side-chain losses: the fixbb
protocol silently ignores these arguments, so no side-chain loss is ever computed. The only effect
of --sidechain_loss_pos is a different set of loss weights (see below) and the extra
'sidechain_loss_pos_ca_rmsd' column in the final scores.

A working implementation of the side-chain loss is in ../working_implementation.

The script has been updated only so that it runs with the current shared utils/ of the repository;
the design logic is unchanged. Run it from the repository root (see run_original_sc_loss.sh).
"""

# general imports
import sys
import argparse
import os
import numpy as np
import glob
import csv
import copy
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# the shared utils/ live in the repository root, two levels up (sidechain_loss/original_script/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

#imports for protein design
from utils.common import (make_directory, initialise_checkpoint_file, initialise_csv_file, write_to_csv,
                          update_checkpoint_file, read_sequence_file, read_fasta, read_checkpoint,
                          str2bool, parse_positions, positions_to_string)
from utils.biopdb_utils import align_pdbs
from utils.colabdesign_utils import (full_dgram_loss, get_best_seq, rank_and_write_pdb, relax_me, pdb_pos_to_af_idx,
                                     get_chain_residue_numbers, write_best_backprop_pdb)
from utils.pyrosetta_utils import get_surface_apolar_fraction

import pyrosetta
from colabdesign import mk_af_model
from colabdesign.mpnn import mk_mpnn_model

# ===============================
# PARSING ARGUMENTS
# ===============================

parser = argparse.ArgumentParser()

MPNN_MODELS = ['v_48_002', 'v_48_010', 'v_48_020', 'v_48_030']

parser.add_argument("--working_dir", type=str, required=True, help="the directory to work in")
parser.add_argument("--input_pdb", type=str, required=True, help='path to the input pdb file')
parser.add_argument("--fix_pos", type=str, default='', help='the fixed positions to be parsed in')
parser.add_argument("--sidechain_loss_pos", type=str, default='', help='the positions to apply sidechain loss on')
parser.add_argument("--rmsd_pos", type=str, default='', help='specific positions to calculate RMSD on')
parser.add_argument('--params', type=str, required=True, help="Path to ColabDesign AF params")
parser.add_argument('--chain_id', type=str, default='A', help='the chain ID to be designed')
parser.add_argument('--num_backbones', type=int, default=2, help='the number of backbones to hallucinate')
parser.add_argument("--mpnn_temp", type=float, default=0.1, help='temperature for the mpnn model (default=0.1)')
parser.add_argument("--nseq", type=int, default=5, help='number of sequences to predict using ProteinMPNN')
parser.add_argument("--mpnn_model", choices=MPNN_MODELS, default='v_48_030', help='model weights to use for ProteinMPNN')
parser.add_argument('--backbone_noise', type=float, default=0.01, help='The variance of random noise to add to the input atomic coordinates (default=0.0)')
parser.add_argument('--input_sequences', type=str, default='', help='a file with one sequence per line to use as starting points for backpropagation')
parser.add_argument('--use_pmt', type=str2bool, nargs='?', const=True, default=False,
                    help='mask the template at the designed (non-fixed) positions (partial templates)')

args = parser.parse_args(sys.argv[1:])

# =============================
# MAIN FUNCTION
# =============================

def main(args):
    """
    Main function of the script
    """
    ####################################################
    # Begin running the AF2-seq back propogation process
    ####################################################

    print(f'\n==========Starting AF2seq backpropogation for {args.num_backbones} designs==========\n')

    # set up the directories for all the elements of this script
    af2_seq_dir = os.path.join(args.working_dir, '01_af2_seq_bbs')
    af2_bb_repredictions_dir = os.path.join(args.working_dir, '02_bb_repredictions')
    mpnn_dir = os.path.join(args.working_dir, '03_sol_mpnn')
    af2_final_predictions_dir = os.path.join(args.working_dir, '04_af2_final_predictions')
    
    make_directory(args.working_dir)
    make_directory(af2_seq_dir)
    make_directory(af2_bb_repredictions_dir)
    make_directory(mpnn_dir)
    make_directory(af2_final_predictions_dir)

    # set up a csv file to save the scores from af2seq and the forward prediction
    columns = ['ID', 'sequence', 'af2_seq_plddt', 'af2_seq_rmsd']

    #setting up a csv file for the scores
    log_csv = os.path.join(args.working_dir, '01_backprop_scores.csv')
    initialise_csv_file(log_csv, columns=columns)

    #set up a checkpoint file
    checkpoint_file = os.path.join(args.working_dir, '01_backprop_checkpoint.txt')
    initialise_checkpoint_file(checkpoint_file)
    
    #check the fixed positions
    if len(args.fix_pos) != 0:
        print(f'Fixing positions: {args.fix_pos}')
    else:
        print(f'Fixing positions: no fixed positions - full re-design')

    # the residues ColabDesign models from the input chain, in input-PDB numbering
    residue_numbers = get_chain_residue_numbers(args.input_pdb, args.chain_id)
    fix_pos_list = parse_positions(args.fix_pos)
    design_pos_list = [x for x in residue_numbers if x not in fix_pos_list]

    # predicted PDBs: chain A, renumbered from 1 (re-predictions keep gaps, final predictions are contiguous)
    to_renumbered = lambda r: r - residue_numbers[0] + 1
    to_sequential = lambda r: residue_numbers.index(r) + 1

    #compile the model - now we decide if we use the sidechain loss or not

    if len(args.sidechain_loss_pos) == 0:
        use_sidechain_loss = False
        print(f'Not using sidechain loss')
        
    else:
        use_sidechain_loss = True
        print(f'Applying sidechain loss to positions: {args.sidechain_loss_pos}')

    if len(args.rmsd_pos) == 0:
        use_rmsd_pos = False
    else:
        use_rmsd_pos = True

    af_model = mk_af_model(protocol='fixbb',
                use_templates=True,
                data_dir=args.params,
                loss_callback=full_dgram_loss)
        
    #read the input sequence file if there:
    if args.input_sequences:
        input_sequences = read_sequence_file(args.input_sequences)

    #begin backpropogation
    for i in range(args.num_backbones):

        if f'traj_{i}_seq' in read_checkpoint(checkpoint_file):
            print(f'Trajectory {i} already done, skipping')
            continue
        else:
            print(f'\nBeginning design {i}\n')

        if use_sidechain_loss:
            #prep the inputs
            af_model.prep_inputs(pdb_filename=args.input_pdb,
                                chain=args.chain_id,
                                fix_pos=args.fix_pos,
                                use_sidechains=True,
                                pos = args.sidechain_loss_pos)
            
            #set the loss weights
            af_model.opt["weights"]["dgram_cce"] = 0.5
            af_model.opt["weights"]["full_dgram_loss"] = 0.5
            af_model.opt["weights"]["plddt"] = 1.0

        else:
            #prep the inputs
            af_model.prep_inputs(pdb_filename=args.input_pdb,
                                chain=args.chain_id,
                                fix_pos=args.fix_pos)
               
            af_model.opt["weights"]["dgram_cce"] = 0.5
            af_model.opt["weights"]["full_dgram_loss"] = 1.0

        # make a copy for the full template loss
        af_model._inputs['batch_2'] = copy.deepcopy(af_model._inputs['batch'])

        if args.use_pmt == True:
            print(f'Using partial templates')
            # Mask design positions from template
            design_idx = pdb_pos_to_af_idx(af_model, design_pos_list, args.chain_id)
            for j in design_idx:
                af_model._inputs['batch']['all_atom_mask'][j,:] = np.zeros_like(af_model._inputs['batch']['all_atom_mask'][j,:])

        #initialise the starting sequence - gumbel initialises with a random sequence

        if not args.input_sequences:

            af_model.set_seq(mode='gumbel',
                            rm_aa="C")
            
            print(f'\nInitialising with random sequence\n')
            
        else:
            starting_seq = input_sequences[i%len(input_sequences)]

            af_model.set_seq(starting_seq,
                            rm_aa="C")
            
            print(f'Initialising with sequence {starting_seq}')

        af_model.design_3stage(300,200,10)

        af_model.design_semigreedy(50, tries=50, models=[0,1], num_models=2)
        
        #collecting the scores of the best design
        best_d = af_model._tmp['best']['aux']
        best_seq = get_best_seq(best_d)[0]

        #writing a fasta file with the sequence of the best design to be later used for forward prediction
        with open(f"{af2_seq_dir}/traj_{i}.fasta","w") as fasta:
            line = f'>traj_{i}\n{best_seq}'
            fasta.write(line)
            fasta.close()
            
        #saving the pdb file of the best design
        write_best_backprop_pdb(af_model,
                                name=f'{af2_seq_dir}/traj_{i}')
        
        #collecting the scores of the best design into a dictionary
        scores = {'ID': f'traj_{i}',
                  'sequence': best_seq,
                  'af2_seq_plddt': np.mean(best_d['plddt']),
                  'af2_seq_rmsd': best_d['losses']['rmsd']
                    }
        
        write_to_csv(log_csv, columns, scores)
        update_checkpoint_file(checkpoint_file, f'traj_{i}_seq')

    print(f'\n==================Completed AF2seq back-propogation for {args.num_backbones} designs=================\n')
    
    ############################################################
    # Begin re-predicting the sequences with an AF2 forward pass
    ############################################################

    print(f'\n==========================Repredicting sequences with AF2=========================\n')

    #collecting the fasta files output from af2seq backprop
    sequences_to_predict = sorted(glob.glob(f'{af2_seq_dir}/*.fasta'))
    num_sequences_to_predict = len(sequences_to_predict)

    print(f'Found {num_sequences_to_predict} sequences for forward prediction')

    #setting up the af2 forward prediction with fixbb
    af_model = mk_af_model(protocol='fixbb',
                        use_templates=True,
                        data_dir=args.params)

    #iterating through the files
    for file in sequences_to_predict:
        for seq_name, sequence in read_fasta(file):

            if os.path.isfile(f'{af2_bb_repredictions_dir}/{seq_name}_relaxed.pdb'):
                print(f'{seq_name} already repredicted, skipping')
                continue

            print(f'\nRunning sequence: {seq_name}\n')

            #prep the inputs
            if use_sidechain_loss:
                af_model.prep_inputs(pdb_filename=args.input_pdb,
                                    chain=args.chain_id,
                                    use_sidechains=True,
                                    pos = args.sidechain_loss_pos)

            else:
                af_model.prep_inputs(pdb_filename=args.input_pdb,
                                    chain=args.chain_id)

            if args.use_pmt == True:
                design_idx = pdb_pos_to_af_idx(af_model, design_pos_list, args.chain_id)
                for j in design_idx:
                    af_model._inputs['batch']['all_atom_mask'][j,:] = np.zeros_like(af_model._inputs['batch']['all_atom_mask'][j,:])
        
            af_model.set_seq(sequence)
            af_model.predict(num_recycles=3)

            pdbs, rank = rank_and_write_pdb(af_model,
                                            name=f'{af2_bb_repredictions_dir}/{seq_name}')
            
            #relaxing the predicted structure
            print('Relaxing...')
            for pdb in pdbs:
                pdb_out = f'{af2_bb_repredictions_dir}/{seq_name}_relaxed.pdb'
                relax_me(pdb, pdb_out)
                os.remove(pdb) # delete unrelaxed pdb file

    print(f'\n=====================Completed AF2 re-prediction for {num_sequences_to_predict} sequences=====================\n')

    #collecting the pdb files output from forward af2 prediction
    files=sorted(glob.glob(f'{af2_bb_repredictions_dir}/*_relaxed.pdb'))

    num_pdb_files=len(files)

    ############################################################
    # Begin re-designing the sequences with soluble protein MPNN
    ############################################################

    print(f'\n===================Beginning soluble ProteinMPNN sequence re-design==================\n')

    print(f"{num_pdb_files} PDB files identified")
    print(f'Reference PDB: {args.input_pdb}')

    print(f'ProteinMPNN model: {args.mpnn_model}')
    print(f'ProteinMPNN weights: soluble')
    print(f'ProteinMPNN temperature: {args.mpnn_temp}')
    print(f'ProteinMPNN backbone noise: {args.backbone_noise}')
    print(f'ProteinMPNN number of sequences: {args.nseq}\n')

    #compiling the mpnn model
    mpnn_model = mk_mpnn_model(args.mpnn_model,
                                backbone_noise=args.backbone_noise,
                                weights='soluble')
    
    #iterating through the files
    for fn in files:
        fname_no_extension = os.path.basename(fn).replace('.pdb','')
        if os.path.isfile(f"{mpnn_dir}/{fname_no_extension}_mpnn.fasta"):
            print(f'{fname_no_extension} already redesigned, skipping')
            continue
        print(f"Opening file: {fname_no_extension}")
        
        # Prepping inputs for MPNN and running the designs      
        # the re-predicted PDBs are chain A, renumbered from 1: translate fix_pos to that numbering
        mpnn_model.prep_inputs(pdb_filename=fn,
                               chain='A',
                               fix_pos=positions_to_string(to_renumbered(x) for x in fix_pos_list) or None,
                               rm_aa = "C")
        
        print(f'Generating {args.nseq} sequences\n')
        out=mpnn_model.sample(num=args.nseq,
                              temperature=args.mpnn_temp)
        
        # Writing fasta files for each mpnn output

        with open(f"{mpnn_dir}/{fname_no_extension}_mpnn.fasta","w") as fasta:
            for n in range(args.nseq):
                line = f'>{fname_no_extension}_mpnn_{n}\n{out["seq"][n]}\n'
                fasta.write(line)
        fasta.close()
 
    print(f'\n===================Soluble ProteinMPNN sequence design complete==================\n')

    ##############################################################
    # Begin the final re-prediction of the MPNN sequences with AF2
    ##############################################################

    print(f'\n===================Beginning final AF2 forward prediction==================\n')

    files=sorted(glob.glob(f'{mpnn_dir}/*.fasta'))

    # set up the csv file to save the final scores from af2seq
    columns = ['ID', 'sequence', 'path', 'plddt', 'top_model_plddt', 'pae', 'ptm', 'ca_rmsd', 'sidechain_loss_pos_ca_rmsd', 'rmsd_pos', 'surf_apolar_frac']
    
    #setting up a csv file for the scores
    log_csv = os.path.join(args.working_dir, '02_final_prediction_scores.csv')
    initialise_csv_file(log_csv, columns=columns)

    #set up a checkpoint file
    checkpoint_file = os.path.join(args.working_dir, '02_forward_prediction_checkpoint.txt')
    initialise_checkpoint_file(checkpoint_file)
    completed = read_checkpoint(checkpoint_file)

    # residue lists to align the final predictions (chain A, numbered 1..L) onto the input chain
    to_ref = lambda positions: [f'{args.chain_id}{x}' for x in positions]
    to_sample = lambda positions: [f'A{to_sequential(x)}' for x in positions]

    #initialise the model
    #af_model = mk_af_model(protocol='fixbb',
    #                    use_templates=False,
    #                    initial_guess=False,
    #                    use_initial_atom_pos=False,
    #                    data_dir=args.params
    #                    )
    
    af_model = mk_af_model(protocol='hallucination',
                                use_templates=False,
                                data_dir=args.params
                                )

    #beginning to iterate through the fasta files output by proteinmpnn
    for file in files:
        for seq_name, sequence in read_fasta(file):

            if f'{seq_name}_seq' in completed:
                print(f'{seq_name} already predicted, skipping')
                continue

            print(f'Predicting: {seq_name}')
            print(f'Sequence: {sequence}\n')

            af_model.prep_inputs(length=len(sequence))
            
            #af_model.prep_inputs(pdb_filename=args.input_pdb,
            #                    chain=args.chain_id
            #                    )

            #af_model.set_seq(sequence)
            
            af_model.predict(seq=sequence, 
                            num_recycles=3,
                            models=[0, 1, 2, 3, 4],
                            num_models=5)

            #saving the final output from proteinmpnn
            pdbs, rank = rank_and_write_pdb(af_model,
                                            write_all=False,
                                            renum_pdb=True,
                                            name=f'{af2_final_predictions_dir}/{seq_name}')
            
            # collecting scores from AF2 prediction
            af_score = af_model.aux["log"]

            plddt = af_score["plddt"]
            pae = 31.0 * af_score["pae"]
            ptm = af_score["ptm"]
            top_model_plddt = np.mean(af_model.aux['all']['plddt'], -1)[rank]

            #doing a final rmsd measurement of the predicted structure to the reference either with the complete structure, or ref atoms
            full_structure_ca_rmsd = align_pdbs(ref_model=args.input_pdb, sample_model=pdbs[0], residues=to_sample(residue_numbers), ref_residues=to_ref(residue_numbers), mode='ca')

            if use_sidechain_loss:
                sidechain_loss_pos_list = parse_positions(args.sidechain_loss_pos)
                sidechain_loss_pos_ca_rmsd = align_pdbs(ref_model=args.input_pdb, sample_model=pdbs[0], residues=to_sample(sidechain_loss_pos_list), ref_residues=to_ref(sidechain_loss_pos_list), mode='ca')
            else: sidechain_loss_pos_ca_rmsd = 'NaN'

            if use_rmsd_pos:
                rmsd_pos_list = parse_positions(args.rmsd_pos)
                rmsd_pos_rmsd = align_pdbs(ref_model=args.input_pdb, sample_model=pdbs[0], residues=to_sample(rmsd_pos_list), ref_residues=to_ref(rmsd_pos_list), mode='ca')
            else: rmsd_pos_rmsd = 'NaN'

            #calculating fraction apolar residues using pyrosetta
            pose = pyrosetta.pose_from_pdb(pdbs[0])

            frac_apolar = get_surface_apolar_fraction(pose)

            # create score dict
            final_scores = {'ID': seq_name,
                        'sequence': sequence,
                        'path': pdbs[0],
                        'plddt': round(float(plddt), 4),
                        'top_model_plddt': round(float(top_model_plddt), 4),
                        'pae': round(float(pae), 4),
                        'ptm': round(float(ptm), 4),
                        'ca_rmsd': full_structure_ca_rmsd,
                        'sidechain_loss_pos_ca_rmsd' : sidechain_loss_pos_ca_rmsd,
                        'rmsd_pos' : rmsd_pos_rmsd,
                        'surf_apolar_frac': frac_apolar
                        }
            
            write_to_csv(log_csv, columns, final_scores)
            update_checkpoint_file(checkpoint_file, f'{seq_name}_seq')

    print(f'\n==============Final AF2 predictions on soluble sequences complete==============\n')

    print(f'\n=========================Script completed successfully=========================\n')

# =============================
# RUN THE SCRIPT
# =============================
if __name__ == '__main__':
    pyrosetta.init("-beta_nov16 -mute all")
    main(args)
