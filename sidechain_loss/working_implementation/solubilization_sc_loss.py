"""
An end-to-end pipeline for designing a soluble analogue of a membrane protein
- variant of ../../solubilization.py with an optional side-chain loss during AF2seq backprop.

NOT part of the design method used in the manuscript: in benchmarks this loss did not improve
design quality (see README.md and analysis_sc_loss_benchmark.ipynb in this folder).

Side-chain loss (--sc_loss_pos): sc_rmsd + sc_fape between the predicted and input side
chains of the given residues (see sc_loss_utils.py). The positions must be fixed
(--fix_pos), so they keep their wild-type identity. Stages 1, 2 and 4 report the
side-chain heavy-atom RMSD of the evaluated positions (--sc_eval_pos; default
--sc_loss_pos, else --fix_pos), so runs with and without the loss can be compared directly.

Pipeline stages (outputs in --working_dir):
    01_af2_seq_bbs            AF2seq backpropagation on the input backbone (fixbb)
    02_bb_repredictions       AF2 re-prediction + Amber relax of the designed sequences
    03_sol_mpnn               soluble ProteinMPNN redesign of the relaxed backbones
    04_af2_final_predictions  single-sequence AF2 prediction and scoring of the MPNN sequences

Every stage is checkpointed, so an interrupted run can be resumed with the same command.
"""

# general imports
import os
import sys
import glob
import copy
import argparse
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)

# the shared utils/ live in the repository root, two levels up (sidechain_loss/working_implementation/)
SC_LOSS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SC_LOSS_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SC_LOSS_DIR)

from sc_loss_utils import SidechainLoss, sidechain_rmsd

# imports for protein design
from utils.common import (initialise_checkpoint_file, initialise_csv_file, write_to_csv, update_checkpoint_file,
                          str2bool, parse_positions, positions_to_string, check_positions,
                          read_sequence_file, read_fasta, write_atomic, read_checkpoint)
from utils.biopdb_utils import align_pdbs
from utils.colabdesign_utils import (full_dgram_loss, get_best_seq, rank_and_write_pdb, relax_me,
                                     get_chain_residue_numbers, mask_template_positions, write_best_backprop_pdb)
from utils.pyrosetta_utils import get_surface_apolar_fraction

import pyrosetta
from colabdesign import mk_af_model
from colabdesign.mpnn import mk_mpnn_model

# ===============================
# CONSTANTS
# ===============================

MPNN_MODELS = ['v_48_002', 'v_48_010', 'v_48_020', 'v_48_030']

# loss weights used during AF2seq back-propagation
LOSS_WEIGHTS = {'dgram_cce': 0.5,
                'full_dgram_loss': 0.5,
                'plddt': 1.0}

# chain ID that ColabDesign assigns when writing renumbered PDBs
PREDICTED_CHAIN = 'A'

# ===============================
# PARSING ARGUMENTS
# ===============================

def parse_args(argv):
    parser = argparse.ArgumentParser(description='Design a soluble analogue of a membrane protein')

    parser.add_argument("--working_dir", type=str, required=True, help="the directory to work in")
    parser.add_argument("--input_pdb", type=str, required=True, help='path to the input pdb file')
    parser.add_argument('--params', type=str, required=True, help="Path to ColabDesign AF params")
    parser.add_argument("--fix_pos", type=str, default='', help='positions to keep fixed, in input PDB numbering (e.g. "10,12,20-25")')
    parser.add_argument("--rmsd_pos", type=str, default='', help='specific positions to calculate RMSD on, in input PDB numbering')
    parser.add_argument('--chain_id', type=str, default='A', help='the chain ID to be designed')
    parser.add_argument('--num_backbones', type=int, default=2, help='the number of backbones to hallucinate')
    parser.add_argument("--mpnn_temp", type=float, default=0.1, help='temperature for the mpnn model (default=0.1)')
    parser.add_argument("--nseq", type=int, default=5, help='number of sequences to predict using ProteinMPNN')
    parser.add_argument("--mpnn_model", choices=MPNN_MODELS, default='v_48_030', help='model weights to use for ProteinMPNN')
    parser.add_argument('--backbone_noise', type=float, default=0.01, help='The variance of random noise to add to the input atomic coordinates (default=0.01)')
    parser.add_argument('--input_sequences', type=str, default='', help='a file with one sequence per line to use as starting points for backpropagation')
    parser.add_argument('--use_pmt', type=str2bool, nargs='?', const=True, default=False,
                        help='use the input structure as a template, masked at the designed (non-fixed) positions '
                             '(partial templates). If not set, AF2 runs without templates')
    parser.add_argument('--sc_loss_pos', type=str, default='',
                        help='positions (input PDB numbering) to apply the side-chain loss to; must be a subset of '
                             '--fix_pos. "fix_pos" uses all fixed positions. Empty = no side-chain loss')
    parser.add_argument('--sc_eval_pos', type=str, default='',
                        help='fixed positions whose side-chain RMSD is reported in the score files '
                             '(default: --sc_loss_pos, else --fix_pos). Set it explicitly to compare runs')
    parser.add_argument('--sc_rmsd_weight',type=float, default=0.1, help='weight of the sc_rmsd loss (default=0.1)')
    parser.add_argument('--sc_fape_weight', type=float, default=0.1, help='weight of the sc_fape loss (default=0.1)')

    return parser.parse_args(argv)

# =============================
# MAIN FUNCTION
# =============================

def main(args):

    # set up the directories for all the elements of this script
    af2_seq_dir = os.path.join(args.working_dir, '01_af2_seq_bbs')
    af2_bb_repredictions_dir = os.path.join(args.working_dir, '02_bb_repredictions')
    mpnn_dir = os.path.join(args.working_dir, '03_sol_mpnn')
    af2_final_predictions_dir = os.path.join(args.working_dir, '04_af2_final_predictions')

    for directory in [args.working_dir, af2_seq_dir, af2_bb_repredictions_dir, mpnn_dir, af2_final_predictions_dir]:
        os.makedirs(directory, exist_ok=True)

    #################################################
    # Validate inputs and build the residue numbering
    #################################################

    # the residues ColabDesign models from the input chain, in input-PDB numbering
    residue_numbers = get_chain_residue_numbers(args.input_pdb, args.chain_id)
    if len(residue_numbers) == 0:
        sys.exit(f'ERROR: no residues found for chain {args.chain_id} in {args.input_pdb}')
    if len(set(residue_numbers)) != len(residue_numbers):
        sys.exit(f'ERROR: duplicated residue numbers (insertion codes?) in chain {args.chain_id} of {args.input_pdb}')

    seq_length = len(residue_numbers)

    fix_pos_list = parse_positions(args.fix_pos)
    rmsd_pos_list = parse_positions(args.rmsd_pos)
    try:
        check_positions(fix_pos_list, residue_numbers, 'fix_pos')
        check_positions(rmsd_pos_list, residue_numbers, 'rmsd_pos')
    except ValueError as e:
        sys.exit(f'ERROR: {e}')

    fix_pos = positions_to_string(fix_pos_list)  # normalised, '' if none
    design_pos_list = [r for r in residue_numbers if r not in set(fix_pos_list)]

    # predicted PDBs written with renum_pdb=True: chain A, numbering shifted to start at 1 (gaps kept)
    def to_renumbered(r):
        return r - residue_numbers[0] + 1

    # final predictions (hallucination protocol): chain A, contiguous numbering 1..L
    def to_sequential(r):
        return residue_numbers.index(r) + 1

    if fix_pos_list:
        print(f'Fixing positions: {fix_pos}')
    else:
        print('Fixing positions: no fixed positions - full re-design')

    # side-chain loss positions (must keep their wild-type identity -> must be fixed)
    if args.sc_loss_pos.strip().lower() == 'fix_pos':
        sc_loss_pos_list = list(fix_pos_list)
    else:
        sc_loss_pos_list = parse_positions(args.sc_loss_pos)
    try:
        check_positions(sc_loss_pos_list, residue_numbers, 'sc_loss_pos')
    except ValueError as e:
        sys.exit(f'ERROR: {e}')
    not_fixed = sorted(set(sc_loss_pos_list) - set(fix_pos_list))
    if not_fixed:
        sys.exit(f'ERROR: --sc_loss_pos must be a subset of --fix_pos (not fixed: {positions_to_string(not_fixed)})')

    sc_loss = None
    if sc_loss_pos_list:
        try:
            sc_loss = SidechainLoss(args.input_pdb, args.chain_id, sc_loss_pos_list)
        except ValueError as e:
            sys.exit(f'ERROR: {e}')
        print(f'Side-chain loss on positions: {positions_to_string(sc_loss_pos_list)} '
              f'(sc_rmsd weight {args.sc_rmsd_weight}, sc_fape weight {args.sc_fape_weight})')
    else:
        print('No side-chain loss')

    # positions whose side-chain geometry is reported (with or without the loss, for comparison)
    sc_eval_pos_list = parse_positions(args.sc_eval_pos) or sc_loss_pos_list or list(fix_pos_list)
    try:
        check_positions(sc_eval_pos_list, residue_numbers, 'sc_eval_pos')
    except ValueError as e:
        sys.exit(f'ERROR: {e}')
    not_fixed = sorted(set(sc_eval_pos_list) - set(fix_pos_list))
    if not_fixed:
        sys.exit(f'ERROR: --sc_eval_pos must be a subset of --fix_pos (not fixed: {positions_to_string(not_fixed)})')
    if sc_eval_pos_list:
        print(f'Side-chain RMSD reported on positions: {positions_to_string(sc_eval_pos_list)}')

    def eval_sc_rmsd(model_pdb, to_model_numbering):
        '''side-chain heavy-atom RMSD of sc_eval_pos_list in model_pdb vs the input (NaN if none)'''
        if not sc_eval_pos_list:
            return 'NaN'
        rmsd, _ = sidechain_rmsd(args.input_pdb, args.chain_id, sc_eval_pos_list,
                                 model_pdb, PREDICTED_CHAIN, [to_model_numbering(r) for r in sc_eval_pos_list])
        return round(rmsd, 4)

    if args.use_pmt:
        print('Using partial templates')
    else:
        print('Templates disabled (use --use_pmt to enable partial templates)')

    input_sequences = []
    if args.input_sequences:
        input_sequences = read_sequence_file(args.input_sequences)
        if len(input_sequences) == 0:
            sys.exit(f'ERROR: no sequences found in {args.input_sequences}')
        for s in input_sequences:
            if len(s) != seq_length:
                sys.exit(f'ERROR: input sequence has length {len(s)}, but chain {args.chain_id} has {seq_length} modelled residues:\n{s}')

    ####################################################
    # Begin running the AF2-seq back propagation process
    ####################################################

    print(f'\n==========Starting AF2seq backpropagation for {args.num_backbones} designs==========\n')
    loss_weights = dict(LOSS_WEIGHTS)
    loss_callbacks = [full_dgram_loss]
    if sc_loss is not None:
        loss_weights.update({'sc_rmsd': args.sc_rmsd_weight, 'sc_fape': args.sc_fape_weight})
        loss_callbacks.append(sc_loss)
    print(f'Loss weights: {loss_weights}')

    columns = ['ID', 'sequence', 'af2_seq_plddt', 'af2_seq_rmsd', 'af2_seq_sc_rmsd', 'af2_seq_sc_fape',
               'af2_seq_sc_eval_rmsd']
    log_csv = os.path.join(args.working_dir, '01_backprop_scores.csv')
    initialise_csv_file(log_csv, columns=columns)

    checkpoint_file = os.path.join(args.working_dir, '01_backprop_checkpoint.txt')
    initialise_checkpoint_file(checkpoint_file)

    af_model = None

    for i in range(args.num_backbones):

        if f'traj_{i}_seq' in read_checkpoint(checkpoint_file):
            print(f'Trajectory {i} already done, skipping')
            continue

        print(f'\nBeginning design {i}\n')

        # only build (and compile) the model if there is work to do
        # templates only with partial templates: a full template of the input lets AF2
        # copy the target, making the losses ~independent of the sequence
        if af_model is None:
            af_model = mk_af_model(protocol='fixbb',
                                   use_templates=args.use_pmt,
                                   data_dir=args.params,
                                   loss_callback=loss_callbacks)

        # prep the inputs (this also resets the loss weights to their defaults)
        af_model.prep_inputs(pdb_filename=args.input_pdb,
                             chain=args.chain_id,
                             fix_pos=fix_pos)

        # set the loss weights
        af_model.opt["weights"].update(loss_weights)

        # make a copy of the unmasked structure for the full distogram loss
        af_model._inputs['batch_2'] = copy.deepcopy(af_model._inputs['batch'])

        if args.use_pmt:
            mask_template_positions(af_model, design_pos_list, args.chain_id)

        # initialise the starting sequence - gumbel initialises with a random sequence
        if not input_sequences:
            af_model.set_seq(mode='gumbel', rm_aa="C")
            print('\nInitialising with random sequence\n')
        else:
            starting_seq = input_sequences[i % len(input_sequences)]
            af_model.set_seq(starting_seq, rm_aa="C")
            print(f'Initialising with sequence {starting_seq}')

        af_model.design_3stage(300, 200, 10)
        af_model.design_semigreedy(50, tries=50, models=[0, 1], num_models=2)

        # collecting the scores of the best design
        best_d = af_model._tmp['best']['aux']
        best_seq = get_best_seq(best_d)[0]

        # fasta file with the sequence of the best design, used for forward prediction
        write_atomic(os.path.join(af2_seq_dir, f'traj_{i}.fasta'), f'>traj_{i}\n{best_seq}')

        # pdb file of the best design
        write_best_backprop_pdb(af_model, name=os.path.join(af2_seq_dir, f'traj_{i}'))

        best_losses = best_d['losses']
        scores = {'ID': f'traj_{i}',
                  'sequence': best_seq,
                  'af2_seq_plddt': np.mean(best_d['plddt']),
                  'af2_seq_rmsd': best_losses['rmsd'],
                  'af2_seq_sc_rmsd': best_losses.get('sc_rmsd', 'NaN'),
                  'af2_seq_sc_fape': best_losses.get('sc_fape', 'NaN'),
                  'af2_seq_sc_eval_rmsd': eval_sc_rmsd(os.path.join(af2_seq_dir, f'traj_{i}_backprop_model.pdb'),
                                                       to_renumbered)}

        write_to_csv(log_csv, columns, scores)
        update_checkpoint_file(checkpoint_file, f'traj_{i}_seq')

    del af_model

    print(f'\n==================Completed AF2seq back-propagation for {args.num_backbones} designs=================\n')

    ############################################################
    # Begin re-predicting the sequences with an AF2 forward pass
    ############################################################

    print('\n==========================Repredicting sequences with AF2=========================\n')

    sequences_to_predict = sorted(glob.glob(os.path.join(af2_seq_dir, '*.fasta')))
    print(f'Found {len(sequences_to_predict)} sequences for forward prediction')

    af_model = None

    for file in sequences_to_predict:
        for seq_name, sequence in read_fasta(file):

            pdb_out = os.path.join(af2_bb_repredictions_dir, f'{seq_name}_relaxed.pdb')
            if os.path.isfile(pdb_out):
                print(f'{seq_name} already repredicted, skipping')
                continue

            print(f'\nRunning sequence: {seq_name}\n')

            if af_model is None:
                af_model = mk_af_model(protocol='fixbb',
                                       use_templates=args.use_pmt,
                                       data_dir=args.params)

            af_model.prep_inputs(pdb_filename=args.input_pdb,
                                 chain=args.chain_id)

            if args.use_pmt:
                mask_template_positions(af_model, design_pos_list, args.chain_id)

            af_model.set_seq(sequence)
            af_model.predict(num_recycles=3)

            pdbs, rank = rank_and_write_pdb(af_model,
                                            name=os.path.join(af2_bb_repredictions_dir, seq_name))

            # relaxing the top-ranked predicted structure (write_all=False -> one pdb)
            print('Relaxing...')
            tmp_out = pdb_out + '.tmp'
            relax_me(pdbs[0], tmp_out)
            os.replace(tmp_out, pdb_out)
            os.remove(pdbs[0])  # delete unrelaxed pdb file
            print(f'Side-chain RMSD (evaluated positions) of the relaxed re-prediction: '
                  f'{eval_sc_rmsd(pdb_out, to_renumbered)}')

    del af_model

    print('\n=====================Completed AF2 re-prediction=====================\n')

    ############################################################
    # Begin re-designing the sequences with soluble protein MPNN
    ############################################################

    print('\n===================Beginning soluble ProteinMPNN sequence re-design==================\n')

    files = sorted(glob.glob(os.path.join(af2_bb_repredictions_dir, '*_relaxed.pdb')))

    print(f"{len(files)} PDB files identified")
    print(f'Reference PDB: {args.input_pdb}')
    print(f'ProteinMPNN model: {args.mpnn_model}')
    print('ProteinMPNN weights: soluble')
    print(f'ProteinMPNN temperature: {args.mpnn_temp}')
    print(f'ProteinMPNN backbone noise: {args.backbone_noise}')
    print(f'ProteinMPNN number of sequences: {args.nseq}\n')

    # fix_pos translated to the numbering of the repredicted PDBs
    mpnn_fix_pos = positions_to_string(to_renumbered(r) for r in fix_pos_list) or None

    mpnn_model = None

    for fn in files:
        fname_no_extension = os.path.basename(fn).replace('.pdb', '')
        fasta_out = os.path.join(mpnn_dir, f'{fname_no_extension}_mpnn.fasta')

        if os.path.isfile(fasta_out):
            print(f'{fname_no_extension} already redesigned, skipping')
            continue

        print(f"Opening file: {fname_no_extension}")

        if mpnn_model is None:
            mpnn_model = mk_mpnn_model(args.mpnn_model,
                                       backbone_noise=args.backbone_noise,
                                       weights='soluble')

        mpnn_model.prep_inputs(pdb_filename=fn,
                               chain=PREDICTED_CHAIN,
                               fix_pos=mpnn_fix_pos,
                               rm_aa="C")

        print(f'Generating {args.nseq} sequences\n')
        out = mpnn_model.sample(num=args.nseq,
                                temperature=args.mpnn_temp)

        text = ''.join(f'>{fname_no_extension}_mpnn_{n}\n{out["seq"][n]}\n' for n in range(args.nseq))
        write_atomic(fasta_out, text)

    del mpnn_model

    print('\n===================Soluble ProteinMPNN sequence design complete==================\n')

    ##############################################################
    # Begin the final re-prediction of the MPNN sequences with AF2
    ##############################################################

    print('\n===================Beginning final AF2 forward prediction==================\n')

    files = sorted(glob.glob(os.path.join(mpnn_dir, '*.fasta')))

    columns = ['ID', 'sequence', 'path', 'plddt', 'top_model_plddt', 'pae', 'ptm', 'ca_rmsd', 'rmsd_pos',
               'sc_eval_rmsd', 'surf_apolar_frac']

    log_csv = os.path.join(args.working_dir, '02_final_prediction_scores.csv')
    initialise_csv_file(log_csv, columns=columns)

    checkpoint_file = os.path.join(args.working_dir, '02_forward_prediction_checkpoint.txt')
    initialise_checkpoint_file(checkpoint_file)
    completed = read_checkpoint(checkpoint_file)

    # residue lists used to align the predictions (chain A, 1..L) onto the input chain
    ref_residues_all = [f'{args.chain_id}{r}' for r in residue_numbers]
    sample_residues_all = [f'{PREDICTED_CHAIN}{to_sequential(r)}' for r in residue_numbers]
    ref_residues_rmsd_pos = [f'{args.chain_id}{r}' for r in rmsd_pos_list]
    sample_residues_rmsd_pos = [f'{PREDICTED_CHAIN}{to_sequential(r)}' for r in rmsd_pos_list]

    af_model = None

    for file in files:
        for seq_name, sequence in read_fasta(file):

            if f'{seq_name}_seq' in completed:
                print(f'{seq_name} already predicted, skipping')
                continue

            print(f'Predicting: {seq_name}')
            print(f'Sequence: {sequence}\n')

            if af_model is None:
                af_model = mk_af_model(protocol='hallucination',
                                       use_templates=False,
                                       data_dir=args.params)

            af_model.prep_inputs(length=len(sequence))

            af_model.predict(seq=sequence,
                             num_recycles=3,
                             models=[0, 1, 2, 3, 4],
                             num_models=5)

            # saving the final prediction
            pdbs, rank = rank_and_write_pdb(af_model,
                                            write_all=False,
                                            renum_pdb=True,
                                            name=os.path.join(af2_final_predictions_dir, seq_name))

            # collecting scores from AF2 prediction
            af_score = af_model.aux["log"]

            plddt = af_score["plddt"]
            pae = 31.0 * af_score["pae"]
            ptm = af_score["ptm"]
            top_model_plddt = np.mean(af_model.aux['all']['plddt'], -1)[rank]

            # CA rmsd of the prediction to the input chain
            full_structure_ca_rmsd = align_pdbs(ref_model=args.input_pdb, sample_model=pdbs[0],
                                                residues=sample_residues_all, ref_residues=ref_residues_all,
                                                mode='ca')

            if rmsd_pos_list:
                rmsd_pos_rmsd = align_pdbs(ref_model=args.input_pdb, sample_model=pdbs[0],
                                           residues=sample_residues_rmsd_pos, ref_residues=ref_residues_rmsd_pos,
                                           mode='ca')
            else:
                rmsd_pos_rmsd = 'NaN'

            # fraction of apolar residues on the surface
            pose = pyrosetta.pose_from_pdb(pdbs[0])
            frac_apolar = get_surface_apolar_fraction(pose)

            final_scores = {'ID': seq_name,
                            'sequence': sequence,
                            'path': pdbs[0],
                            'plddt': round(float(plddt), 4),
                            'top_model_plddt': round(float(top_model_plddt), 4),
                            'pae': round(float(pae), 4),
                            'ptm': round(float(ptm), 4),
                            'ca_rmsd': full_structure_ca_rmsd,
                            'rmsd_pos': rmsd_pos_rmsd,
                            'sc_eval_rmsd': eval_sc_rmsd(pdbs[0], to_sequential),
                            'surf_apolar_frac': frac_apolar}

            write_to_csv(log_csv, columns, final_scores)
            update_checkpoint_file(checkpoint_file, f'{seq_name}_seq')

    print('\n==============Final AF2 predictions on soluble sequences complete==============\n')
    print('\n=========================Script completed successfully=========================\n')

# =============================
# RUN THE SCRIPT
# =============================

if __name__ == '__main__':
    args = parse_args(sys.argv[1:])
    pyrosetta.init("-beta_nov16 -mute all")
    main(args)
