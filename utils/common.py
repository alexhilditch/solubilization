'''
Common utilities for protien design/dry lab work

Not associated with any particular software

Minimal functions
'''

import os
import csv
import shutil
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from csv import DictWriter

def make_directory(directory:str):
    '''
    Function to make a directory if it does not already exist

    directory - path to the directory to make

    no returns
    '''
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f'Made directory: {directory}')


def initialise_checkpoint_file(file):

    '''
    Initialise a simple text file for checkpointing progress

    Checks whether the file exists, if not, creates a new checkpoint file

    no returns
    '''
        
    if os.path.isfile(file) == True:
        print('Checkpoint file found')

    elif os.path.isfile(file) == False:
        print('No checkpoint file found, making checkpoint file')
        f = open(file, 'w', newline='', encoding='utf-8')
        f.write('Completed:\n')
        f.close()

def initialise_csv_file(file:str, columns:list):

    '''
    initialise a CSV file to write scores to progressively.

    Writes the columns as headers for the data

    Columns must be a list of headers that matches the data to be input

    if the file already exists, takes no actions
    '''
      
    #setting up a csv file for the scores
    try:
        csvfile = open(file, 'x', newline='', encoding='utf-8')
        c = csv.writer(csvfile)
        c.writerow(columns)
        csvfile.close()
    except FileExistsError:
        print(f'The csv file {file} already exists, appending new scores to file')
        pass

def write_to_csv(file:str, columns:list, dictionary:dict):
    '''
    appends a dictionary of scores to an existing csv file

    the file must already exist, and be initialised with a list of headers (columns)

    write to the file using the dictionary

    '''
    with open(file, 'a') as f_object:
        dictwriter_object = DictWriter(f_object, fieldnames=columns)
        dictwriter_object.writerow(dictionary)
        f_object.close()

def update_checkpoint_file(file, id):
    '''
    add a line to the checkpoint file

    id - the file name or sample id to be tracked for checkpointing
    '''
    f = open(file, 'a', newline='', encoding='utf-8')
    f.write(id+'\n')
    f.close()

def plot_scores(df, scores, linewidth=1, fontsize=9, hue=None):

    num_scores = len(scores)
    
    fig, ax = plt.subplots(1, num_scores, figsize=(4*num_scores,4), dpi=300)

    for i in range(num_scores):
        sns.violinplot(data=df, y=scores[i], ax=ax[i], linewidth=linewidth, hue=hue)
        ax[i].set_title(scores[i], fontsize=fontsize)
        if scores[i] in ['plddt', 'ptm']:
            ax[i].set_ylim(0, 1)

        legend = ax[i].get_legend()
        if legend is not None:
            if i == 0:
                handles, labels = legend.legend_handles, [t.get_text() for t in legend.get_texts()]
            legend.remove()

    sns.despine()

    plt.tight_layout(w_pad=2)

    if hue is not None:
        fig.legend(handles, labels, title=hue, loc='center left', bbox_to_anchor=(1, 0.5))

    plt.show()

def filter_designs(df, scores, save_designs=True, above=['plddt', 'ptm'], below=['pae', 'ca_rmsd', 'rmsd_pos', 'surf_apolar_frac'], output_directory = './output/05_filtered_designs'):
    for key, value in scores.items():
        if key in above:
            df = df[(df[key] > value)]
        elif key in below:
            df = df[(df[key] < value)]
        remaining_designs = len(df)
        print(f'Filtered on {key}: {remaining_designs} designs passing')
    
    df.reset_index(inplace=True, drop=True)

    if save_designs == True:
        print(f'Saving filtered designs')
        make_directory(output_directory)
        for i in range(len(df)):
            current_model_path = df.at[i, 'path']
            new_model_path = os.path.join(output_directory, os.path.basename(current_model_path))
            shutil.copyfile(current_model_path, new_model_path)
        df.to_csv(os.path.join(output_directory, 'scores.csv'))

    return df

# =============================================================
# Helpers for solubilization.py and the analysis notebooks
# =============================================================

def str2bool(value):
    '''parse a boolean command line value ("True"/"False", "yes"/"no", "1"/"0")'''
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', 't', 'yes', 'y', '1'):
        return True
    if value.lower() in ('false', 'f', 'no', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f'Expected a boolean value, got: {value}')

def parse_positions(pos_string):
    '''"10,12,20-22" -> [10, 12, 20, 21, 22]. An empty string gives an empty list.'''
    positions = []
    for item in pos_string.replace(' ', '').split(','):
        if item == '':
            continue
        if '-' in item:
            start, end = item.split('-')
            positions.extend(range(int(start), int(end) + 1))
        else:
            positions.append(int(item))
    return positions

def positions_to_string(positions):
    '''[10, 12, 20] -> "10,12,20"'''
    return ','.join(str(p) for p in positions)

def check_positions(positions, residue_numbers, name):
    '''raise a ValueError if any of positions is not in residue_numbers'''
    missing = sorted(set(positions) - set(residue_numbers))
    if missing:
        raise ValueError(f'--{name} contains positions that are not modelled residues of the input chain: {missing}')

def read_sequence_file(file):
    '''one sequence per line; blank lines are ignored and sequences upper-cased'''
    with open(file, 'r') as f:
        return [line.strip().upper() for line in f if line.strip()]

def read_fasta(file):
    '''return a list of (name, sequence) tuples'''
    records, name, seq = [], None, []
    with open(file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if name is not None:
                    records.append((name, ''.join(seq)))
                name, seq = line[1:].strip(), []
            else:
                seq.append(line)
    if name is not None:
        records.append((name, ''.join(seq)))
    return records

def write_atomic(path, text):
    '''write a text file via a temporary file, so interrupted runs never leave partial files'''
    tmp_path = path + '.tmp'
    with open(tmp_path, 'w') as f:
        f.write(text)
    os.replace(tmp_path, path)

def read_checkpoint(file):
    '''return the set of ids recorded in a checkpoint file'''
    with open(file, 'r') as f:
        return {line.strip() for line in f}

# column name used by earlier versions of solubilization.py for what is now 'rmsd_pos'
_LEGACY_RMSD_POS_COLUMN = 'sidechain_loss_pos_ca_rmsd'

def load_scores(files, condition_from_dir=False):
    '''
    load one or more 02_final_prediction_scores.csv files into a single dataframe

    files               - a path or a list of paths
    condition_from_dir  - add a 'condition' column named after each file's directory

    Score files from earlier versions of the pipeline stored this RMSD in a separate
    column; it is moved into 'rmsd_pos' so old and new results can be analysed together.
    '''
    if isinstance(files, str):
        files = [files]

    dfs = []
    for file in files:
        df = pd.read_csv(file)
        if _LEGACY_RMSD_POS_COLUMN in df.columns:
            if 'rmsd_pos' not in df.columns:
                df['rmsd_pos'] = float('nan')
            df['rmsd_pos'] = pd.to_numeric(df['rmsd_pos'], errors='coerce')
            df['rmsd_pos'] = df['rmsd_pos'].fillna(pd.to_numeric(df[_LEGACY_RMSD_POS_COLUMN], errors='coerce'))
            df = df.drop(columns=_LEGACY_RMSD_POS_COLUMN)
        if condition_from_dir:
            df['condition'] = os.path.basename(os.path.dirname(os.path.abspath(file)))
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)
