'''
Common utilities for protien design/dry lab work

Not associated with any particular software

Minimal functions
'''

import os
import csv
import glob
import shutil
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
        os.mkdir(directory)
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

def load_input_sequences(file):
    with open(file, 'r') as f:
        input_sequences = [line.strip() for line in f]
    return input_sequences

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

def filter_designs(df, scores, save_designs=True, above=['plddt', 'ptm'], below=['pae', 'ca_rmsd', 'surf_apolar_frac', 'sidechain_loss_pos_ca_rmsd',], output_directory = './output/05_filtered_designs'):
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