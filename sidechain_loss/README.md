## Sidechain loss

The original design method was conceived with a 'sidechain loss', intended to specifically minimise the RMSD of residues surrounding the ligand to improve accuracy. It was later found that this wasn't implimented correctly, and we include the original script here only for reference.

We later implimented the sidechain loss as it has been conceived, but found no improvements to design quality. These scripts are held here for interest but are not part of the design method used in the manuscript.

### original_script

`solubilization_archive_sc_loss.py` passes the `--sidechain_loss_pos` positions to `af_model.prep_inputs(use_sidechains=True, pos=...)` of a ColabDesign `fixbb` model. Only ColabDesign's `partial` protocol implements side-chain losses, so these arguments are silently ignored and no side-chain loss is computed. Its only effects are a different set of loss weights and the extra `sidechain_loss_pos_ca_rmsd` score column. The script has been updated only so that it runs with the shared `utils/` of this repository.

```
sbatch sidechain_loss/original_script/run_original_sc_loss.sh    # from the repository root
```

### working_implementation

- `solubilization_sc_loss.py` - the main pipeline (`../solubilization.py`) with an optional side-chain loss during AF2seq back-propagation
- `sc_loss_utils.py` - the loss (`SidechainLoss`: `sc_rmsd` + `sc_fape` on the predicted vs input side chains, added as a ColabDesign loss callback) and `sidechain_rmsd`, used to report side-chain RMSD in the score files
- `test_sc_loss.py` - validation of the loss: known-answer tests, and a check that it is computed and back-propagates inside a fixbb model (`python sidechain_loss/working_implementation/test_sc_loss.py --params path/to/params`, needs a GPU; `--skip_af2` runs only the CPU tests)
- `analysis_sc_loss_benchmark.ipynb`, `benchmark.png` - the benchmark against the standard pipeline (1JGJ and 1GZM, 10 backbones x 10 sequences per run). The benchmark outputs are not included, so the notebook is kept for its saved results only

```
sbatch sidechain_loss/working_implementation/run_solubilization_sc_loss.sh    # from the repository root
```

Additional options compared to `solubilization.py`:

```
--sc_loss_pos       positions (input PDB numbering) to apply the side-chain loss to. They must be a subset of
                    --fix_pos, so that they keep their wild-type identity; 'fix_pos' uses all fixed positions.
                    Empty (default) = no side-chain loss
--sc_eval_pos       fixed positions whose side-chain heavy-atom RMSD is reported in the score files
                    (default: --sc_loss_pos, else --fix_pos)
--sc_rmsd_weight    weight of the sc_rmsd loss (default 0.1)
--sc_fape_weight    weight of the sc_fape loss (default 0.1)
```

Extra score columns: `af2_seq_sc_rmsd`, `af2_seq_sc_fape` and `af2_seq_sc_eval_rmsd` in `01_backprop_scores.csv`, and `sc_eval_rmsd` in `02_final_prediction_scores.csv`.

At weight 0.1 the designs fail to fold: Cα RMSD to the input rises from ~2 Å to ~16 Å (1JGJ) and from ~7 Å to ~24 Å (1GZM). At weight 0.01 they fold, but neither the backbone nor the side-chain RMSD at the selected positions improves over the standard pipeline.
