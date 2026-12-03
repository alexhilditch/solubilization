"""
Validation of the fixbb side-chain loss (sc_loss_utils.SidechainLoss).

Part A (no AlphaFold): feed the loss "predictions" built from the input structure itself
    - exact input             -> sc_rmsd ~ 0, sc_fape ~ 0
    - rigid-body moved input  -> still ~ 0 (both losses are superposition/frame invariant)
    - noisy side chains       -> > 0
Part B (AlphaFold, fixbb): the loss is computed inside the jit-compiled model, appears in
    aux['losses'], and back-propagates to the sequence at the *designed* positions.

usage: python test_sc_loss.py --params /path/to/params [--skip_af2]   (Part B needs a GPU)
"""
import os
import sys
import copy
import argparse

import numpy as np
import jax
import jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO_ROOT)  # repo root (utils/)
sys.path.insert(0, HERE)

from colabdesign.af.prep import prep_pdb
from colabdesign.af.alphafold.data import prep_inputs
from colabdesign.af.alphafold.model import all_atom, r3

from sc_loss_utils import SidechainLoss

PDB = os.path.join(REPO_ROOT, 'input', '1jgj.pdb')
CHAIN = 'A'
FIX_POS = [73, 76, 79, 80, 83, 108, 109, 112, 127, 130, 131, 134, 171, 174, 175, 178, 201, 204, 205]


def fake_outputs(pdb_batch, atom37):
    '''structure-module-like outputs whose prediction is exactly `atom37` (L,37,3)'''
    b = {**pdb_batch, 'all_atom_positions': atom37}
    atom14 = prep_inputs.make_atom14_positions(dict(b))['atom14_gt_positions']
    frames = all_atom.atom37_to_frames(aatype=jnp.asarray(b['aatype']),
                                       all_atom_positions=jnp.asarray(atom37),
                                       all_atom_mask=jnp.asarray(b['all_atom_mask']))['rigidgroups_gt_frames']
    add_layer = lambda t: jax.tree_util.tree_map(lambda x: x[None], t)
    return {'structure_module': {
        'final_atom14_positions': jnp.asarray(atom14),
        'sidechains': {'frames': add_layer(r3.rigids_from_tensor_flat12(frames)),
                       'atom_pos': add_layer(r3.vecs_from_tensor(jnp.asarray(atom14)))}}}


def part_a():
    print('\n=== Part A: known-answer tests (no AlphaFold) ===')
    sc = SidechainLoss(PDB, CHAIN, FIX_POS)
    pdb = prep_pdb(PDB, chain=CHAIN, ignore_missing=True)
    batch = {k: np.asarray(v) for k, v in pdb['batch'].items()}
    X = batch['all_atom_positions'] * batch['all_atom_mask'][..., None]

    # random rotation + translation
    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
    if np.linalg.det(q) < 0: q[:, 0] *= -1
    X_rot = (X @ q.T + np.array([10., -5., 3.])) * batch['all_atom_mask'][..., None]

    # 1 A gaussian noise on side-chain atoms beyond CB (atom37 index >= 5)
    X_noisy = X.copy()
    X_noisy[:, 5:] += np.random.default_rng(1).normal(scale=1.0, size=X[:, 5:].shape)
    X_noisy *= batch['all_atom_mask'][..., None]

    results = {}
    for name, x in [('identical', X), ('rigid-body moved', X_rot), ('noisy side chains', X_noisy)]:
        out = {k: float(v) for k, v in sc(None, fake_outputs(batch, x)).items()}
        results[name] = out
        print(f'{name:>20s}: sc_rmsd = {out["sc_rmsd"]:.4f} A   sc_fape = {out["sc_fape"]:.4f}')

    assert results['identical']['sc_rmsd'] < 1e-2 and results['identical']['sc_fape'] < 1e-2
    assert results['rigid-body moved']['sc_rmsd'] < 1e-2 and results['rigid-body moved']['sc_fape'] < 1e-2
    assert results['noisy side chains']['sc_rmsd'] > 0.3 and results['noisy side chains']['sc_fape'] > 0.03
    print('Part A passed')


def part_b(params):
    print('\n=== Part B: inside a ColabDesign fixbb model ===')
    from colabdesign import mk_af_model
    from utils.colabdesign_utils import full_dgram_loss, get_chain_residue_numbers, mask_template_positions

    residue_numbers = get_chain_residue_numbers(PDB, CHAIN)
    design_pos = [r for r in residue_numbers if r not in set(FIX_POS)]
    sc = SidechainLoss(PDB, CHAIN, FIX_POS)

    af_model = mk_af_model(protocol='fixbb', use_templates=True, data_dir=params,
                           loss_callback=[full_dgram_loss, sc])
    af_model.prep_inputs(pdb_filename=PDB, chain=CHAIN, fix_pos=','.join(map(str, FIX_POS)))
    af_model._inputs['batch_2'] = copy.deepcopy(af_model._inputs['batch'])
    mask_template_positions(af_model, design_pos, CHAIN)

    design_idx = np.array([residue_numbers.index(r) for r in design_pos])
    fixed_idx = np.array([residue_numbers.index(r) for r in FIX_POS])

    def run(seq_mode, weights, backprop):
        af_model.opt['weights'].update(weights)
        af_model.set_seq(mode=seq_mode, rm_aa='C')
        af_model.set_seed(0)
        af_model.run(models=[0], num_recycles=0, backprop=backprop)
        return af_model.aux

    # NOTE: ColabDesign weights any loss without an entry in opt['weights'] with 1.0, so the
    # callback losses (full_dgram_loss, sc_*) must be listed explicitly
    all_losses = set(af_model.opt['weights']) | {'full_dgram_loss', 'sc_rmsd', 'sc_fape'}
    only_sc = {k: 0.0 for k in all_losses}
    only_sc.update({'sc_rmsd': 1.0, 'sc_fape': 1.0})

    # 1) losses are computed and finite
    for mode in ['wildtype', 'gumbel']:
        aux = run(mode, only_sc, backprop=False)
        l = aux['losses']
        assert 'sc_rmsd' in l and 'sc_fape' in l, 'side-chain losses missing from aux["losses"]'
        print(f'{mode:>9s} sequence: sc_rmsd = {float(l["sc_rmsd"]):.3f} A   sc_fape = {float(l["sc_fape"]):.3f}'
              f'   dgram_cce = {float(l["dgram_cce"]):.3f}   plddt = {float(aux["plddt"].mean()):.3f}')
        assert np.isfinite(float(l['sc_rmsd'])) and np.isfinite(float(l['sc_fape']))

    # 2) gradient of the side-chain loss alone reaches the designed positions
    aux = run('gumbel', only_sc, backprop=True)
    g = np.asarray(aux['grad']['seq'])[0]  # (L, 20)
    g_norm = np.linalg.norm(g, axis=-1)
    print(f'|grad seq| from sc loss only: designed positions mean = {g_norm[design_idx].mean():.3e}, '
          f'max = {g_norm[design_idx].max():.3e}; fixed positions mean = {g_norm[fixed_idx].mean():.3e}')
    assert g_norm[design_idx].max() > 0, 'no gradient from the side-chain loss to the designed positions'

    # 3) control: all weights 0 -> no gradient (the sc gradient above is not leakage)
    zero = {k: 0.0 for k in all_losses}
    aux = run('gumbel', zero, backprop=True)
    g0 = np.linalg.norm(np.asarray(aux['grad']['seq'])[0], axis=-1)
    print(f'|grad seq| with all weights 0: max = {g0.max():.3e}')
    assert g0.max() == 0

    print('Part B passed')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--params', required=True, help='path to the AlphaFold params')
    p.add_argument('--skip_af2', action='store_true')
    a = p.parse_args()
    part_a()
    if not a.skip_af2:
        part_b(a.params)
