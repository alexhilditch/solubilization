"""
Side-chain supervised loss for the ColabDesign 'fixbb' protocol.

Why this exists
---------------
ColabDesign only implements side-chain losses (sc_rmsd / sc_fape) for the 'partial'
protocol (colabdesign/af/loss.py::_loss_partial). The archived script
(../original_script/solubilization_archive_sc_loss.py) passed use_sidechains=True / pos=... to
af_model.prep_inputs() of a 'fixbb' model; _prep_fixbb does not take those arguments,
it forwards them via **kwargs -> _prep_model -> restart -> set_seq(**kwargs), where they
are silently swallowed. The side-chain loss was therefore never computed.

This module re-implements the same two losses as a ColabDesign loss_callback, so they
can be combined with fixbb (dgram_cce, full_dgram_loss, plddt, ...):

  sc_rmsd  - RMSD of the side-chain atoms (CA, CB, ... ; N/C/O excluded) of the selected
             residues after superposition on those same atoms (symmetric atoms handled)
  sc_fape  - AF2 all-atom side-chain FAPE (Jumper et al. Suppl. Alg. 26/28) restricted to
             the selected residues

The losses compare the predicted atom14 positions of the selected residues to the
input PDB. Because the atom layout depends on the residue identity, the selected
residues MUST keep their wild-type identity, i.e. they must be part of fix_pos.

All reference data are computed once from the input PDB and closed over as constants,
so the callback is safe to use with ColabDesign's jit-compiled model.
"""

import numpy as np
import jax
import jax.numpy as jnp

from colabdesign.af.prep import prep_pdb, get_sc_pos
from colabdesign.shared.prep import prep_pos
from colabdesign.af.loss import _get_sc_rmsd_loss
from colabdesign.af.alphafold.data import prep_inputs
from colabdesign.af.alphafold.model import all_atom, folding, config
from colabdesign.af.alphafold.common import residue_constants

SC_LOSS_NAMES = ('sc_rmsd', 'sc_fape')


class SidechainLoss:
    '''
    Build with the input PDB/chain and the residues (input PDB numbering) to supervise,
    then pass the instance as (one of) the loss_callback(s) of mk_af_model(protocol='fixbb').

        sc_loss = SidechainLoss(pdb, chain, [113, 114, 117])
        af_model = mk_af_model(protocol='fixbb', loss_callback=[full_dgram_loss, sc_loss], ...)
        af_model.prep_inputs(pdb_filename=pdb, chain=chain, fix_pos=...)
        af_model.opt['weights'].update({'sc_rmsd': 0.1, 'sc_fape': 0.1})
    '''

    def __init__(self, pdb_filename, chain_id, positions, atoms_to_exclude=None):
        if len(positions) == 0:
            raise ValueError('SidechainLoss needs at least one position')

        # identical parsing to _prep_fixbb -> indices match the model's residue axis
        pdb = prep_pdb(pdb_filename, chain=chain_id, ignore_missing=True)
        pos_str = ','.join(f'{chain_id}{p}' for p in positions)
        idx = np.asarray(prep_pos(pos_str, **pdb['idx'])['pos'])

        batch = {k: np.asarray(v)[idx] for k, v in pdb['batch'].items()}
        aatype = batch['aatype']

        # every heavy atom of the selected residues must be resolved in the input
        missing = []
        for n, (a, m) in enumerate(zip(aatype, batch['all_atom_mask'])):
            expected = residue_constants.restype_atom37_mask[a]
            if np.any((expected > 0) & (m == 0)):
                missing.append(positions[n])
        if missing:
            raise ValueError(f'side-chain atoms missing in {pdb_filename} at positions {missing}; '
                             'remove them from the side-chain loss positions')

        sc_batch = prep_inputs.make_atom14_positions(dict(batch))

        self.positions = list(positions)
        self.idx = jnp.asarray(idx)
        self.aatype = aatype
        self._sc_batch = jax.tree_util.tree_map(jnp.asarray, sc_batch)
        self._sc_pos = get_sc_pos(aatype, atoms_to_exclude)
        self._true_atom14 = all_atom.atom37_to_atom14(jnp.asarray(batch['all_atom_positions']), self._sc_batch)
        self._frames_batch = {**{k: jnp.asarray(v) for k, v in batch.items()},
                              **all_atom.atom37_to_frames(aatype=jnp.asarray(aatype),
                                                          all_atom_positions=jnp.asarray(batch['all_atom_positions']),
                                                          all_atom_mask=jnp.asarray(batch['all_atom_mask']))}
        # side-chain FAPE clamp / length scale (identical for all AF2 monomer models)
        self._sm_cfg = config.model_config('model_1_ptm').model.heads.structure_module

    def __call__(self, inputs, outputs):
        struct = outputs['structure_module']
        take = lambda x, axis=0: jnp.take(x, self.idx, axis)

        pred_atom14 = take(struct['final_atom14_positions'])

        # sc_rmsd
        sc_rmsd = _get_sc_rmsd_loss(self._true_atom14, pred_atom14, self._sc_pos)['rmsd']

        # sc_fape (side-chain frames/atoms of the last structure-module layer, axis 1 = residues)
        value = {**folding.compute_renamed_ground_truth(self._sc_batch, pred_atom14),
                 'sidechains': {k: jax.tree_util.tree_map(lambda x: take(x, 1), struct['sidechains'][k])
                                for k in ['frames', 'atom_pos']}}
        sc_fape = folding.sidechain_loss(self._frames_batch, value, self._sm_cfg)['loss']

        return {'sc_rmsd': sc_rmsd, 'sc_fape': sc_fape}



# =============================================================
# Evaluation of side-chain geometry in a predicted PDB
# =============================================================

# symmetric side-chain atoms (either naming is correct)
_SYMMETRIC = {'ASP': [('OD1', 'OD2')], 'GLU': [('OE1', 'OE2')], 'PHE': [('CD1', 'CD2'), ('CE1', 'CE2')],
              'TYR': [('CD1', 'CD2'), ('CE1', 'CE2')], 'ARG': [('NH1', 'NH2')]}
_BACKBONE = ('N', 'CA', 'C')


def sidechain_rmsd(ref_pdb, ref_chain, ref_positions, model_pdb, model_chain, model_positions):
    '''
    heavy-atom side-chain RMSD (CB and beyond, matched by atom name, symmetric atoms
    resolved per residue) of ref_positions in ref_pdb vs model_positions in model_pdb,
    after superposing the backbone (N, CA, C) of those same residues.

    returns (rmsd, {model_position: per-residue rmsd}); residues whose identity differs
    between the two files are skipped (with a warning).
    '''
    from Bio.PDB import PDBParser, Superimposer

    parser = PDBParser(QUIET=True)
    ref = parser.get_structure('ref', ref_pdb)[0][ref_chain]
    mod = parser.get_structure('mod', model_pdb)[0][model_chain]

    pairs = []
    for rp, mp in zip(ref_positions, model_positions):
        r, m = ref[(' ', rp, ' ')], mod[(' ', mp, ' ')]
        if r.get_resname() != m.get_resname():
            print(f'WARNING: sidechain_rmsd: {ref_chain}{rp} {r.get_resname()} vs {model_chain}{mp} '
                  f'{m.get_resname()}, skipped')
            continue
        pairs.append((r, m, mp))

    if not pairs:
        return float('nan'), {}

    sup = Superimposer()
    sup.set_atoms([r[a] for r, _, _ in pairs for a in _BACKBONE],
                  [m[a] for _, m, _ in pairs for a in _BACKBONE])
    rot, tran = sup.rotran

    total_sd, total_n, per_res = 0.0, 0, {}
    for r, m, mp in pairs:
        names = [a.get_id() for a in r if a.get_id() not in _BACKBONE + ('O', 'OXT')
                 and a.element != 'H' and a.get_id() in m]
        if not names:  # glycine
            continue
        X = np.array([r[n].coord for n in names])
        Y = np.array([m[n].coord for n in names]) @ rot + tran

        # alternative naming for symmetric atoms
        swap = {}
        for a, b in _SYMMETRIC.get(r.get_resname(), []):
            if a in names and b in names:
                swap.update({a: b, b: a})
        Y_alt = np.array([m[swap.get(n, n)].coord for n in names]) @ rot + tran

        sd = min(((X - Y) ** 2).sum(), ((X - Y_alt) ** 2).sum())
        per_res[mp] = float(np.sqrt(sd / len(names)))
        total_sd += sd
        total_n += len(names)

    return float(np.sqrt(total_sd / total_n)), per_res
