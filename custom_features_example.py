"""
Template for user-defined features, used with:

    python msm_pipeline.py ... --features backbone_torsions custom \
        --custom-features custom_features_example.py

The pipeline imports this file and calls add_features(feat).
`feat` is a pyemma.coordinates.featurizer (MDFeaturizer), so you can use ANY of its
methods here, e.g.
    feat.add_backbone_torsions(cossin=True)
    feat.add_distances([[0, 10], [5, 42]])            # atom index pairs
    feat.add_angles([[1, 2, 3]], cossin=True)         # atom index triplets
    feat.add_dihedrals([[1, 2, 3, 4]], cossin=True)   # atom index quadruplets
    feat.add_group_COM([[0, 1, 2], [10, 11, 12]])     # centres of mass of atom groups
and/or add your own functions with feat.add_custom_func(func, dim, description=[...]).

A custom function
  * receives an mdtraj.Trajectory (a chunk of frames) as its first argument,
  * must return a 2D float array of shape (n_frames, dim),
  * must be given its output dimension `dim` in add_custom_func.
"""

import mdtraj as md
import numpy as np


def radius_of_gyration(traj):
    """Radius of gyration (nm). dim = 1."""
    return md.compute_rg(traj).reshape(-1, 1)


def end_to_end_distance(traj):
    """Distance between the first and last C-alpha atom (nm). dim = 1."""
    ca = traj.topology.select("name CA")
    return md.compute_distances(traj, [[ca[0], ca[-1]]], periodic=False)


def helix_fraction(traj):
    """Fraction of residues in an alpha-helix according to DSSP. dim = 1."""
    dssp = md.compute_dssp(traj, simplified=True)
    return (dssp == "H").mean(axis=1).reshape(-1, 1)


def inverse_ca_distances(traj, min_dist=0.1):
    """Example with an extra argument: 1/d for all C-alpha pairs (sequence separation >= 3).
    dim = n_pairs, which depends on the system (see add_features below)."""
    ca = traj.topology.select("name CA")
    pairs = np.array([(ca[i], ca[j]) for i in range(len(ca)) for j in range(i + 3, len(ca))])
    d = md.compute_distances(traj, pairs, periodic=False)
    return 1.0 / np.clip(d, min_dist, None)


def add_features(feat):
    """Entry point called by msm_pipeline.py. Register the features you want here."""
    feat.add_custom_func(radius_of_gyration, 1, description=["Rg"])
    feat.add_custom_func(end_to_end_distance, 1, description=["CA end-to-end distance"])
    feat.add_custom_func(helix_fraction, 1, description=["DSSP helix fraction"])

    # Example of a function whose output dimension depends on the system.
    # (Uncomment to use; dim must equal the number of columns returned.)
    # n_ca = len(feat.topology.select("name CA"))
    # n_pairs = sum(1 for i in range(n_ca) for j in range(i + 3, n_ca))
    # feat.add_custom_func(inverse_ca_distances, n_pairs,
    #                      description=["1/d CA pair"] * n_pairs)
