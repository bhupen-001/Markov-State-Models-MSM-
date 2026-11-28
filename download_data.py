#!/usr/bin/env python
"""
Download the alanine dipeptide example data set with mdshare.

Data set (from the mdshare documentation, https://markovmodel.github.io/mdshare/ALA2):
    * 3 independent explicit-solvent simulations of 250 ns each (water removed)
    * AMBER ff-99SB-ILDN, Langevin dynamics, 300 K, frames saved every 1 ps
      -> 3 x 250,000 frames

Files written to ./data:
    alanine-dipeptide-nowater.pdb               topology
    alanine-dipeptide-{0,1,2}-250ns-nowater.xtc trajectories

Requires internet access and mdshare:
    conda install -c conda-forge mdshare      (or)      pip install mdshare
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def fetch_data(data_dir=DATA_DIR):
    """Download (if necessary) and return (topology_path, [trajectory_paths])."""
    try:
        import mdshare
    except ImportError:
        sys.exit("mdshare is not installed. Run:  pip install mdshare   "
                 "(or: conda install -c conda-forge mdshare)")
    os.makedirs(data_dir, exist_ok=True)
    pdb = mdshare.fetch("alanine-dipeptide-nowater.pdb", working_directory=data_dir)
    xtcs = mdshare.fetch("alanine-dipeptide-*-250ns-nowater.xtc", working_directory=data_dir)
    return pdb, sorted(xtcs)


if __name__ == "__main__":
    topology, trajectories = fetch_data()
    print("topology:    ", topology)
    print("trajectories:", *trajectories, sep="\n  ")
