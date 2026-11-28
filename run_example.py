#!/usr/bin/env python
"""
Run the complete MSM pipeline on the alanine dipeptide data.

Two-stage workflow (recommended, because the ITS plot decides the lag time):

    python run_example.py --stage its     # features, TICA, cluster scan, ITS plot
    python run_example.py                 # everything with the automatically detected lag
    python run_example.py --lag 10        # everything with a lag time you chose from the plot

Any further arguments are passed through to msm_pipeline.py, e.g.
    python run_example.py --lag 10 --n-metastable 4 --its-errors none
"""

import argparse
import os
import subprocess
import sys

from download_data import fetch_data

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE = os.path.join(HERE, "..", "..", "msm_pipeline.py")


def build_command(topology, trajectories, outdir, extra, stop_after_its=False):
    cmd = [
        sys.executable, PIPELINE,
        "--topology", topology,
        "--trajs", *trajectories,
        "--features", "backbone_torsions",   # phi/psi (cos, sin)
        "--dt", "1", "--unit", "ps",          # frames are 1 ps apart
        "--tica-lag", "3",
        "--cluster-stride", "10",             # fit k-means on every 10th frame
        "--n-clusters", "auto",               # scan the number of centers
        "--lag", "auto",                      # detect the ITS plateau
        "--n-metastable", "4",
        "--outdir", outdir,
    ]
    if stop_after_its:
        cmd.append("--stop-after-its")
    # user-supplied arguments come last so that they override the defaults above
    return cmd + list(extra)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["its", "all"], default="all",
                   help="'its' stops after the cluster scan and the ITS plot")
    p.add_argument("--outdir", default=os.path.join(HERE, "results"))
    args, extra = p.parse_known_args()

    topology, trajectories = fetch_data()
    cmd = build_command(topology, trajectories, args.outdir, extra,
                        stop_after_its=(args.stage == "its"))
    print("Running:", " ".join(cmd))
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
