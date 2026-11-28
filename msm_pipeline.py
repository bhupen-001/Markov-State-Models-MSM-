#!/usr/bin/env python
"""
Complete Markov State Model (MSM) construction pipeline using PyEMMA 2.

Steps
-----
 1. Featurization: backbone/sidechain torsions, pairwise distances, residue
    minimum distances / contacts, RMSD to a reference, radius of gyration and
    user-defined custom features (+ optional VAMP-2 based feature selection)
 2. Dimensionality reduction with TICA
 3. Discretization with k-means; the number of cluster centers is chosen from a scan
    (k-means "elbow", cross-validated VAMP-2 score, active-set size, and ITS
    convergence for each k)
 4. Implied timescales (ITS): plotted and used to determine the MSM lag time
 5. MSM estimation
 6. Validation: VAMP-2 cross-validation score & Chapman-Kolmogorov test
 7. Bayesian MSM (confidence intervals)
 8. Coarse-graining with PCCA+ (metastable states)
 9. Free energy landscape
10. Kinetics: MFPT and Transition Path Theory (TPT)
11. Saving models and intermediate results
12. Export of representative structures and a ready-to-run VMD script

Example
-------
python msm_pipeline.py \
    --topology protein.pdb \
    --trajs "traj/*.xtc" \
    --features backbone_torsions residue_mindist \
    --dt 0.1 --unit ns \
    --lag auto --n-clusters auto --n-metastable 4 \
    --outdir msm_results

Recommended two-stage workflow (the ITS plot decides the lag time!)
    1) python msm_pipeline.py ... --stop-after-its       # look at 04_implied_timescales.png
    2) python msm_pipeline.py ... --lag <your choice>    # full MSM

Custom features
---------------
python msm_pipeline.py ... --features backbone_torsions custom \
    --custom-features custom_features_example.py
"""

import argparse
import csv
import glob
import importlib.util
import json
import logging
import os
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")  # headless backend: figures are saved, not shown
import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np
import pyemma

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger("msm")

SEED = 42

BUILTIN_FEATURES = [
    "backbone_torsions",    # cos/sin of phi, psi, omega
    "sidechain_torsions",   # cos/sin of chi angles
    "ca_distances",         # all C-alpha pair distances (sequence separation >= --min-seq-sep)
    "distances",            # distances between atoms picked with --distance-sel/--distance-sel2
    "residue_mindist",      # minimum residue-residue distances
    "residue_contacts",     # binary residue-residue contacts (--contact-cutoff)
    "rmsd_to_ref",          # minimum RMSD to --ref-structure
    "radius_of_gyration",   # radius of gyration
    "custom",               # user-defined, see --custom-features
]

# VMD ColorIDs used for the metastable states (blue, red, green, orange, purple, ...)
VMD_COLOR_IDS = [0, 1, 7, 3, 11, 10, 9, 4, 6, 5]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def save_fig(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved figure: %s", path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="MSM construction pipeline with PyEMMA",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # input
    p.add_argument("--topology", required=True, help="Topology file (pdb, gro, prmtop, ...)")
    p.add_argument("--trajs", required=True, nargs="+",
                   help="Trajectory files or glob patterns (e.g. 'traj/*.xtc')")
    p.add_argument("--outdir", default="msm_results", help="Output directory")
    p.add_argument("--dt", type=float, default=1.0, help="Time between saved frames")
    p.add_argument("--unit", default="ns", choices=["fs", "ps", "ns", "us", "ms"],
                   help="Time unit of --dt")
    p.add_argument("--stream", action="store_true",
                   help="Stream features through TICA instead of loading them into memory "
                        "(for large datasets; not used by --select-features)")

    # featurization
    g = p.add_argument_group("featurization")
    g.add_argument("--features", nargs="+", default=["backbone_torsions"],
                   choices=BUILTIN_FEATURES, help="Features used for the MSM")
    g.add_argument("--select-features", action="store_true",
                   help="Score each listed feature (and their combination) with VAMP-2 "
                        "and continue with the best one")
    g.add_argument("--vamp-dim", type=int, default=5,
                   help="Number of singular functions in the VAMP-2 feature score")
    g.add_argument("--periodic", action="store_true",
                   help="Use minimum-image convention for distances (needs unit cell)")
    g.add_argument("--distance-sel", default="name CA",
                   help="mdtraj atom selection for the 'distances' feature")
    g.add_argument("--distance-sel2", default=None,
                   help="Optional 2nd selection: only distances between the two selections")
    g.add_argument("--min-seq-sep", type=int, default=3,
                   help="Minimum sequence separation of residue pairs "
                        "(ca_distances, residue_mindist, residue_contacts)")
    g.add_argument("--residue-scheme", default="closest-heavy",
                   choices=["ca", "closest", "closest-heavy"],
                   help="Distance scheme for residue_mindist / residue_contacts")
    g.add_argument("--contact-cutoff", type=float, default=0.45,
                   help="Contact threshold in nm for residue_contacts")
    g.add_argument("--ref-structure", default=None,
                   help="Reference structure (same atoms/order as topology) for rmsd_to_ref")
    g.add_argument("--ref-frame", type=int, default=0, help="Frame of the reference structure")
    g.add_argument("--rmsd-sel", default="name CA", help="Atom selection for rmsd_to_ref")
    g.add_argument("--custom-features", default=None,
                   help="Python file defining add_features(feat); see "
                        "custom_features_example.py")

    # TICA
    g = p.add_argument_group("TICA")
    g.add_argument("--tica-lag", type=int, default=10, help="TICA lag time (frames)")
    g.add_argument("--tica-dim", type=int, default=-1,
                   help="Number of TICs; -1 uses --tica-var-cutoff instead")
    g.add_argument("--tica-var-cutoff", type=float, default=0.95,
                   help="Kinetic variance to retain when --tica-dim=-1")

    # clustering
    g = p.add_argument_group("clustering (number of cluster centers)")
    g.add_argument("--n-clusters", type=int_or_auto, default="auto",
                   help="Number of k-means centers, or 'auto' to scan and choose "
                        "(see --cluster-criterion)")
    g.add_argument("--scan-clusters", type=int, nargs="*", default=None,
                   help="Cluster numbers to scan, e.g. 25 50 100 200 400 "
                        "(default for 'auto': 10 25 50 100 200 400 800)")
    g.add_argument("--cluster-criterion", default="vamp2", choices=["vamp2", "elbow"],
                   help="Rule used when --n-clusters=auto: 'vamp2' = smallest k whose CV "
                        "VAMP-2 score is within one std of the best; 'elbow' = elbow of the "
                        "k-means error curve")
    g.add_argument("--scan-lag", type=int, default=None,
                   help="MSM lag (frames) for the VAMP-2 scan; default: --lag if given as a "
                        "number, else --tica-lag")
    g.add_argument("--cv-splits", type=int, default=5,
                   help="Number of cross-validation splits for the VAMP-2 score")
    g.add_argument("--skip-its-scan", action="store_true",
                   help="Do not plot implied timescales for every scanned k")
    g.add_argument("--cluster-stride", type=int, default=1,
                   help="Use every n-th frame for fitting k-means")

    # implied timescales / lag time
    g = p.add_argument_group("implied timescales and MSM lag time")
    g.add_argument("--its-lags", type=int, nargs="+", default=None,
                   help="Lag times (frames) for the ITS test; default: a geometric series "
                        "limited by the trajectory length")
    g.add_argument("--its-errors", default="bayes", choices=["bayes", "none"],
                   help="Error estimation for implied timescales ('none' is much faster)")
    g.add_argument("--lag", type=int_or_auto, default="auto",
                   help="MSM lag time in frames, or 'auto' to detect the start of the ITS "
                        "plateau (always check the plot!)")
    g.add_argument("--its-tol", type=float, default=0.10,
                   help="'auto' lag: ITS counts as converged if it changes by less than this "
                        "fraction between consecutive lag times")
    g.add_argument("--its-stable-steps", type=int, default=2,
                   help="'auto' lag: number of consecutive lag steps that must be stable")
    g.add_argument("--stop-after-its", action="store_true",
                   help="Stop after the cluster scan and the ITS plot so you can pick --lag")

    # MSM
    g = p.add_argument_group("MSM")
    g.add_argument("--n-metastable", type=int, default=4, help="Number of PCCA+ metastable states")
    g.add_argument("--bayes-samples", type=int, default=100, help="Number of Bayesian MSM samples")
    g.add_argument("--tpt-source", type=int, default=0, help="Index of source metastable set")
    g.add_argument("--tpt-sink", type=int, default=-1, help="Index of sink metastable set")

    # structure export / VMD
    g = p.add_argument_group("structure export and VMD")
    g.add_argument("--n-samples", type=int, default=50,
                   help="Structures sampled per metastable state (ensemble file)")
    g.add_argument("--ensemble-format", default="pdb", choices=["pdb", "dcd", "xtc"],
                   help="File format of the per-state ensembles")
    g.add_argument("--image-molecules", action="store_true",
                   help="Make molecules whole when writing structures (needs unit cell)")
    g.add_argument("--vmd-sel", default="all", help="VMD selection shown in the representations")
    g.add_argument("--vmd-style", default="NewCartoon",
                   help="VMD drawing method of the centroid structures")
    g.add_argument("--vmd-ensemble-style", default="Lines",
                   help="VMD drawing method of the ensembles")
    g.add_argument("--vmd-align-sel", default="name CA",
                   help="VMD selection used to superpose all structures")
    g.add_argument("--vmd-show-ensembles", action="store_true",
                   help="Show the ensembles on load (hidden by default)")
    g.add_argument("--launch-vmd", action="store_true", help="Start VMD with the generated script")
    g.add_argument("--vmd-exe", default="vmd", help="VMD executable")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Step 1: Featurization
# --------------------------------------------------------------------------- #
def radius_of_gyration(traj):
    """Custom feature: radius of gyration in nm, shape (n_frames, 1)."""
    return md.compute_rg(traj).reshape(-1, 1)


def load_custom_features(path):
    """Import a user file and return its add_features(feat) function."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Custom feature file not found: {path}")
    spec = importlib.util.spec_from_file_location("user_custom_features", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # executes the user's own file
    if not hasattr(module, "add_features"):
        raise AttributeError(f"{path} must define a function add_features(feat)")
    return module.add_features


def residue_pairs(topology, min_sep):
    """All protein residue index pairs (i, j) with at least min_sep residues between."""
    res_idx = [r.index for r in topology.residues if r.is_protein]
    pairs = [(res_idx[a], res_idx[b])
             for a in range(len(res_idx))
             for b in range(a + max(min_sep, 1), len(res_idx))]
    if not pairs:
        raise ValueError("No protein residue pairs found - check topology and --min-seq-sep")
    return np.array(pairs, dtype=int)


def build_featurizer(args, names):
    feat = pyemma.coordinates.featurizer(args.topology)
    per = args.periodic
    for name in names:
        if name == "backbone_torsions":
            feat.add_backbone_torsions(cossin=True, periodic=per)

        elif name == "sidechain_torsions":
            feat.add_sidechain_torsions(which="all", cossin=True, periodic=per)

        elif name == "ca_distances":
            feat.add_distances_ca(periodic=per,
                                  excluded_neighbors=max(args.min_seq_sep - 1, 0))

        elif name == "distances":
            idx = feat.select(args.distance_sel)
            if len(idx) < 2:
                raise ValueError(f"Selection '{args.distance_sel}' matched < 2 atoms")
            if args.distance_sel2:
                idx2 = feat.select(args.distance_sel2)
                feat.add_distances(idx, periodic=per, indices2=idx2)
            else:
                feat.add_distances(idx, periodic=per)  # all pairs within the selection

        elif name in ("residue_mindist", "residue_contacts"):
            pairs = residue_pairs(feat.topology, args.min_seq_sep)
            threshold = args.contact_cutoff if name == "residue_contacts" else None
            feat.add_residue_mindist(residue_pairs=pairs, scheme=args.residue_scheme,
                                     threshold=threshold, periodic=per)

        elif name == "rmsd_to_ref":
            if not args.ref_structure:
                raise ValueError("--ref-structure is required for the 'rmsd_to_ref' feature")
            ref = md.load(args.ref_structure)
            atom_idx = feat.select(args.rmsd_sel)
            feat.add_minrmsd_to_ref(ref, ref_frame=args.ref_frame, atom_indices=atom_idx)

        elif name == "radius_of_gyration":
            feat.add_custom_func(radius_of_gyration, 1, description=["Rg"])

        elif name == "custom":
            if not args.custom_features:
                raise ValueError("--custom-features FILE is required when 'custom' is "
                                 "listed in --features")
            load_custom_features(args.custom_features)(feat)

        else:
            raise ValueError(f"Unknown feature: {name}")
    return feat


def vamp_cv_score(data, dim, lag, n_splits=10, validation_fraction=0.5):
    """Cross-validated VAMP-2 score (split over trajectories)."""
    if len(data) < 2:
        raise ValueError("VAMP cross-validation needs at least 2 trajectories")
    rng = np.random.RandomState(SEED)
    nval = min(max(1, int(len(data) * validation_fraction)), len(data) - 1)
    scores = np.zeros(n_splits)
    for n in range(n_splits):
        ival = rng.choice(len(data), size=nval, replace=False)
        train = [d for i, d in enumerate(data) if i not in ival]
        val = [d for i, d in enumerate(data) if i in ival]
        vamp = pyemma.coordinates.vamp(train, lag=lag, dim=dim)
        scores[n] = vamp.score(val)
    return scores.mean(), scores.std()


def select_features(args, trajs):
    """Score every requested feature, and their combination, with VAMP-2."""
    names = list(args.features)
    candidates = {n: [n] for n in names}
    if len(names) > 1:
        candidates["combined"] = names

    results = {}
    for label, cand in candidates.items():
        try:
            feat = build_featurizer(args, cand)
            data = pyemma.coordinates.source(trajs, features=feat).get_output()
            mean, std = vamp_cv_score(data, dim=args.vamp_dim, lag=args.tica_lag)
            results[label] = (cand, mean, std)
            log.info("VAMP-2 [%s]: %.3f +/- %.3f", label, mean, std)
        except Exception as exc:  # keep going if one feature set fails
            log.warning("Feature set '%s' failed: %s", label, exc)

    if not results:
        log.warning("Feature selection failed for all candidates - using --features as given")
        return names

    labels = list(results)
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(labels)), 4))
    ax.bar(labels, [results[k][1] for k in labels],
           yerr=[results[k][2] for k in labels], capsize=4)
    ax.set_ylabel("VAMP-2 score (CV)")
    ax.set_title("Feature selection")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    save_fig(fig, args.outdir, "01_feature_selection_vamp2.png")

    best = max(results, key=lambda k: results[k][1])
    log.info("Best feature set: %s -> %s", best, results[best][0])
    return results[best][0]


def featurize(args, trajs):
    names = list(args.features)
    if args.select_features:
        names = select_features(args, trajs)
    feat = build_featurizer(args, names)
    dim = feat.dimension()
    log.info("Features %s | total dimension: %d", names, dim)
    if dim > 5000:
        log.warning("Very high feature dimension (%d). Consider --stream, fewer features, "
                    "or a larger --min-seq-sep.", dim)
    log.info("First features:\n%s", "\n".join(feat.describe()[:10]))

    src = pyemma.coordinates.source(trajs, features=feat)
    n_frames = src.n_frames_total()
    log.info("Trajectories: %d | frames: %d | feature dim: %d",
             src.number_of_trajectories(), n_frames, src.dimension())

    if args.stream:
        data = None
        hist_data = np.concatenate(src.get_output(stride=max(1, n_frames // 20000)))
    else:
        data = src.get_output()
        hist_data = np.concatenate(data)

    # histograms of the first few features (sanity check)
    n_plot = min(12, dim)
    fig, ax = plt.subplots(figsize=(10, 4))
    pyemma.plots.plot_feature_histograms(
        hist_data[:, :n_plot], feature_labels=feat.describe()[:n_plot], ax=ax)
    save_fig(fig, args.outdir, "01_feature_histograms.png")
    return feat, src, data, names


# --------------------------------------------------------------------------- #
# Step 2: TICA
# --------------------------------------------------------------------------- #
def run_tica(args, src, data):
    kwargs = dict(lag=args.tica_lag, kinetic_map=True)
    if args.tica_dim > 0:
        kwargs["dim"] = args.tica_dim
    else:
        kwargs["var_cutoff"] = args.tica_var_cutoff
    tica = pyemma.coordinates.tica(src if args.stream else data, **kwargs)
    tica_out = tica.get_output()
    tica_cat = np.concatenate(tica_out)
    log.info("TICA: %d dimensions retained", tica.dimension())

    # cumulative kinetic variance
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(np.arange(1, len(tica.cumvar) + 1), tica.cumvar, marker="o")
    ax.set_xlabel("TIC index")
    ax.set_ylabel("Cumulative kinetic variance")
    save_fig(fig, args.outdir, "02_tica_cumvar.png")

    # density in the first two TICs
    if tica_cat.shape[1] >= 2:
        fig, ax = plt.subplots(figsize=(6, 5))
        pyemma.plots.plot_density(*tica_cat[:, :2].T, ax=ax, logscale=True)
        ax.set_xlabel("TIC 1")
        ax.set_ylabel("TIC 2")
        save_fig(fig, args.outdir, "02_tica_density.png")
    return tica, tica_out, tica_cat


# --------------------------------------------------------------------------- #
# Step 3: Clustering - how many cluster centers?
# --------------------------------------------------------------------------- #
DEFAULT_CLUSTER_SCAN = [10, 25, 50, 100, 200, 400, 800]
DEFAULT_ITS_LAGS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500]


def int_or_auto(value):
    """argparse type: an integer or the word 'auto'."""
    if str(value).lower() == "auto":
        return "auto"
    return int(value)


def run_clustering(args, tica_out, n_clusters):
    return pyemma.coordinates.cluster_kmeans(
        tica_out, k=n_clusters, max_iter=100,
        stride=args.cluster_stride, fixed_seed=SEED)


def mean_sq_distance(tica_out, dtrajs, centers):
    """Mean squared distance of all frames to their cluster center (k-means error)."""
    total, n = 0.0, 0
    for x, d in zip(tica_out, dtrajs):
        diff = np.asarray(x, dtype=np.float64) - centers[d]
        total += float(np.einsum("ij,ij->", diff, diff))
        n += len(x)
    return total / n


def find_elbow(ks, values):
    """
    Elbow of a decreasing curve: the point farthest from the straight line joining the
    first and last point, after normalising log10(k) and the values to [0, 1].
    Returns None if the curve is too short or flat.
    """
    ks = np.asarray(ks, dtype=float)
    y = np.asarray(values, dtype=float)
    if len(ks) < 3 or not np.all(np.isfinite(y)) or np.ptp(y) == 0:
        return None
    x = np.log10(ks)
    xn = (x - x.min()) / np.ptp(x)
    yn = (y - y.min()) / np.ptp(y)
    dx, dy = xn[-1] - xn[0], yn[-1] - yn[0]
    dist = np.abs(dy * xn - dx * yn + xn[-1] * yn[0] - yn[-1] * xn[0]) / np.hypot(dx, dy)
    return int(ks[int(np.argmax(dist))])


def pick_k_vamp2(ks, means, stds):
    """Smallest k whose CV VAMP-2 score is within one std of the best score."""
    means = np.asarray(means, dtype=float)
    stds = np.asarray(stds, dtype=float)
    if not np.isfinite(means).any():
        return None
    best = int(np.nanargmax(means))
    spread = stds[best] if np.isfinite(stds[best]) else 0.0
    threshold = means[best] - spread
    ok = [k for k, m in zip(ks, means) if np.isfinite(m) and m >= threshold]
    return int(min(ok))


def scan_values(args, n_frames):
    if args.scan_clusters:
        return sorted(set(args.scan_clusters))
    limit = max(n_frames // 20, 10)
    return [k for k in DEFAULT_CLUSTER_SCAN if k <= limit] or [DEFAULT_CLUSTER_SCAN[0]]


def plot_cluster_scan(args, rows, k_elbow, k_vamp):
    ks = [r["k"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(ks, [r["msd"] for r in rows], "o-")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("mean squared distance to center\n(k-means error)")
    axes[0].set_title("Elbow method")
    if k_elbow is not None:
        axes[0].axvline(k_elbow, color="C3", ls="--", label=f"elbow: k = {k_elbow}")
        axes[0].legend()

    means = np.array([r["vamp2_mean"] for r in rows])
    stds = np.array([r["vamp2_std"] for r in rows])
    axes[1].errorbar(ks, means, yerr=stds, marker="o", capsize=3)
    axes[1].set_xscale("log")
    axes[1].set_ylabel("VAMP-2 score (cross-validated)")
    axes[1].set_title("Variational score")
    if np.isfinite(means).any():
        best = int(np.nanargmax(means))
        axes[1].axhline(means[best] - stds[best], color="gray", ls=":",
                        label="best - 1 std")
    if k_vamp is not None:
        axes[1].axvline(k_vamp, color="C3", ls="--", label=f"selected: k = {k_vamp}")
    axes[1].legend()

    axes[2].plot(ks, [r["active_count_fraction"] for r in rows], "o-")
    axes[2].set_xscale("log")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("fraction of counts in largest connected set")
    axes[2].set_title("Connectivity")

    for ax in axes:
        ax.set_xlabel("number of cluster centers k")
    save_fig(fig, args.outdir, "03_cluster_number_selection.png")


def plot_its_vs_clusters(args, its_objs):
    """ITS for every scanned k: the curves should stop changing once k is large enough."""
    if not its_objs:
        return
    ks = sorted(its_objs)
    ncols = min(4, len(ks))
    nrows = int(np.ceil(len(ks) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.4 * nrows), squeeze=False)
    for ax, k in zip(axes.ravel(), ks):
        try:
            pyemma.plots.plot_implied_timescales(its_objs[k], ax=ax, units=args.unit, dt=args.dt)
        except Exception as exc:
            log.warning("ITS plot for k=%d failed: %s", k, exc)
        ax.set_title(f"k = {k} centers")
    for ax in axes.ravel()[len(ks):]:
        ax.axis("off")
    fig.tight_layout()
    save_fig(fig, args.outdir, "03_its_vs_number_of_clusters.png")


def analyze_cluster_numbers(args, tica_out, its_lags):
    """
    Cluster the TICA space with several k and compare
      (a) the k-means error (elbow method),
      (b) the cross-validated VAMP-2 score of an MSM built on the discretization,
      (c) the connectivity of the resulting MSM, and
      (d) the convergence of the implied timescales (one panel per k).
    """
    n_frames = sum(len(x) for x in tica_out)
    ks = scan_values(args, n_frames)
    scan_lag = args.scan_lag or (args.lag if isinstance(args.lag, int) else args.tica_lag)
    nits = max(args.n_metastable + 1, 4)
    log.info("Scanning k = %s (MSM lag for scoring: %d frames)", ks, scan_lag)

    clusterings, its_objs, rows = {}, {}, []
    for k in ks:
        log.info("  k = %d", k)
        cl = run_clustering(args, tica_out, k)
        clusterings[k] = cl
        row = {"k": k,
               "msd": mean_sq_distance(tica_out, cl.dtrajs, cl.clustercenters),
               "vamp2_mean": np.nan, "vamp2_std": np.nan,
               "active_count_fraction": np.nan, "n_active": 0}
        try:
            msm = pyemma.msm.estimate_markov_model(cl.dtrajs, lag=scan_lag)
            n_act = len(msm.active_set)
            row["n_active"] = n_act
            row["active_count_fraction"] = float(msm.active_count_fraction)
            scores = msm.score_cv(cl.dtrajs, n=args.cv_splits, score_method="VAMP2",
                                  score_k=min(10, n_act))
            row["vamp2_mean"] = float(np.mean(scores))
            row["vamp2_std"] = float(np.std(scores))
        except Exception as exc:
            log.warning("    MSM scoring failed for k=%d: %s", k, exc)
        if not args.skip_its_scan:
            try:
                its_objs[k] = pyemma.msm.its(cl.dtrajs, lags=its_lags, nits=nits, errors=None)
            except Exception as exc:
                log.warning("    ITS failed for k=%d: %s", k, exc)
        rows.append(row)
        log.info("    error=%.4g | VAMP-2=%.3f +/- %.3f | active counts=%.3f",
                 row["msd"], row["vamp2_mean"], row["vamp2_std"],
                 row["active_count_fraction"])

    k_elbow = find_elbow([r["k"] for r in rows], [r["msd"] for r in rows])
    k_vamp = pick_k_vamp2([r["k"] for r in rows], [r["vamp2_mean"] for r in rows],
                          [r["vamp2_std"] for r in rows])
    log.info("Elbow of the k-means error: k = %s | VAMP-2 criterion: k = %s", k_elbow, k_vamp)
    log.info("Note: the k-means error always decreases with k, so the elbow is a rough "
             "guide; the VAMP-2 score and the ITS convergence are more reliable.")

    plot_cluster_scan(args, rows, k_elbow, k_vamp)
    plot_its_vs_clusters(args, its_objs)
    with open(os.path.join(args.outdir, "cluster_scan.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "mean_sq_distance", "vamp2_mean", "vamp2_std",
                    "active_count_fraction", "n_active_states"])
        for r in rows:
            w.writerow([r["k"], r["msd"], r["vamp2_mean"], r["vamp2_std"],
                        r["active_count_fraction"], r["n_active"]])

    if args.n_clusters == "auto":
        primary, secondary = (k_elbow, k_vamp) if args.cluster_criterion == "elbow" \
            else (k_vamp, k_elbow)
        chosen = primary if primary is not None else secondary
        if chosen is None:
            chosen = ks[len(ks) // 2]
            log.warning("No criterion gave a result - falling back to k = %d", chosen)
        log.info("Selected k = %d (criterion: %s)", chosen, args.cluster_criterion)
    else:
        chosen = args.n_clusters
        log.info("Using the requested k = %d (the scan is for information only)", chosen)
    return chosen, clusterings


def select_clusters(args, tica_out, its_lags):
    """Return the k-means clustering to use, scanning the number of centers if requested."""
    clusterings = {}
    if args.n_clusters == "auto" or args.scan_clusters:
        chosen, clusterings = analyze_cluster_numbers(args, tica_out, its_lags)
    else:
        chosen = args.n_clusters
    args.n_clusters = int(chosen)
    if chosen in clusterings:
        cluster = clusterings[chosen]
    else:
        cluster = run_clustering(args, tica_out, chosen)
    log.info("Using %d cluster centers", chosen)
    return cluster


# --------------------------------------------------------------------------- #
# Step 4: Implied timescales -> MSM lag time
# --------------------------------------------------------------------------- #
def resolve_its_lags(args, tica_out):
    """Lag times (in frames) at which implied timescales are computed."""
    min_len = min(len(x) for x in tica_out)
    if args.its_lags:
        lags = sorted(set(args.its_lags))
    else:
        lags = [lag for lag in DEFAULT_ITS_LAGS if lag <= max(min_len // 10, 1)]
    if isinstance(args.lag, int):
        lags = sorted(set(lags) | {args.lag})  # the chosen lag always appears in the plot
    too_long = [lag for lag in lags if lag >= min_len]
    if too_long:
        log.warning("Dropping lag times longer than the shortest trajectory (%d frames): %s",
                    min_len, too_long)
        lags = [lag for lag in lags if lag < min_len]
    if len(lags) < 4:
        log.warning("Only %d lag times for the ITS test - the plateau is hard to judge. "
                    "Use --its-lags to add more.", len(lags))
    log.info("ITS lag times (frames): %s", lags)
    return lags


def detect_lag_plateau(lags, timescales, n_proc, tol=0.10, n_stable=2):
    """
    Find the first lag time from which the slowest `n_proc` implied timescales are
    converged.

    A lag index i counts as converged if
      * all n_proc processes are slower than the lag time itself (i.e. resolved), and
      * the timescales change by <= tol (relative) over the next n_stable lag steps.

    Returns (index or None, relative changes with shape (n_lags - 1, n_proc)).
    """
    lags = np.asarray(lags, dtype=float)
    ts = np.asarray(timescales, dtype=float)[:, :n_proc]
    rel = np.abs(np.diff(ts, axis=0)) / ts[:-1]
    worst = np.max(rel, axis=1)
    resolved = np.all(ts > lags[:, None], axis=1)
    for i in range(len(lags) - n_stable):
        if resolved[i] and np.all(worst[i:i + n_stable] <= tol):
            return i, rel
    return None, rel


def plot_its(args, its, lag_steps, rel, n_proc, lag):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    pyemma.plots.plot_implied_timescales(its, ax=axes[0], units=args.unit, dt=args.dt)
    axes[0].axvline(lag * args.dt, color="k", ls="--", lw=1)
    axes[0].set_title(f"Implied timescales (MSM lag = {lag} frames = "
                      f"{lag * args.dt:g} {args.unit})")

    x = lag_steps[1:] * args.dt
    for p in range(rel.shape[1]):
        axes[1].plot(x, 100 * rel[:, p], "o-", label=f"process {p + 1}")
    axes[1].axhline(100 * args.its_tol, color="gray", ls=":", label="tolerance")
    axes[1].axvline(lag * args.dt, color="k", ls="--", lw=1)
    axes[1].set_xscale("log")
    axes[1].set_xlabel(f"lag time ({args.unit})")
    axes[1].set_ylabel("relative change from previous lag (%)")
    axes[1].set_title("Convergence of the slowest implied timescales")
    axes[1].legend()
    fig.tight_layout()
    save_fig(fig, args.outdir, "04_implied_timescales.png")


def run_its(args, dtrajs, lags):
    """
    Compute and plot implied timescales and determine the MSM lag time.

    The lag time is the point where the slowest implied timescales level off
    (are independent of the lag time) - see 04_implied_timescales.png.
    With --lag auto this plateau is detected automatically, otherwise your --lag is used.
    """
    errors = "bayes" if args.its_errors == "bayes" else None
    nits = max(args.n_metastable + 1, 5)
    its = pyemma.msm.its(dtrajs, lags=lags, nits=nits, errors=errors)

    lag_steps = np.asarray(its.lags)
    ts = np.asarray(its.get_timescales(), dtype=float)  # (n_lags, nits), in frames
    n_proc = int(min(max(1, args.n_metastable - 1), ts.shape[1]))
    idx, rel = detect_lag_plateau(lag_steps, ts, n_proc, args.its_tol, args.its_stable_steps)

    detected = int(lag_steps[idx]) if idx is not None else None
    if args.lag == "auto":
        if detected is not None:
            lag = detected
            log.info("ITS plateau detected: lag = %d frames (%g %s)", lag, lag * args.dt,
                     args.unit)
        else:
            worst = np.max(rel, axis=1)
            resolved = np.all(ts[:-1, :n_proc] > lag_steps[:-1, None], axis=1)
            cand = np.where(resolved & np.isfinite(worst))[0]
            if len(cand):
                lag = int(lag_steps[cand[int(np.argmin(worst[cand]))]])
            else:
                lag = int(lag_steps[len(lag_steps) // 2])
            log.warning("No clear ITS plateau for the %d slowest processes (tolerance %.0f%%). "
                        "Falling back to lag = %d frames - CHECK 04_implied_timescales.png "
                        "and set --lag yourself.", n_proc, 100 * args.its_tol, lag)
        args.lag = lag
    else:
        lag = args.lag
        if detected is not None and lag < detected:
            log.warning("Your lag (%d frames) is shorter than the detected ITS plateau "
                        "(%d frames): the timescales may not be converged.", lag, detected)
        log.info("Using the requested MSM lag = %d frames", lag)

    # report timescales at the chosen lag
    i = int(np.where(lag_steps == lag)[0][0])
    resolved_now = int(np.sum(ts[i] > lag))
    log.info("Implied timescales at lag %d (%s): %s", lag, args.unit,
             np.round(ts[i] * args.dt, 3))
    log.info("%d process(es) are slower than the lag time -> about %d metastable states "
             "(you requested %d).", resolved_now, resolved_now + 1, args.n_metastable)

    plot_its(args, its, lag_steps, rel, n_proc, lag)
    with open(os.path.join(args.outdir, "implied_timescales.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lag_frames", f"lag_{args.unit}"] +
                   [f"timescale_{j + 1}_{args.unit}" for j in range(ts.shape[1])])
        for lg, row in zip(lag_steps, ts):
            w.writerow([int(lg), lg * args.dt] + list(row * args.dt))
    return its


# --------------------------------------------------------------------------- #
# Steps 5-6: MSM estimation and validation
# --------------------------------------------------------------------------- #
def estimate_msm(args, dtrajs):
    dt_traj = f"{args.dt} {args.unit}"
    msm = pyemma.msm.estimate_markov_model(dtrajs, lag=args.lag, dt_traj=dt_traj)
    log.info("Fraction of states in largest connected set: %.3f", msm.active_state_fraction)
    log.info("Fraction of counts in largest connected set: %.3f", msm.active_count_fraction)
    if msm.active_count_fraction < 0.9:
        log.warning("Less than 90%% of counts are in the active set - consider fewer "
                    "clusters or a shorter lag time.")
    ts = msm.timescales(args.n_metastable + 2)
    log.info("Slowest timescales (%s): %s", args.unit, np.round(ts, 3))

    # stationary distribution and eigenvalue spectrum
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].semilogy(np.sort(msm.pi)[::-1])
    axes[0].set_xlabel("State (sorted)")
    axes[0].set_ylabel("Stationary probability")
    k = min(20, len(msm.active_set))
    axes[1].plot(np.arange(1, k + 1), msm.eigenvalues(k), "o-")
    axes[1].set_xlabel("Eigenvalue index")
    axes[1].set_ylabel("Eigenvalue")
    save_fig(fig, args.outdir, "05_msm_stationary_eigenvalues.png")
    return msm


def validate_msm(args, msm, dtrajs):
    # (a) cross-validated VAMP-2 score
    try:
        scores = msm.score_cv(dtrajs, n=5, score_method="VAMP2",
                              score_k=min(10, len(msm.active_set)))
        log.info("MSM VAMP-2 CV score: %.3f +/- %.3f", scores.mean(), scores.std())
    except Exception as exc:
        log.warning("score_cv failed: %s", exc)

    # (b) Chapman-Kolmogorov test
    try:
        ck = msm.cktest(args.n_metastable, mlags=5)
        fig, _ = pyemma.plots.plot_cktest(ck, dt=args.dt, units=args.unit)
        save_fig(fig, args.outdir, "06_chapman_kolmogorov_test.png")
    except Exception as exc:
        log.warning("CK test failed: %s", exc)


# --------------------------------------------------------------------------- #
# Step 7: Bayesian MSM
# --------------------------------------------------------------------------- #
def run_bayesian_msm(args, dtrajs):
    dt_traj = f"{args.dt} {args.unit}"
    bmsm = pyemma.msm.bayesian_markov_model(
        dtrajs, lag=args.lag, dt_traj=dt_traj, conf=0.95, nsamples=args.bayes_samples)
    k = args.n_metastable
    mean = bmsm.sample_mean("timescales", k)
    lo, hi = bmsm.sample_conf("timescales", k)
    log.info("Bayesian timescales (%s) [mean, 95%% CI]:", args.unit)
    for i in range(k):
        log.info("  t%d = %.3f  [%.3f, %.3f]", i + 1, mean[i], lo[i], hi[i])

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.errorbar(np.arange(1, k + 1), mean, yerr=[mean - lo, hi - mean], fmt="o", capsize=4)
    ax.set_yscale("log")
    ax.set_xlabel("Process index")
    ax.set_ylabel(f"Timescale ({args.unit})")
    save_fig(fig, args.outdir, "07_bayesian_timescales.png")
    return bmsm


# --------------------------------------------------------------------------- #
# Step 8: PCCA+
# --------------------------------------------------------------------------- #
def run_pcca(args, msm, cluster, dtrajs, tica_cat):
    msm.pcca(args.n_metastable)
    log.info("PCCA+ with %d metastable states", args.n_metastable)

    pops = [float(msm.pi[s].sum()) for s in msm.metastable_sets]
    for i, p in enumerate(pops):
        log.info("  Metastable state %d: %d microstates, population %.3f",
                 i, len(msm.metastable_sets[i]), p)

    # metastable label for every microstate (-1: not in the active set) and every frame
    n_micro = cluster.clustercenters.shape[0]
    full_assign = -np.ones(n_micro, dtype=int)
    full_assign[msm.active_set] = msm.metastable_assignments
    frame_assign = full_assign[np.concatenate(dtrajs)]

    if tica_cat.shape[1] >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        sc = axes[0].scatter(*cluster.clustercenters[msm.active_set, :2].T,
                             c=msm.metastable_assignments, cmap="tab10", s=20)
        axes[0].set_title("Microstates colored by PCCA+ assignment")
        axes[0].set_xlabel("TIC 1")
        axes[0].set_ylabel("TIC 2")
        fig.colorbar(sc, ax=axes[0], label="metastable state")

        for i in range(args.n_metastable):
            pts = tica_cat[frame_assign == i][:, :2]
            axes[1].scatter(pts[::20, 0], pts[::20, 1], s=2, alpha=0.4, label=f"state {i}")
        axes[1].legend(markerscale=5)
        axes[1].set_xlabel("TIC 1")
        axes[1].set_ylabel("TIC 2")
        axes[1].set_title("Frames by metastable state")
        save_fig(fig, args.outdir, "08_pcca_states.png")
    return pops


# --------------------------------------------------------------------------- #
# Step 9: Free energy landscape
# --------------------------------------------------------------------------- #
def plot_free_energy(args, msm, cluster, tica_cat):
    if tica_cat.shape[1] < 2:
        return
    # one weight per frame; frames outside the active set get weight 0
    weights = np.concatenate(msm.trajectory_weights())
    if len(weights) != len(tica_cat):
        log.warning("Weights (%d) and TICA frames (%d) differ - skipping free energy plot",
                    len(weights), len(tica_cat))
        return
    fig, ax = plt.subplots(figsize=(7, 5.5))
    pyemma.plots.plot_free_energy(*tica_cat[:, :2].T, weights=weights, ax=ax, legacy=False)
    ax.scatter(*cluster.clustercenters[msm.active_set, :2].T, c="k", s=3, alpha=0.4)
    ax.set_xlabel("TIC 1")
    ax.set_ylabel("TIC 2")
    ax.set_title("MSM-reweighted free energy landscape")
    save_fig(fig, args.outdir, "09_free_energy_landscape.png")


# --------------------------------------------------------------------------- #
# Step 10: MFPT and TPT
# --------------------------------------------------------------------------- #
def run_kinetics(args, msm):
    sets = msm.metastable_sets
    if len(sets) < 2:
        return None
    A = sets[args.tpt_source]
    B = sets[args.tpt_sink]
    ia = args.tpt_source % len(sets)
    ib = args.tpt_sink % len(sets)

    log.info("MFPT state %d -> %d: %.3f %s", ia, ib, msm.mfpt(A, B), args.unit)
    log.info("MFPT state %d -> %d: %.3f %s", ib, ia, msm.mfpt(B, A), args.unit)

    tpt = pyemma.msm.tpt(msm, A, B)
    log.info("TPT %d -> %d: total flux = %.3e", ia, ib, tpt.total_flux)
    np.save(os.path.join(args.outdir, "committor_microstates.npy"), tpt.committor)

    try:
        _, tpt_cg = tpt.coarse_grain(msm.metastable_sets)
        fig, ax = plt.subplots(figsize=(7, 4))
        pyemma.plots.plot_flux(tpt_cg, ax=ax)
        ax.set_title("Coarse-grained net flux")
        save_fig(fig, args.outdir, "10_tpt_coarse_grained_flux.png")
    except Exception as exc:
        log.warning("Flux plot failed: %s", exc)
    return tpt


# --------------------------------------------------------------------------- #
# Step 11: Saving
# --------------------------------------------------------------------------- #
def _save_model(obj, path, name):
    try:
        obj.save(path, model_name=name, overwrite=True)
        log.info("Saved %s -> %s", name, path)
    except Exception as exc:
        log.warning("Could not save %s: %s", name, exc)


def write_parameters(args):
    """Store the resolved parameters (including the automatically chosen k and lag)."""
    with open(os.path.join(args.outdir, "run_parameters.json"), "w") as fh:
        json.dump(vars(args), fh, indent=2, default=str)


def save_results(args, msm, bmsm, cluster, tica):
    out = args.outdir
    _save_model(msm, os.path.join(out, "msm.pyemma"), "msm")
    _save_model(bmsm, os.path.join(out, "bayesian_msm.pyemma"), "bmsm")
    _save_model(tica, os.path.join(out, "tica.pyemma"), "tica")
    _save_model(cluster, os.path.join(out, "cluster.pyemma"), "cluster")
    np.save(os.path.join(out, "cluster_centers.npy"), cluster.clustercenters)
    np.savez(os.path.join(out, "dtrajs.npz"),
             **{f"traj_{i}": d for i, d in enumerate(cluster.dtrajs)})
    np.save(os.path.join(out, "transition_matrix.npy"), msm.transition_matrix)
    np.save(os.path.join(out, "stationary_distribution.npy"), msm.pi)
    write_parameters(args)
    log.info("Models and arrays saved to %s", out)
    # Reload later with:  msm = pyemma.load('msm.pyemma', model_name='msm')


# --------------------------------------------------------------------------- #
# Step 12: Representative structures + VMD
# --------------------------------------------------------------------------- #
VMD_HEADER = r"""# Auto-generated by msm_pipeline.py
# Open with:   vmd -e visualize_msm.vmd
mol delete all
display projection Orthographic
display depthcue off
color Display Background white
axes location Off

set ref_id -1

# superpose every frame of molecule `mol` onto molecule `ref` using selection `sel`
proc align_mol {ref mol sel} {
    set r [atomselect $ref $sel]
    set mv [atomselect $mol $sel]
    set all [atomselect $mol all]
    set n [molinfo $mol get numframes]
    for {set i 0} {$i < $n} {incr i} {
        $mv frame $i
        $all frame $i
        $all move [measure fit $mv $r]
    }
    $r delete
    $mv delete
    $all delete
}

proc set_rep {mol color_id sel style material} {
    mol delrep 0 $mol
    mol representation $style
    mol color ColorID $color_id
    mol selection $sel
    mol material $material
    mol addrep $mol
}

proc load_centroid {path label color_id sel style align_sel} {
    global ref_id
    set m [mol new $path type pdb waitfor all]
    mol rename $m $label
    set_rep $m $color_id $sel $style Opaque
    if {$ref_id < 0} {
        set ref_id $m
    } else {
        align_mol $ref_id $m $align_sel
    }
    return $m
}

proc load_ensemble {path top_path fmt label color_id sel style align_sel} {
    global ref_id
    if {$fmt eq "pdb"} {
        set m [mol new $path type pdb waitfor all]
    } else {
        set m [mol new $top_path type pdb waitfor all]
        mol addfile $path type $fmt waitfor all $m
        animate delete beg 0 end 0 skip 0 $m
    }
    mol rename $m $label
    set_rep $m $color_id $sel $style Transparent
    set n [molinfo $m get numframes]
    mol drawframes $m 0 "0:1:[expr {$n - 1}]"
    if {$ref_id >= 0} {
        align_mol $ref_id $m $align_sel
    }
    return $m
}

"""

VMD_FOOTER = r"""
display resetview
# Optional: render a high-quality image of the current view
# render TachyonInternal "msm_metastable_states.tga"
puts "MSM structures loaded. Show/hide molecules with the D column of the VMD Main window."
"""


def frames_in_cluster(dtrajs, cluster_idx):
    """(trajectory, frame) pairs of all frames assigned to a microstate."""
    chunks = []
    for t, d in enumerate(dtrajs):
        f = np.where(d == cluster_idx)[0]
        if len(f):
            chunks.append(np.column_stack([np.full(len(f), t, dtype=int), f]))
    return np.vstack(chunks) if chunks else np.empty((0, 2), dtype=int)


def centroid_frame(cluster_idx, dtrajs, tica_out, centers):
    """Frame of a microstate that is closest to its cluster center in TICA space."""
    frames = frames_in_cluster(dtrajs, cluster_idx)
    if len(frames) == 0:
        raise ValueError(f"Microstate {cluster_idx} contains no frames")
    coords = np.array([tica_out[t][f] for t, f in frames])
    dist = np.linalg.norm(coords - centers[cluster_idx], axis=1)
    k = int(np.argmin(dist))
    return (int(frames[k][0]), int(frames[k][1])), float(dist[k])


def write_vmd_script(args, outdir, states):
    """Write a Tcl script that loads all exported structures into VMD."""
    def tcl_path(p):
        return os.path.abspath(p).replace("\\", "/")

    lines = [VMD_HEADER]
    for s in states:
        cent = tcl_path(s["centroid"])
        ens = tcl_path(s["ensemble"])
        label_c = "state%d centroid (%.1f%%)" % (s["idx"], 100 * s["pop"])
        label_e = "state%d ensemble" % s["idx"]
        lines.append('set m [load_centroid "%s" "%s" %d "%s" %s "%s"]'
                     % (cent, label_c, s["color"], args.vmd_sel, args.vmd_style,
                        args.vmd_align_sel))
        lines.append('set e [load_ensemble "%s" "%s" %s "%s" %d "%s" %s "%s"]'
                     % (ens, cent, args.ensemble_format, label_e, s["color"],
                        args.vmd_sel, args.vmd_ensemble_style, args.vmd_align_sel))
        if not args.vmd_show_ensembles:
            lines.append("mol off $e")
        lines.append("")
    lines.append(VMD_FOOTER)

    script = os.path.join(outdir, "visualize_msm.vmd")
    with open(script, "w") as fh:
        fh.write("\n".join(lines))
    log.info("VMD script written: %s", script)
    return script


def export_for_vmd(args, msm, cluster, dtrajs, tica_out, src, trajs, pops):
    """
    For every PCCA+ metastable state write
      * a centroid structure: frame closest to the center of its most populated microstate
      * an ensemble of structures sampled from the metastable-state distribution
    plus a CSV with the origin of every structure and a VMD script to view them.
    """
    outdir = os.path.abspath(os.path.join(args.outdir, "vmd"))
    os.makedirs(outdir, exist_ok=True)
    kw = {"image_molecules": True} if args.image_molecules else {}

    samples = msm.sample_by_distributions(msm.metastable_distributions, args.n_samples)
    states, centroid_rows, ensemble_rows = [], [], []

    for i, active_idx in enumerate(msm.metastable_sets):
        active_idx = np.asarray(active_idx)
        top_active = int(active_idx[np.argmax(msm.pi[active_idx])])
        top_micro = int(msm.active_set[top_active])  # index into cluster centers / dtrajs
        (t, f), dist = centroid_frame(top_micro, dtrajs, tica_out, cluster.clustercenters)

        cent_file = os.path.join(outdir, "state%d_centroid.pdb" % i)
        pyemma.coordinates.save_traj(src, np.array([[t, f]]), outfile=cent_file, **kw)

        ens_file = os.path.join(outdir, "state%d_ensemble.%s" % (i, args.ensemble_format))
        pyemma.coordinates.save_traj(src, samples[i], outfile=ens_file, **kw)
        log.info("State %d: centroid -> %s | %d ensemble frames -> %s",
                 i, cent_file, len(samples[i]), ens_file)

        centroid_rows.append([i, "%.4f" % pops[i], len(active_idx), top_micro,
                              trajs[t], t, f, "%.4f" % dist])
        for tt, ff in samples[i]:
            ensemble_rows.append([i, trajs[int(tt)], int(tt), int(ff)])
        states.append({"idx": i, "pop": pops[i], "centroid": cent_file, "ensemble": ens_file,
                       "color": VMD_COLOR_IDS[i % len(VMD_COLOR_IDS)]})

    with open(os.path.join(outdir, "centroid_frames.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metastable_state", "population", "n_microstates", "microstate",
                    "trajectory_file", "trajectory_index", "frame", "distance_to_center"])
        w.writerows(centroid_rows)
    with open(os.path.join(outdir, "ensemble_frames.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metastable_state", "trajectory_file", "trajectory_index", "frame"])
        w.writerows(ensemble_rows)

    script = write_vmd_script(args, outdir, states)
    if args.launch_vmd:
        exe = shutil.which(args.vmd_exe)
        if exe is None:
            log.warning("VMD executable '%s' not found. Open manually:  vmd -e %s",
                        args.vmd_exe, script)
        else:
            subprocess.Popen([exe, "-e", script])
    else:
        log.info("View the structures with:  vmd -e %s", script)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    np.random.seed(SEED)

    trajs = []
    for pattern in args.trajs:
        trajs.extend(sorted(glob.glob(pattern)) or [pattern])
    log.info("Found %d trajectory file(s)", len(trajs))
    log.info("PyEMMA version: %s", pyemma.__version__)

    # 1. featurization
    feat, src, data, names = featurize(args, trajs)

    # 2. TICA
    tica, tica_out, tica_cat = run_tica(args, src, data)

    # 3. clustering: scan and choose the number of cluster centers
    its_lags = resolve_its_lags(args, tica_out)
    cluster = select_clusters(args, tica_out, its_lags)
    dtrajs = cluster.dtrajs

    # 4. implied timescales -> MSM lag time (args.lag is resolved here)
    run_its(args, dtrajs, its_lags)
    if args.stop_after_its:
        write_parameters(args)
        log.info("Stopped after the ITS step. Inspect %s and re-run with --lag <frames>.",
                 os.path.join(args.outdir, "04_implied_timescales.png"))
        return

    # 5-6. MSM and validation
    msm = estimate_msm(args, dtrajs)
    validate_msm(args, msm, dtrajs)

    # 7. Bayesian MSM
    bmsm = run_bayesian_msm(args, dtrajs)

    # 8. PCCA+
    pops = run_pcca(args, msm, cluster, dtrajs, tica_cat)

    # 9. free energy landscape
    plot_free_energy(args, msm, cluster, tica_cat)

    # 10. kinetics
    run_kinetics(args, msm)

    # 11. save everything
    save_results(args, msm, bmsm, cluster, tica)

    # 12. representative structures + VMD script
    export_for_vmd(args, msm, cluster, dtrajs, tica_out, src, trajs, pops)
    log.info("Done.")


if __name__ == "__main__":
    main()
