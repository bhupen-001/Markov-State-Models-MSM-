# MSM construction with PyEMMA

A single-script pipeline covering every standard step of Markov state model (MSM) construction with [PyEMMA 2](http://emma-project.org), ending with representative structures ready to open in VMD.

## Pipeline

1. Featurization (see table below) with optional VAMP-2 feature selection
2. TICA dimensionality reduction
3. k-means discretization with data-driven choice of the number of cluster centers
4. Implied timescales (ITS): plotted and used to determine the MSM lag time
5. MSM estimation
6. Validation: VAMP-2 cross-validation and Chapman–Kolmogorov test
7. Bayesian MSM with confidence intervals
8. PCCA+ coarse-graining into metastable states
9. Free energy landscape
10. MFPT and Transition Path Theory
11. Saving models and arrays
12. Representative structures + VMD script

## Features (`--features`)

| Name | Description |
|---|---|
| `backbone_torsions` | cos/sin of φ, ψ, ω |
| `sidechain_torsions` | cos/sin of χ angles |
| `ca_distances` | all Cα–Cα distances (sequence separation ≥ `--min-seq-sep`) |
| `distances` | distances between atoms chosen with `--distance-sel` (all pairs within the selection) or between `--distance-sel` and `--distance-sel2` |
| `residue_mindist` | minimum residue–residue distances (`--residue-scheme`, `--min-seq-sep`) |
| `residue_contacts` | binary residue–residue contacts (`--contact-cutoff`, nm) |
| `rmsd_to_ref` | minimum RMSD to `--ref-structure` (same atoms/order as the topology) |
| `radius_of_gyration` | radius of gyration |
| `custom` | your own features, see below |

Selections use [mdtraj syntax](https://mdtraj.org/1.9.8/atom_selection.html), e.g. `"name CA"`, `"resid 10 to 40 and name CA"`, `"backbone"`.
Feature names can be combined: `--features backbone_torsions residue_mindist`. With `--select-features`, each listed feature and their combination are scored with VAMP-2 and the best is used.

Pairwise-distance features can be very high-dimensional. Use `--min-seq-sep`, smaller selections, or `--stream` for large systems.

### Custom features

Copy `custom_features_example.py`, edit `add_features(feat)`, and run:

```bash
python msm_pipeline.py --topology protein.pdb --trajs "traj/*.xtc" \
    --features backbone_torsions custom \
    --custom-features my_features.py
```

`feat` is the PyEMMA featurizer, so every `feat.add_*` method works. Functions added with `feat.add_custom_func(func, dim, ...)` receive an `mdtraj.Trajectory` and must return an array of shape `(n_frames, dim)`. The file is executed as Python, so only use files you trust.

## Installation

```bash
conda create -n msm python=3.10
conda activate msm
conda install -c conda-forge pyemma
# or: pip install -r requirements.txt
```

## Usage

```bash
python msm_pipeline.py \
    --topology protein.pdb \
    --trajs "traj/*.xtc" \
    --features backbone_torsions residue_mindist \
    --dt 0.1 --unit ns \
    --tica-lag 10 \
    --n-clusters auto --lag auto --n-metastable 4 \
    --outdir msm_results
```

Run `python msm_pipeline.py -h` for all options.

## Choosing the number of clusters and the lag time

Both choices are made from plots, and the pipeline reports its suggestions in the log. **Always look at the figures** before trusting an automatic choice.

### Number of cluster centers (`--n-clusters auto`)

The TICA space is clustered with several k (default 10, 25, 50, 100, 200, 400, 800; change with `--scan-clusters`). Results go to `03_cluster_number_selection.png`, `03_its_vs_number_of_clusters.png` and `cluster_scan.csv`:

| Criterion | What it shows |
|---|---|
| Elbow method | mean squared distance of frames to their cluster center (k-means error) vs k; the elbow is the point farthest from the line joining the first and last point. This curve decreases with every k, so the elbow is only a rough guide. |
| VAMP-2 score | cross-validated VAMP-2 score of an MSM on each discretization. `--cluster-criterion vamp2` (default) picks the smallest k within one standard deviation of the best score. |
| Connectivity | fraction of counts in the largest connected set; a drop warns that k is too large for the data. |
| ITS vs k | implied timescales for every k; once they stop changing with k, the discretization is fine enough. |

Use `--cluster-criterion elbow` to select by the elbow instead, or give a number (`--n-clusters 200`) to skip the selection (add `--scan-clusters ...` to still get the diagnostic plots).

### Lag time from the implied timescales (`--lag auto`)

`04_implied_timescales.png` and `implied_timescales.csv` show the implied timescales as a function of the lag time (left) and how much they change between consecutive lag times (right). The MSM lag time should be where the slowest timescales level off, but not later than necessary, because longer lag times reduce the time resolution.

With `--lag auto` the first lag time is selected for which the slowest `--n-metastable - 1` timescales are slower than the lag time and change by less than `--its-tol` (default 10%) over `--its-stable-steps` (default 2) consecutive lag steps. If no plateau is found, a warning is printed. The log also reports how many processes are resolved at the chosen lag, which guides `--n-metastable` (resolved processes + 1).

Recommended two-stage workflow:

```bash
# 1) features, TICA, cluster scan and ITS plot only
python msm_pipeline.py --topology protein.pdb --trajs "traj/*.xtc" --dt 0.1 --unit ns --stop-after-its
#    -> inspect 03_*.png and 04_implied_timescales.png

# 2) full pipeline with the numbers you chose
python msm_pipeline.py --topology protein.pdb --trajs "traj/*.xtc" --dt 0.1 --unit ns \
    --n-clusters 200 --lag 20 --n-metastable 4
```

Control the tested lag times with `--its-lags 1 2 5 10 20 50 100` (frames); `--its-errors none` makes the ITS much faster by skipping the Bayesian error bars. The resolved choices are stored in `run_parameters.json`. Afterwards check the Chapman–Kolmogorov test (`06_chapman_kolmogorov_test.png`).

## Example: alanine dipeptide

`examples/alanine_dipeptide/` downloads the [mdshare](https://markovmodel.github.io/mdshare/ALA2) data set (3 × 250 ns, 1 ps frames) and runs the whole pipeline:

```bash
pip install mdshare
cd examples/alanine_dipeptide
python run_example.py --stage its    # cluster scan + ITS plot
python run_example.py                # full pipeline
```

See `examples/alanine_dipeptide/README.md` for the settings.

## Representative structures and VMD

For each PCCA+ metastable state the pipeline writes to `msm_results/vmd/`:

- `state<i>_centroid.pdb`: the frame closest to the cluster center of the state's most populated microstate
- `state<i>_ensemble.<pdb|dcd|xtc>`: `--n-samples` structures sampled from the state's distribution
- `centroid_frames.csv`, `ensemble_frames.csv`: source trajectory file and frame of every structure
- `visualize_msm.vmd`: Tcl script that loads everything, superposes all structures (`--vmd-align-sel`), and colors each state

```bash
vmd -e msm_results/vmd/visualize_msm.vmd      # or add --launch-vmd to the pipeline
```

Ensembles are hidden on load (toggle them with the **D** column in the VMD Main window, or use `--vmd-show-ensembles`). Use `--vmd-sel`, `--vmd-style` and `--vmd-ensemble-style` to change what is drawn, and `--image-molecules` to make molecules whole (needs unit-cell information).
The default alignment selection `name CA` assumes a protein; change `--vmd-align-sel` for other systems.

## Other output

Figures (`*.png`), CSV tables (`implied_timescales.csv`, `cluster_scan.csv`) and saved models/arrays (`msm.pyemma`, `bayesian_msm.pyemma`, `tica.pyemma`, `cluster.pyemma`, `dtrajs.npz`, `run_parameters.json`, ...). Reload a model with:

```python
import pyemma
msm = pyemma.load("msm_results/msm.pyemma", model_name="msm")
```

## Citation

Scherer et al., *PyEMMA 2: A Software Package for Estimation, Validation, and Analysis of Markov Models*, J. Chem. Theory Comput. 11, 5525 (2015).
