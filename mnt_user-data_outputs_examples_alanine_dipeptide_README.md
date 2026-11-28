# Example: alanine dipeptide

Small, fast test system for the pipeline. The data come from [mdshare](https://markovmodel.github.io/mdshare/ALA2):
3 independent explicit-solvent simulations of 250 ns each (AMBER ff-99SB-ILDN, 300 K), water removed, **one frame every 1 ps** (3 × 250,000 frames).
The data are downloaded on demand and are not part of this repository (`data/` is git-ignored).

```bash
pip install mdshare            # or: conda install -c conda-forge mdshare
cd examples/alanine_dipeptide

python run_example.py --stage its   # 1) features, TICA, cluster scan, ITS plot
# inspect results/03_cluster_number_selection.png, results/03_its_vs_number_of_clusters.png
# and results/04_implied_timescales.png

python run_example.py               # 2) full pipeline (lag detected automatically)
python run_example.py --lag 10      #    ... or with a lag time chosen from the ITS plot
```

Extra arguments are passed on to `msm_pipeline.py`, e.g. `--its-errors none` for a much faster ITS plot.

## Settings used

| Setting | Value | Why |
|---|---|---|
| features | `backbone_torsions` (cos/sin of φ, ψ) | the two slow degrees of freedom of alanine dipeptide |
| `--dt 1 --unit ps` | 1 ps | frame spacing of the data |
| `--tica-lag 3` | 3 frames | same TICA lag as in the PyEMMA tutorial |
| `--cluster-stride 10` | every 10th frame for k-means | speed |
| `--n-clusters auto` | scan 10 … 800 centers | see `03_*` figures |
| `--lag auto` | plateau of the ITS | see `04_implied_timescales.png` |
| `--n-metastable 4` | 4 | three slow processes + 1 |

## What to expect

For this data set the PyEMMA tutorial
([03 – MSM estimation and validation](https://emma-project.imp.fu-berlin.de/latest/tutorials/notebooks/03-msm-estimation-and-validation.html))
reports three resolved processes with implied timescales that are flat from a lag time of about 10 ps, that 200 k-means centers are sufficient for converged timescales, and uses four metastable states for the Chapman–Kolmogorov test.
Your numbers from this pipeline can differ slightly (different features/TICA, cluster-selection rule), but the ITS plot should show the same picture: three slow processes that level off at a lag time of roughly 10 ps.
