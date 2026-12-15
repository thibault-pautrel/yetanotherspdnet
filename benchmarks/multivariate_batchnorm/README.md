# Multivariate batch normalization: synthetic validation and EEG experiments

Names of the working note: LW = `ledoit_wolf`, ADA0 = `adaptive`, ADA = `adaptive_running`,
SQRT = `sqrt` (full modes of `BatchNormSPDMeanMultivariateVariance`). ADA and SQRT have the same
covariance estimate. SQRT computes its whitening matrix without dim x dim eigendecomposition.

## Synthetic data

- `simulate.py`: one run. Fisher vectors drawn from N(0, C*) at G*, mapped to SPD matrices by the
  return map of the layer. Records e(W) = ||W C W^T - I||_F / sqrt(d) in training and inference,
  for the full modes and the diagonal and scalar baselines.
- `run.py`: the grids, one file per run in `results/`.
  `main`: batch sizes in the three rank regimes, ill-conditioned covariance, batch-dependent means
  (10 seeds, 2000 batches). `baselines`: the diagonal and scalar baselines on the same batches.
  `alpha`: batch weight of ADA and ADA0.
- `timing.py`: CPU time of a training step and of an inference pass of the layer.
- `plot.py`: figures and LaTeX tables in `figs/`.

```
python run.py --grid main --jobs 2
python run.py --grid baselines --jobs 2 --seeds 5
python run.py --grid alpha --jobs 2 --seeds 5 --batches 1000
python timing.py
python plot.py
```

## EEG (BNCI2014_001, in `eeg/`)

- `export_bnci.py`: covariance matrices of the trials (MOABB), saved to `bnci2014_001.npz`.
- `train_bnci.py`: one SPDNet per subject, batch norm scalar, LW, ADA0, ADA or SQRT.
- `train_bnci_domain.py`: one SPDnet for all subjects, one domain per subject. Batch norm shared
  by all subjects, or `BatchNormSPDDomain` (statistics per subject, bias shared or per subject).
  Same test trials as `train_bnci.py`. Model selection and evaluation with "precise" statistics, recomputed from all
  training trials.
- `protocol_bnci.py`: the protocol of the comparison. For each arm, learning rate, then alpha (ADA, SQRT, ADAS, SCALF),
  then theta (ADAS), tuned on two seeds by validation accuracy, then 5 final seeds. One batch norm per subject with a
  bias per subject (`--scopes dom`), or one batch norm for all subjects (`--scopes pool`).
- `summarize_bnci.py`, `summarize_bnci_mbn.py`: test accuracy of `train_bnci.py` and `protocol_bnci.py`.

The scripts of the earlier tuning (`tune_bnci_domain.py`, `rerun_bnci_domain.py`, model selection with the running
statistics) are in the history of the branch, up to commit 6de14a1.

```
cd eeg
python export_bnci.py
python train_bnci.py --jobs 6
python summarize_bnci.py
python protocol_bnci.py --jobs 2 --scopes dom
python protocol_bnci.py --jobs 2 --scopes pool
python summarize_bnci_mbn.py
```

## Motor-imagery EEG, tuned comparison on HTCondor (in `mi/`)

New subjects of BNCI2014_001 and PhysionetMI, AI and SKL, with the Wasserstein batch norm as a baseline: see `mi/README.md`.
