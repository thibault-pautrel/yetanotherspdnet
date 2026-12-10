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
  Same test trials as `train_bnci.py`.
- `tune_bnci_domain.py`: one batch norm per subject, bias per subject (and shared with `--shared`): learning rate,
  then alpha (ADA, SQRT), tuned on two seeds by validation accuracy, then 10 final seeds.
- `summarize_bnci.py`, `summarize_bnci_domain.py`, `summarize_bnci_tuned.py`: test accuracy per subject and over
  subjects.

```
cd eeg
python export_bnci.py
python train_bnci.py --jobs 6
python train_bnci_domain.py --jobs 6
python summarize_bnci.py
python summarize_bnci_domain.py
python tune_bnci_domain.py --jobs 2 --shared
python summarize_bnci_tuned.py
```
