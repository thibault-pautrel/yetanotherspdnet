# Batch norms on motor-imagery EEG, new subjects: BNCI2014_001, PhysionetMI

One SPDNet per data set, `[BiMap -> BN -> ReEig] -> LogEig -> Linear`, tested on subjects absent from the training. Two
scopes: one batch norm per subject (`subject`, by default: own statistics, shared biases), or a common one (`pool`).

| Arm (`-AI`, `-SKL`) | Normalization after the mean | Bias |
|---|---|---|
| `NONE` | no batch norm | |
| `MEAN` | none | mean |
| `SCAL` (AI) | scalar variance | mean, scalar |
| `GBWBN` (Bures-Wasserstein) | scalar variance | mean, scalar, metric |
| `DIAG` | variance of each coordinate, shrunk towards their mean (`-raw`: not shrunk) | mean, diagonal |
| `LW` | full covariance, Ledoit-Wolf | mean, full |
| `ADA` | full covariance with memory | mean, full |
| `SQRT` | the one of `ADA`, rank-K update of the whitening matrix, no d x d eigendecomposition | mean, full |
| `SQRTR` | `SQRT`, whitening matrix made symmetric again every 10 steps | mean, full |
| `SCALF` | scalar variance (`SCALF-SKL`: dispersion 1, `SCALF-SKL-dim`: dispersion d) | mean, full |

Options of an arm: `-after` (batch norm after ReEig), `-transport` (parallel transport instead of whitening), `-nomean`,
`-kron`. Two blocks: `SQRT-AI>SQRT-AI`. See `models.py`.

## Files

- `data.py`: export and folds, both from spdnet-datasets (`MOABBDataset`, `subject_fold_splits`).
- `models.py`: network and arms. `bn_statistics.py`: re-estimation of the statistics. `train.py`: one run.
- `study.py`: draws, confirmation, final runs of the studies. `report.py`: tables. `timing.py`: time per step.
- `condor/`: scripts for MUST. `test_mi.py`: tests.

## Protocol

The one of M. Gallet (evp4, then s2): 48 settings drawn once and shared by all the arms, SGD with momentum 0.9, constant
learning rate, no validation during training, one global scale factor, isometric vectorization. Then the 3 best settings
of each arm on 3 folds, and the best one on every fold with 3 seeds. Differences with evp4:

- beta, alpha (momenta of mbn-1-layer), theta (GBWBN) and the initial tensor bias are drawn too;
- confirmation on 3 folds before the selection, which uses the adapted validation accuracy;
- warm-up of the running statistics for every batch norm: step max(beta, 1 / b) at batch b.

`SCALF`, `ADA` and `SQRT` mix the batch (weight alpha) with a memory. `SCAL`, `DIAG` and `LW` use the batch alone. With one
batch norm per subject, a batch has at most the trials of the subject (90 on PhysionetMI).

Folds: groups of subjects of `subject_fold_splits`, 9 on BNCI2014_001 (leave-one-subject-out), 10 on PhysionetMI. The
first half of each session of a new subject (of each run type on PhysionetMI) re-estimates the statistics, without labels, and the second half is scored.
Limits: a validation subject of a fold is a test subject of another one, so the absolute accuracies are slightly
optimistic, for all the arms alike. On PhysionetMI, the 10 or 11 test subjects of a fold share their models, so the
p-values are slightly optimistic too.

With `SQRT`, a new subject takes the mean rotation Q of the training subjects (`adapted_identity`: Q = I).

Scores: `adapted_*` (after this adaptation), `source_*` (statistics of the training subjects, scope `pool`).

## Known subjects

Study `known`, as the group batch norms of M. Gallet on CI4R: the test trials come from the training subjects.

- Scopes: `known_subject`, one batch norm per subject with its own statistics and biases; `known_pool`, a single one;
  `known_shared`, own statistics and shared biases (with `--scopes`).
- Folds: the trials of each (subject, session, class), in recording order, are cut into 5 contiguous blocks. Block k is
  tested, block k + 1 is for validation.
- Batches of one subject, of exactly min(batch, trials of the subject) trials, 64 at most.
- Score: `source_batches`, statistics re-estimated by batches on the training trials. `source_running` (moving averages) and
  `source_tensor` (tensor only re-estimated) are given too.
- Selection: 48 draws; for each test fold, the 3 best ones on the folds whose validation trials are not tested, on all these
  folds with 3 seeds; the best mean is tested. No score of the tested trials is used.

Study `controls`, after `known`: is the gain of the own biases the one of a classifier fitted to each subject? One linear
classifier per subject (`-head`) without full bias, and own statistics with shared biases (`known_shared`).

Differences with his study: accuracy instead of macro F1 (balanced classes); alpha, beta, theta and the initial bias are drawn;
the folds of the draws are balanced; warm-up of the running statistics; random batches in the re-estimation instead of the
order of the file; tests on the 9 subjects instead of the 5 folds.

## On MUST

```bash
bash condor/setup.sh                                  # once, on the user interface
source condor/env.sh
python data.py --out $MBN_DATA                        # once
MBN_STEPS=50 MBN_RESULTS=$MBN_RESULTS/trial bash condor/submit.sh main BNCI2014_001 --arms MEAN-AI SQRT-AI
bash condor/timing.sh --flash --steps 20               # time per step, 3 jobs with all the arms. --gpu: CPU or GPU?
bash condor/submit.sh main BNCI2014_001               # --gpu: on GPUs, --flash: at once, 1 hour at most per run
python study.py status main --dataset BNCI2014_001    # progress
python report.py main --dataset BNCI2014_001 --out reports
```

Known subjects: `submit.sh known BNCI2014_001 --flash`, `study.py status known ...`, `report.py known ...`.

The other studies: `placement`, `transport`, `options`, and `momentum` after `main --scopes pool`. `--scopes pool`: common batch norm.
`--arms`: some arms only. The score of the draws is relative to the mean of the arms of the study: keep the same list of
arms until its end.

Other data sets: an `.npz` with `triangles`, `n_channels`, `labels`, `subjects` and `sessions` in `$MBN_DATA`, an entry in
`DATASETS` (`data.py`) and in `SIZES` (`study.py`).
