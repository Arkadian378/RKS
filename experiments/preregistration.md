# Pre-registration of thresholds (fill in and commit BEFORE running the main sweeps)

Date fixed: ____-__-__ (commit hash: ________)

The thresholds below are copied from Section 11 of the proposal. Change them here, not after seeing results.

## Protocol
- Seeds: 5 per configuration (10 for the main results). Evaluation seeds: training seed + 10000 (fixed in code).
- Statistic: IQM over seeds with 95% percentile bootstrap CI (`scripts/analyze.py`).
- Equal budget: same number of environment steps (________ M) and same hyperparameter search budget for every method.
- Bandwidth: 6 numbers per agent per round, K = ___ rounds, for every method with communication.
- Calibration error for the "calib" cells: ___ deg, ___ cm, drawn once per seed (`calib_mode=fixed`).

## Hypotheses tested by the 2x2 grid (`scripts/sweep.py --plan grid`)
| ID | Prediction | Falsified if |
|---|---|---|
| H1 | Prior + residual reaches ___% success (proposal: 70%) with at least ___% (proposal: 30%) fewer env steps than the best baseline | 95% CIs of the IQM overlap |
| H2 | Random frames: CommNet/GCN do not beat no-comm; GAT loses at least ___ points (proposal: 20); the sheaf loses at most ___ points (proposal: 5) | the sheaf degrades as much as the baselines |
| R1 (new) | With the calibration error, prior + residual beats prior only (A2) by at least ___ points of success, and the residual recovers eps within ___ deg and ___ mm | success CIs overlap, or the recovery error stays near the size of eps |

## Screening (`scripts/sweep.py --plan screen`)
Exploratory, 3 seeds, no hypothesis test. A choice moves to the full comparison if its IQM success differs from
the reference by more than ___ points with non-overlapping CIs.
