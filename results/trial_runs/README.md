# Trial MAPPO runs (smoke level, NOT a result)

One seed, 5M environment steps, 1024 envs, `--frames local`, exact calibration, default hyperparameters,
4 CPU cores shared by the two runs (about 9 minutes each). Final evaluation: 1024 episodes, deterministic actions.

| comm | Success | Failed | Final position error (cm) | Final rotation error (deg) | Peak force (N) | Mean force (N) |
|---|---|---|---|---|---|---|
| sheaf | 0.009 | 0.002 | 5.6 | 5.0 | 19.9 | 13.7 |
| none | 0.000 | 0.010 | 10.6 | 10.0 | 33.7 | 30.7 |

Initial goal distance: 4.5-15 cm and 6-20 deg. What this shows: the pipeline trains end to end; after 5M steps the
sheaf policy has started to move the object towards the goal with low internal force, while the no-communication
policy has not moved it and keeps a higher internal force. 5M steps is far from convergence (the sweeps default to
20M). Also visible: with exact calibration the learned residual drifted to about 14 mm in translation (it should stay
at zero), i.e. the identifiability risk of the proposal; see `--lambda-xi`, `--freeze-xi-iters`, `--actor`.
