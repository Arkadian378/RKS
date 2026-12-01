| Frames | Calibration | Controller | Success | Peak force (N) | Mean force (N) |
|---|---|---|---|---|---|
| shared | exact | centralized oracle | 0.999 ± 0.000 | 1.6 ± 0.0 | 0.68 ± 0.01 |
| shared | exact | no communication | 0.979 ± 0.002 | 27.4 ± 0.1 | 16.19 ± 0.04 |
| shared | exact | sheaf, nominal maps, K=1 (normalized) | 0.998 ± 0.000 | 5.3 ± 0.0 | 4.15 ± 0.05 |
| shared | exact | sheaf, true maps, K=1 (normalized) | 0.998 ± 0.000 | 5.3 ± 0.0 | 4.15 ± 0.05 |
| shared | exact | sheaf, nominal maps, K=2 (Euclidean) | 0.998 ± 0.001 | 10.8 ± 0.0 | 6.74 ± 0.04 |
| shared | exact | sheaf, nominal maps, K=8 (Euclidean) | 0.998 ± 0.000 | 5.6 ± 0.0 | 4.29 ± 0.02 |
| shared | 5 deg, 1 cm | centralized oracle | 0.999 ± 0.001 | 1.6 ± 0.0 | 0.71 ± 0.03 |
| shared | 5 deg, 1 cm | no communication | 0.979 ± 0.001 | 27.5 ± 0.1 | 16.17 ± 0.05 |
| shared | 5 deg, 1 cm | sheaf, nominal maps, K=1 (normalized) | 0.579 ± 0.211 | 39.1 ± 5.5 | 25.76 ± 2.99 |
| shared | 5 deg, 1 cm | sheaf, true maps, K=1 (normalized) | 0.998 ± 0.001 | 5.3 ± 0.1 | 4.24 ± 0.06 |
| shared | 5 deg, 1 cm | sheaf, nominal maps, K=2 (Euclidean) | 0.637 ± 0.208 | 38.1 ± 6.1 | 24.94 ± 3.59 |
| shared | 5 deg, 1 cm | sheaf, nominal maps, K=8 (Euclidean) | 0.585 ± 0.211 | 39.0 ± 5.5 | 25.69 ± 2.99 |
| random | exact | centralized oracle | 0.999 ± 0.000 | 1.6 ± 0.0 | 0.68 ± 0.01 |
| random | exact | no communication | 0.979 ± 0.001 | 27.5 ± 0.2 | 16.26 ± 0.12 |
| random | exact | sheaf, nominal maps, K=1 (normalized) | 0.998 ± 0.000 | 5.4 ± 0.0 | 4.23 ± 0.03 |
| random | exact | sheaf, true maps, K=1 (normalized) | 0.998 ± 0.000 | 5.4 ± 0.0 | 4.23 ± 0.03 |
| random | exact | sheaf, nominal maps, K=2 (Euclidean) | 0.998 ± 0.000 | 12.2 ± 0.1 | 7.45 ± 0.04 |
| random | exact | sheaf, nominal maps, K=8 (Euclidean) | 0.998 ± 0.001 | 6.3 ± 0.1 | 4.57 ± 0.04 |
| random | 5 deg, 1 cm | centralized oracle | 0.999 ± 0.001 | 1.6 ± 0.0 | 0.71 ± 0.03 |
| random | 5 deg, 1 cm | no communication | 0.978 ± 0.002 | 27.4 ± 0.1 | 16.17 ± 0.07 |
| random | 5 deg, 1 cm | sheaf, nominal maps, K=1 (normalized) | 0.577 ± 0.215 | 39.0 ± 5.5 | 25.73 ± 2.99 |
| random | 5 deg, 1 cm | sheaf, true maps, K=1 (normalized) | 0.998 ± 0.000 | 5.4 ± 0.1 | 4.26 ± 0.06 |
| random | 5 deg, 1 cm | sheaf, nominal maps, K=2 (Euclidean) | 0.637 ± 0.200 | 38.3 ± 6.0 | 25.04 ± 3.52 |
| random | 5 deg, 1 cm | sheaf, nominal maps, K=8 (Euclidean) | 0.591 ± 0.212 | 38.8 ± 5.7 | 25.61 ± 3.16 |

3 seeds x 512 parallel envs x 240 steps per cell; mean ± std over seeds. Force limit 50 N. Wall time 392 s.
