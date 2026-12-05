## simplecnn

| arm | seeds | params | test accuracy (%) | dev accuracy (%) | train s/run |
|---|---|---|---|---|---|
| original, 3 epochs | 3 | 643,492 | 30.31 ± 1.27 | 30.23 ± 0.91 | 44 |
| original, 15 epochs, constant LR | 3 | 643,492 | 40.82 ± 0.32 | 40.31 ± 0.17 | 209 |
| original, 15 epochs, cosine | 3 | 643,492 | 42.95 ± 1.13 | 42.41 ± 1.07 | 146 |
| widened 2x, cosine | 3 | 1,445,348 | 42.49 ± 0.80 | 42.15 ± 1.41 | 139 |
| BatchNorm only, cosine | 3 | 643,940 | 36.33 ± 3.39 | 36.15 ± 3.06 | 156 |
| widened 2x + BatchNorm, cosine | 3 | 1,446,244 | 28.56 ± 2.26 | 28.34 ± 2.21 | 155 |

Paired differences in test accuracy (points, same seed in both arms):

| step | n | mean ± std | per seed |
|---|---|---|---|
| duration (a1 - a0) | 3 | +10.51 ± 1.16 | +9.60, +11.81, +10.12 |
| schedule (a2 - a1) | 3 | +2.13 ± 0.90 | +2.45, +1.11, +2.82 |
| widening (a3 - a2) | 3 | -0.46 ± 1.21 | -1.45, +0.89, -0.81 |
| BatchNorm (a4 - a2) | 3 | -6.61 ± 2.27 | -6.80, -8.78, -4.26 |
| widening + BatchNorm (a5 - a2) | 3 | -14.38 ± 2.34 | -17.02, -12.55, -13.58 |
| everything (a5 - a0) | 3 | -1.75 ± 2.84 | -4.97, +0.37, -0.64 |
