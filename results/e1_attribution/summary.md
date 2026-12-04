## simplecnn

| arm | seeds | params | test accuracy (%) | dev accuracy (%) | train s/run |
|---|---|---|---|---|---|
| original, 3 epochs | 3 | 620,362 | 70.47 ± 1.30 | 70.17 ± 1.30 | 38 |
| original, 15 epochs, constant LR | 3 | 620,362 | 75.69 ± 0.81 | 75.37 ± 0.50 | 191 |
| original, 15 epochs, cosine | 3 | 620,362 | 78.05 ± 0.19 | 77.99 ± 0.88 | 193 |
| widened 2x, cosine | 3 | 1,422,218 | 78.79 ± 0.61 | 78.90 ± 0.19 | 192 |
| BatchNorm only, cosine | 3 | 620,810 | 80.48 ± 0.15 | 80.69 ± 0.62 | 232 |
| widened 2x + BatchNorm, cosine | 3 | 1,423,114 | 81.67 ± 0.63 | 82.02 ± 0.59 | 231 |

Paired differences in test accuracy (points, same seed in both arms):

| step | n | mean ± std | per seed |
|---|---|---|---|
| duration (a1 - a0) | 3 | +5.22 ± 0.59 | +4.80, +4.97, +5.90 |
| schedule (a2 - a1) | 3 | +2.36 ± 0.71 | +2.64, +1.55, +2.88 |
| widening (a3 - a2) | 3 | +0.74 ± 0.65 | +1.07, -0.01, +1.17 |
| BatchNorm (a4 - a2) | 3 | +2.44 ± 0.20 | +2.44, +2.24, +2.63 |
| widening + BatchNorm (a5 - a2) | 3 | +3.63 ± 0.68 | +3.95, +2.85, +4.08 |
| everything (a5 - a0) | 3 | +11.21 ± 1.75 | +11.39, +9.37, +12.86 |

## vgg

| arm | seeds | params | test accuracy (%) | dev accuracy (%) | train s/run |
|---|---|---|---|---|---|
| original, 3 epochs | 3 | 76,890 | 58.71 ± 0.07 | 57.87 ± 0.43 | 50 |
| original, 15 epochs, constant LR | 3 | 76,890 | 74.25 ± 0.52 | 73.71 ± 0.81 | 246 |
| original, 15 epochs, cosine | 3 | 76,890 | 72.69 ± 0.90 | 72.73 ± 0.71 | 243 |
| widened 2x, cosine | 3 | 295,914 | 78.60 ± 0.74 | 77.97 ± 0.45 | 250 |
| BatchNorm only, cosine | 3 | 77,338 | 81.09 ± 0.47 | 80.61 ± 0.40 | 341 |
| widened 2x + BatchNorm, cosine | 3 | 296,810 | 84.88 ± 0.52 | 84.57 ± 0.48 | 344 |

Paired differences in test accuracy (points, same seed in both arms):

| step | n | mean ± std | per seed |
|---|---|---|---|
| duration (a1 - a0) | 3 | +15.55 ± 0.52 | +16.14, +15.30, +15.20 |
| schedule (a2 - a1) | 3 | -1.56 ± 0.40 | -1.14, -1.93, -1.61 |
| widening (a3 - a2) | 3 | +5.91 ± 1.61 | +4.05, +6.93, +6.75 |
| BatchNorm (a4 - a2) | 3 | +8.40 ± 1.00 | +7.29, +8.67, +9.24 |
| widening + BatchNorm (a5 - a2) | 3 | +12.18 ± 0.58 | +11.56, +12.28, +12.71 |
| everything (a5 - a0) | 3 | +26.17 ± 0.47 | +26.56, +25.65, +26.30 |
