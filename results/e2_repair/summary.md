## simplecnn: repair = blur augmentation, seeds [0, 1, 2]

baseline blur-set accuracy 49.29, repaired 70.21; baseline clean 79.33, repaired 76.57

| quantity | mean ± std | per seed |
|---|---|---|
| target gain (points) | +20.92 ± 1.05 | +20.56, +20.10, +22.10 |
| clean change (points) | -2.77 ± 0.80 | -2.70, -3.60, -2.00 |
| noise (other kind) change | +11.28 ± 0.92 | +12.28, +11.08, +10.48 |
| pixelate (other kind) change | +9.82 ± 2.07 | +7.92, +9.52, +12.02 |
| jpeg (other kind) change | +1.31 ± 0.46 | +1.78, +0.86, +1.30 |

Pre-registered criterion (gain >= 1.0, clean loss <= 0.5): **NOT MET** (gain +20.92, clean -2.77).

## vgg: repair = blur augmentation, seeds [0, 1, 2]

baseline blur-set accuracy 41.46, repaired 64.28; baseline clean 73.83, repaired 70.03

| quantity | mean ± std | per seed |
|---|---|---|
| target gain (points) | +22.82 ± 0.31 | +22.90, +23.08, +22.48 |
| clean change (points) | -3.80 ± 0.61 | -3.50, -3.40, -4.50 |
| noise (other kind) change | +11.29 ± 3.69 | +13.72, +13.10, +7.04 |
| pixelate (other kind) change | +10.83 ± 4.84 | +15.32, +11.48, +5.70 |
| jpeg (other kind) change | +2.64 ± 1.51 | +3.44, +3.58, +0.90 |

Pre-registered criterion (gain >= 1.0, clean loss <= 0.5): **NOT MET** (gain +22.82, clean -3.80).
