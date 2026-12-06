## Imagenette-128: 18 cases (6 visual-fault, 12 other)

### all cases: mean first-choice dev gain (points), 95% bootstrap CI

| policy | mean | 95% CI |
|---|---|---|
| rules | +7.66 | [+2.66, +13.33] |
| rules_stats | +10.45 | [+5.05, +16.06] |
| vlm | +7.44 | [+2.82, +12.76] |
| fixed | -2.62 | [-4.06, -1.29] |

| paired difference | mean | 95% CI | reading |
|---|---|---|---|
| vlm-rules | -0.22 | [-1.38, +0.59] | not distinguishable |
| vlm-rules_stats | -3.00 | [-7.14, +0.17] | not distinguishable |
| rules-fixed | +10.28 | [+4.80, +16.50] | better |
| vlm-fixed | +10.06 | [+4.84, +15.75] | better |
| rules_stats-rules | +2.79 | [+0.00, +7.10] | not distinguishable |

### visual cases: mean first-choice dev gain (points), 95% bootstrap CI

| policy | mean | 95% CI |
|---|---|---|
| rules | -1.28 | [-2.61, -0.03] |
| rules_stats | +7.08 | [-1.28, +15.76] |
| vlm | -0.47 | [-1.46, +0.30] |
| fixed | -2.00 | [-3.51, -0.56] |

| paired difference | mean | 95% CI | reading |
|---|---|---|---|
| vlm-rules | +0.81 | [+0.07, +1.88] | better |
| vlm-rules_stats | -7.56 | [-17.19, +1.41] | not distinguishable |
| rules-fixed | +0.72 | [+0.00, +2.15] | not distinguishable |
| vlm-fixed | +1.53 | [+0.07, +3.28] | better |
| rules_stats-rules | +8.37 | [+0.00, +17.50] | not distinguishable |

### other cases: mean first-choice dev gain (points), 95% bootstrap CI

| policy | mean | 95% CI |
|---|---|---|
| rules | +12.13 | [+5.65, +18.95] |
| rules_stats | +12.13 | [+5.74, +19.02] |
| vlm | +11.40 | [+5.32, +18.01] |
| fixed | -2.93 | [-4.91, -1.15] |

| paired difference | mean | 95% CI | reading |
|---|---|---|---|
| vlm-rules | -0.73 | [-2.16, +0.00] | not distinguishable |
| vlm-rules_stats | -0.73 | [-2.16, +0.00] | not distinguishable |
| rules-fixed | +15.06 | [+7.87, +22.40] | better |
| vlm-fixed | +14.33 | [+7.52, +21.48] | better |
| rules_stats-rules | +0.00 | [+0.00, +0.00] | not distinguishable |

### runs until dev gain >= 2.0 (budget 11); 14 of 18 cases reachable

- all, rules_vs_sweep: 94.0 vs 115.0 runs: reduction 18% [0%, 41%]
- all, vlm_vs_sweep: 93.7 vs 115.0 runs: reduction 19% [0%, 42%]
- all, rules_vs_sweep_random: 94.0 vs 97.4 runs: reduction 4% [-16%, 25%]
- all, vlm_vs_sweep_random: 93.7 vs 97.4 runs: reduction 4% [-17%, 25%]
- visual, rules_vs_sweep: 39.0 vs 35.0 runs: reduction -11% [-27%, 14%]
- visual, vlm_vs_sweep: 38.3 vs 35.0 runs: reduction -10% [-27%, 18%]
- visual, rules_vs_sweep_random: 39.0 vs 26.2 runs: reduction -49% [-87%, -3%]
- visual, vlm_vs_sweep_random: 38.3 vs 26.2 runs: reduction -46% [-85%, 3%]
- other, rules_vs_sweep: 55.0 vs 80.0 runs: reduction 31% [10%, 60%]
- other, vlm_vs_sweep: 55.3 vs 80.0 runs: reduction 31% [9%, 60%]
- other, rules_vs_sweep_random: 55.0 vs 71.2 runs: reduction 23% [9%, 47%]
- other, vlm_vs_sweep_random: 55.3 vs 71.2 runs: reduction 22% [9%, 47%]