## Imagenette-128: 18 cases (6 visual-fault, 12 other)

### all cases: mean first-choice dev gain (points), 95% bootstrap CI

| policy | mean | 95% CI |
|---|---|---|
| rules | +7.66 | [+2.66, +13.33] |
| rules_stats | +10.45 | [+5.05, +16.06] |
| vlm | +7.56 | [+2.80, +13.08] |
| fixed | -2.62 | [-4.06, -1.29] |

| paired difference | mean | 95% CI | reading |
|---|---|---|---|
| vlm-rules | -0.09 | [-0.61, +0.28] | not distinguishable |
| vlm-rules_stats | -2.88 | [-7.01, +0.06] | not distinguishable |
| rules-fixed | +10.28 | [+4.80, +16.50] | better |
| vlm-fixed | +10.19 | [+4.81, +16.03] | better |
| rules_stats-rules | +2.79 | [+0.00, +7.10] | not distinguishable |

### visual cases: mean first-choice dev gain (points), 95% bootstrap CI

| policy | mean | 95% CI |
|---|---|---|
| rules | -1.28 | [-2.61, -0.03] |
| rules_stats | +7.08 | [-1.28, +15.76] |
| vlm | -0.92 | [-1.85, -0.08] |
| fixed | -2.00 | [-3.51, -0.56] |

| paired difference | mean | 95% CI | reading |
|---|---|---|---|
| vlm-rules | +0.36 | [-0.05, +0.93] | not distinguishable |
| vlm-rules_stats | -8.01 | [-17.20, +0.52] | not distinguishable |
| rules-fixed | +0.72 | [+0.00, +2.15] | not distinguishable |
| vlm-fixed | +1.08 | [+0.05, +2.43] | better |
| rules_stats-rules | +8.37 | [+0.00, +17.50] | not distinguishable |

### other cases: mean first-choice dev gain (points), 95% bootstrap CI

| policy | mean | 95% CI |
|---|---|---|
| rules | +12.13 | [+5.65, +18.95] |
| rules_stats | +12.13 | [+5.74, +19.02] |
| vlm | +11.81 | [+5.55, +18.51] |
| fixed | -2.93 | [-4.91, -1.15] |

| paired difference | mean | 95% CI | reading |
|---|---|---|---|
| vlm-rules | -0.32 | [-0.94, +0.00] | not distinguishable |
| vlm-rules_stats | -0.32 | [-0.94, +0.00] | not distinguishable |
| rules-fixed | +15.06 | [+7.87, +22.40] | better |
| vlm-fixed | +14.74 | [+7.79, +21.85] | better |
| rules_stats-rules | +0.00 | [+0.00, +0.00] | not distinguishable |

### runs until dev gain >= 2.0 (budget 11); 14 of 18 cases reachable

- all, rules_vs_sweep: 94.0 vs 115.0 runs: reduction 18% [0%, 41%]
- all, vlm_vs_sweep: 94.0 vs 115.0 runs: reduction 18% [0%, 41%]
- all, rules_vs_sweep_random: 94.0 vs 97.4 runs: reduction 4% [-16%, 25%]
- all, vlm_vs_sweep_random: 94.0 vs 97.4 runs: reduction 4% [-17%, 24%]
- visual, rules_vs_sweep: 39.0 vs 35.0 runs: reduction -11% [-27%, 14%]
- visual, vlm_vs_sweep: 39.0 vs 35.0 runs: reduction -11% [-27%, 11%]
- visual, rules_vs_sweep_random: 39.0 vs 26.2 runs: reduction -49% [-87%, -3%]
- visual, vlm_vs_sweep_random: 39.0 vs 26.2 runs: reduction -49% [-85%, -6%]
- other, rules_vs_sweep: 55.0 vs 80.0 runs: reduction 31% [10%, 60%]
- other, vlm_vs_sweep: 55.0 vs 80.0 runs: reduction 31% [10%, 60%]
- other, rules_vs_sweep_random: 55.0 vs 71.2 runs: reduction 23% [9%, 47%]
- other, vlm_vs_sweep_random: 55.0 vs 71.2 runs: reduction 23% [10%, 48%]