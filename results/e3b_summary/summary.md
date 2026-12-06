## E3b over 18 cases: mean dev gain (points) of the first action, 95% bootstrap CI

| policy | mean gain | 95% CI |
|---|---|---|
| rules | +7.85 | [+4.47, +11.33] |
| vlm | +7.10 | [+3.90, +10.46] |
| fixed | -3.63 | [-5.25, -2.07] |

| paired difference | mean | 95% CI | reading |
|---|---|---|---|
| vlm-rules | -0.75 | [-1.72, +0.05] | not distinguishable |
| rules-fixed | +11.48 | [+6.66, +16.21] | better |
| vlm-fixed | +10.73 | [+6.29, +15.35] | better |

VLM chose a different first action than rules in 20% of case-runs.

## E4b: runs until dev gain >= 2.0 (budget 8), 14 of 18 cases reachable

- copilot (rules): 62.0 runs vs sweep 86: reduction 28% [2%, 53%]; 30% target met: False
- copilot (vlm): 63.0 runs vs sweep 86: reduction 27% [6%, 48%]; 30% target met: False