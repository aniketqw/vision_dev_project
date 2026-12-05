## E3: dev gain (points) of the first action each policy chose

| case | rules | VLM | fixed | best card in library |
|---|---|---|---|---|
| blur | blur-gaussian-aug-torchvision (+12.60) | blur-gaussian-aug-torchvision (+12.60) | none-crop-flip-aug (-10.15) | blur-gaussian-aug-torchvision (+12.60) |
| jpeg | jpeg-pil-roundtrip-aug (+0.72) | jpeg-pil-roundtrip-aug (+0.72) | none-crop-flip-aug (-4.42) | none-train-longer-cosine (+1.58) |
| label_noise | none-bn-wider-cnn (+0.98) | none-crop-flip-aug (+0.38) | none-crop-flip-aug (+0.38) | none-train-longer-cosine (+2.92) |
| noise | noise-gaussian-aug (+20.77) | noise-gaussian-aug (+20.77) | none-crop-flip-aug (-7.05) | noise-gaussian-aug (+20.77) |
| overfit | none-crop-flip-aug (-0.62) | none-label-smoothing (-0.90) | none-crop-flip-aug (-0.62) | none-bn-wider-cnn (+1.87) |
| undertrained | none-train-longer-cosine (+11.90) | none-train-longer-cosine (+11.90) | none-crop-flip-aug (-6.15) | none-train-longer-cosine (+11.90) |

mean first-choice gain, rules: +7.73

mean first-choice gain, vlm: +7.58

mean first-choice gain, fixed: -4.67

## E4: training runs until dev gain >= 2.0 points (budget 8; '-' = not reached)

| case | reachable | sweep | copilot (rules) | copilot (VLM) |
|---|---|---|---|---|
| blur | True | 5 | 1 | 1 |
| jpeg | False | - | - | - |
| label_noise | True | 3 | 7 | 7 |
| noise | True | 5 | 1 | 1 |
| overfit | False | - | - | - |
| undertrained | True | 3 | 1 | 1 |

rules copilot: 26 runs vs sweep 32 (failures counted at the budget): reduction 19% (target in the original plan: 30%)

vlm copilot: 26 runs vs sweep 32 (failures counted at the budget): reduction 19% (target in the original plan: 30%)

mean training time per run: 84 s