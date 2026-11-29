# VisionDev Improvement Run: VGGStyleCNN

The fix cards retrieved by `visiondev diagnose --rag` were turned into a model and training change, then scored on the CIFAR-10 test set (same seed 0, Adam, batch size 32 for both runs).

## Applied cards

- `none-train-longer-cosine` (standard): Train for 20+ epochs with a cosine learning-rate schedule. → `{"epochs": 15, "cosine": true}`
- `none-bn-wider-cnn` (standard): Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. → `{"batchnorm": true, "width": 2.0}`

## What changed in the architecture

- widened every Conv2d by 2.0x (16 -> 32 channels in the first)
- BatchNorm2d added after 6 Conv2d layer(s)

```diff
--- original
+++ improved
@@ -1,12 +1,18 @@
-0                            Conv2d       3 -> 16, kernel 3
-2                            Conv2d       16 -> 16, kernel 3
+0.0                          Conv2d       3 -> 32, kernel 3
+0.1                          BatchNorm2d  32
+2.0                          Conv2d       32 -> 32, kernel 3
+2.1                          BatchNorm2d  32
 4                            MaxPool2d    
-5                            Conv2d       16 -> 32, kernel 3
-7                            Conv2d       32 -> 32, kernel 3
+5.0                          Conv2d       32 -> 64, kernel 3
+5.1                          BatchNorm2d  64
+7.0                          Conv2d       64 -> 64, kernel 3
+7.1                          BatchNorm2d  64
 9                            MaxPool2d    
-10                           Conv2d       32 -> 64, kernel 3
-12                           Conv2d       64 -> 64, kernel 3
+10.0                         Conv2d       64 -> 128, kernel 3
+10.1                         BatchNorm2d  128
+12.0                         Conv2d       128 -> 128, kernel 3
+12.1                         BatchNorm2d  128
 14                           MaxPool2d    
-17                           Linear       64 -> 64
+17                           Linear       128 -> 64
 19                           Linear       64 -> 10
-total parameters: 76,890
+total parameters: 296,810
```

To use the same change on your own model:

```python
from visiondev.improve import improve_architecture
better, notes = improve_architecture(YourModel(), width=2.0, batchnorm=True)
```

## Result

| | original | improved |
|---|---|---|
| epochs | 3 | 15 |
| cosine learning rate | no | yes |
| parameters | 76,890 | 296,810 |
| **test accuracy** | **61.31%** | **85.45%** |
| change | | **+24.1 points** |

| epoch | original | improved |
|---|---|---|
| 0 | 44.17% | 61.00% |
| 1 | 56.74% | 73.63% |
| 2 | 61.31% | 77.13% |
| 3 |  | 78.65% |
| 4 |  | 81.16% |
| 5 |  | 81.43% |
| 6 |  | 83.44% |
| 7 |  | 83.82% |
| 8 |  | 83.96% |
| 9 |  | 82.99% |
| 10 |  | 84.29% |
| 11 |  | 85.06% |
| 12 |  | 85.29% |
| 13 |  | 85.57% |
| 14 |  | 85.45% |

| class | original | improved | change |
|---|---|---|---|
| airplane | 63.1% | 86.8% | +23.7 |
| automobile | 82.7% | 93.0% | +10.3 |
| bird | 69.8% | 78.9% | +9.1 |
| cat | 47.9% | 70.4% | +22.5 |
| deer | 38.2% | 83.0% | +44.8 |
| dog | 40.8% | 82.4% | +41.6 |
| frog | 63.0% | 89.5% | +26.5 |
| horse | 62.8% | 87.0% | +24.2 |
| ship | 69.7% | 93.0% | +23.3 |
| truck | 75.1% | 90.5% | +15.4 |

Files: `architecture_baseline.txt`, `architecture_improved.txt`, `improved_model.pt` (state dict, build the model with `improve_architecture` and load it).
Single seed per run; differences under about 1 point are within noise.
