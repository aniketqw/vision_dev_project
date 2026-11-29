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
| **test accuracy** | **55.86%** | **85.51%** |
| change | | **+29.6 points** |

| epoch | original | improved |
|---|---|---|
| 0 | 43.48% | 63.07% |
| 1 | 53.74% | 74.27% |
| 2 | 55.86% | 77.43% |
| 3 |  | 78.51% |
| 4 |  | 80.12% |
| 5 |  | 82.25% |
| 6 |  | 83.12% |
| 7 |  | 83.87% |
| 8 |  | 83.95% |
| 9 |  | 84.03% |
| 10 |  | 83.76% |
| 11 |  | 84.91% |
| 12 |  | 85.26% |
| 13 |  | 85.40% |
| 14 |  | 85.51% |

| class | original | improved | change |
|---|---|---|---|
| airplane | 46.8% | 87.3% | +40.5 |
| automobile | 73.3% | 94.7% | +21.4 |
| bird | 68.1% | 78.8% | +10.7 |
| cat | 29.5% | 71.6% | +42.1 |
| deer | 30.0% | 82.9% | +52.9 |
| dog | 44.8% | 79.9% | +35.1 |
| frog | 48.3% | 88.9% | +40.6 |
| horse | 68.3% | 87.7% | +19.4 |
| ship | 75.4% | 93.1% | +17.7 |
| truck | 74.1% | 90.2% | +16.1 |

Files: `architecture_baseline.txt`, `architecture_improved.txt`, `improved_model.pt` (state dict, build the model with `improve_architecture` and load it).
Single seed per run; differences under about 1 point are within noise.
