# VisionDev Improvement Run: SimpleCNN

The fix cards retrieved by `visiondev diagnose --rag` were turned into a model and training change, then scored on the CIFAR-10 test set (same seed 0, Adam, batch size 32 for both runs).

## Applied cards

- `none-train-longer-cosine` (standard): Train for 20+ epochs with a cosine learning-rate schedule. → `{"epochs": 15, "cosine": true}`
- `none-bn-wider-cnn` (standard): Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. → `{"batchnorm": true, "width": 2.0}`

## What changed in the architecture

- widened every Conv2d by 2.0x (32 -> 64 channels in the first)
- BatchNorm2d added after 3 Conv2d layer(s)

```diff
--- original
+++ improved
@@ -1,8 +1,11 @@
-conv1                        Conv2d       3 -> 32, kernel 3
-conv2                        Conv2d       32 -> 64, kernel 3
-conv3                        Conv2d       64 -> 128, kernel 3
+conv1.0                      Conv2d       3 -> 64, kernel 3
+conv1.1                      BatchNorm2d  64
+conv2.0                      Conv2d       64 -> 128, kernel 3
+conv2.1                      BatchNorm2d  128
+conv3.0                      Conv2d       128 -> 256, kernel 3
+conv3.1                      BatchNorm2d  256
 pool                         MaxPool2d    
-fc1                          Linear       2048 -> 256
+fc1                          Linear       4096 -> 256
 fc2                          Linear       256 -> 10
 dropout                      Dropout      p=0.5
-total parameters: 620,362
+total parameters: 1,423,114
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
| parameters | 620,362 | 1,423,114 |
| **test accuracy** | **71.59%** | **81.54%** |
| change | | **+10.0 points** |

| epoch | original | improved |
|---|---|---|
| 0 | 59.36% | 55.83% |
| 1 | 67.73% | 63.95% |
| 2 | 71.59% | 70.23% |
| 3 |  | 71.15% |
| 4 |  | 75.09% |
| 5 |  | 75.69% |
| 6 |  | 77.08% |
| 7 |  | 78.45% |
| 8 |  | 79.69% |
| 9 |  | 80.31% |
| 10 |  | 80.87% |
| 11 |  | 80.87% |
| 12 |  | 81.29% |
| 13 |  | 81.57% |
| 14 |  | 81.54% |

| class | original | improved | change |
|---|---|---|---|
| airplane | 80.6% | 84.4% | +3.8 |
| automobile | 84.4% | 89.9% | +5.5 |
| bird | 58.1% | 71.5% | +13.4 |
| cat | 56.3% | 64.0% | +7.7 |
| deer | 63.3% | 81.3% | +18.0 |
| dog | 57.6% | 71.6% | +14.0 |
| frog | 79.4% | 87.1% | +7.7 |
| horse | 73.0% | 85.0% | +12.0 |
| ship | 77.2% | 90.5% | +13.3 |
| truck | 86.0% | 90.1% | +4.1 |

Files: `architecture_baseline.txt`, `architecture_improved.txt`, `improved_model.pt` (state dict, build the model with `improve_architecture` and load it).
Single seed per run; differences under about 1 point are within noise.
