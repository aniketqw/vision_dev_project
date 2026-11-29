# VisionDev Improvement Run: VGGStyleCNN

The fix cards retrieved by `visiondev diagnose --rag` were turned into a model and training change, then scored on the CIFAR-10 test set (same seed 0, Adam, batch size 32 for both runs). QUICK RUN: 10,000 training images, shortened schedules; a demo, not a result.

## Applied cards

- `none-train-longer-cosine` (standard): Train for 20+ epochs with a cosine learning-rate schedule. → `{"epochs": 15, "cosine": true}`
- `none-bn-wider-cnn` (standard): Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. → `{"batchnorm": true, "width": 2.0}`
- `none-crop-flip-aug` (standard): Add random crop with padding and horizontal flip to the TRAIN transform only. → `{"augment": "cropflip"}`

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
| epochs | 2 | 6 |
| cosine learning rate | no | yes |
| parameters | 76,890 | 296,810 |
| **test accuracy** | **32.03%** | **66.94%** |
| change | | **+34.9 points** |

How much is the recipe and how much the architecture (the original architecture trained with the same recipe as the improved one):

| | test accuracy |
|---|---|
| original architecture, original recipe | 32.03% |
| original architecture, improved recipe | 39.26% (+7.2, from the recipe) |
| improved architecture, improved recipe | 66.94% (+27.7 more, from the architecture) |

| epoch | original | improved |
|---|---|---|
| 0 | 24.19% | 40.55% |
| 1 | 32.03% | 51.48% |
| 2 |  | 53.48% |
| 3 |  | 61.59% |
| 4 |  | 64.01% |
| 5 |  | 66.94% |

| class | original | improved | change |
|---|---|---|---|
| airplane | 65.2% | 67.8% | +2.6 |
| automobile | 51.6% | 83.2% | +31.6 |
| bird | 0.2% | 48.6% | +48.4 |
| cat | 10.1% | 47.1% | +37.0 |
| deer | 45.5% | 57.9% | +12.4 |
| dog | 34.2% | 58.8% | +24.6 |
| frog | 3.4% | 67.8% | +64.4 |
| horse | 47.1% | 71.0% | +23.9 |
| ship | 34.4% | 86.6% | +52.2 |
| truck | 28.6% | 80.6% | +52.0 |

Files: `architecture_baseline.txt`, `architecture_improved.txt`, `improved_model.pt` (state dict, build the model with `improve_architecture` and load it).
Single seed per run; differences under about 1 point are within noise.
