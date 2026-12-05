| case | fault | rules | VLM | fixed |
|---|---|---|---|---|
| blur | blur | blur-gaussian-aug-torchvision | blur-gaussian-aug-torchvision | none-crop-flip-aug |
| jpeg | jpeg | jpeg-pil-roundtrip-aug | jpeg-pil-roundtrip-aug | none-crop-flip-aug |
| label_noise | label_noise | none-bn-wider-cnn | none-crop-flip-aug | none-crop-flip-aug |
| noise | noise | noise-gaussian-aug | noise-gaussian-aug | none-crop-flip-aug |
| overfit | overfitting | none-crop-flip-aug | none-label-smoothing | none-crop-flip-aug |
| undertrained | undertrained | none-train-longer-cosine | none-train-longer-cosine | none-crop-flip-aug |

rules and VLM chose different actions in 2 of 6 cases.