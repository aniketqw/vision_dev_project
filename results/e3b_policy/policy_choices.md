| case | fault | rules | VLM | fixed |
|---|---|---|---|---|
| blur | blur | blur-gaussian-aug-torchvision | blur-gaussian-aug-torchvision | none-crop-flip-aug |
| blur_r1 | blur | blur-gaussian-aug-torchvision | blur-gaussian-aug-torchvision | none-crop-flip-aug |
| blur_r2 | blur | blur-gaussian-aug-torchvision | blur-gaussian-aug-torchvision | none-crop-flip-aug |
| jpeg | jpeg | jpeg-pil-roundtrip-aug | jpeg-pil-roundtrip-aug | none-crop-flip-aug |
| jpeg_r1 | jpeg | jpeg-pil-roundtrip-aug | jpeg-pil-roundtrip-aug | none-crop-flip-aug |
| jpeg_r2 | jpeg | jpeg-pil-roundtrip-aug | jpeg-pil-roundtrip-aug | none-crop-flip-aug |
| label_noise | label_noise | none-bn-wider-cnn | none-bn-wider-cnn | none-crop-flip-aug |
| label_noise_r1 | label_noise | none-train-longer-cosine | none-train-longer-cosine | none-crop-flip-aug |
| label_noise_r2 | label_noise | none-bn-wider-cnn | none-bn-wider-cnn | none-crop-flip-aug |
| noise | noise | noise-gaussian-aug | noise-gaussian-aug | none-crop-flip-aug |
| noise_r1 | noise | noise-gaussian-aug | noise-gaussian-aug | none-crop-flip-aug |
| noise_r2 | noise | noise-gaussian-aug | noise-gaussian-aug | none-crop-flip-aug |
| overfit | overfitting | none-crop-flip-aug | none-label-smoothing | none-crop-flip-aug |
| overfit_r1 | overfitting | none-crop-flip-aug | none-crop-flip-aug | none-crop-flip-aug |
| overfit_r2 | overfitting | none-train-longer-cosine | none-train-longer-cosine | none-crop-flip-aug |
| undertrained | undertrained | none-train-longer-cosine | none-train-longer-cosine | none-crop-flip-aug |
| undertrained_r1 | undertrained | none-train-longer-cosine | none-train-longer-cosine | none-crop-flip-aug |
| undertrained_r2 | undertrained | none-train-longer-cosine | none-train-longer-cosine | none-crop-flip-aug |

rules and VLM chose different actions in 1 of 18 cases.