# Do the retrieved fixes help?

`card_effect.py` retrains the example SimpleCNN (Adam 1e-3, batch 32) with a fix card applied and scores clean
CIFAR-10 test accuracy. The 3-epoch runs use seeds 0 and 1; the 15-epoch runs use seed 0 only.

| fix card | epochs | test accuracy | vs baseline |
|---|---|---|---|
| baseline | 3 | 72.2% (71.96, 72.46) | |
| none-label-smoothing | 3 | 72.6% (72.50, 72.65) | +0.4 (within seed noise) |
| none-crop-flip-aug | 3 | 67.8% (66.89, 68.68) | -4.4 |
| none-train-longer-cosine | 15 | 78.6% | +6.4 |
| longer-cosine + crop-flip | 15 | 78.6% | +6.4 (same as without crop-flip) |

Reading: the biggest gain for the `none` bucket comes from training longer, not from the card the VLM picked
(label smoothing, no measurable effect). Crop-flip hurts in a 3-epoch run and does not help at 15 epochs here.
One or two seeds only, so differences under about 1 point are noise.
Distortion-bucket cards (blur, noise, jpeg, pixelate) were not scored: those buckets hold 4% of failures.
