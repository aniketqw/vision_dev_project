# `visiondev improve` on two different CNNs

Same retrieved cards (`recommendations.json`: longer cosine training, wider network with BatchNorm), applied to two
CNNs with different structure. Each `improvement.md` has the architecture diff, per-epoch and per-class accuracy.

| model | structure | params | original (3 epochs) | improved (15 epochs, cosine) | change |
|---|---|---|---|---|---|
| SimpleCNN (`examples/cifar10_simplecnn.py`) | 3 convs, flatten + fc head | 620k → 1.42M | 71.59% | 81.54% | +10.0 |
| VGGStyleCNN (`examples/cifar10_vgg_style.py`) | 6 convs in 3 stages, global pooling head | 77k → 297k | 61.31% | 85.45% | +24.1 |

One run per model, same seed for both runs of a model; the 3-epoch SimpleCNN baseline varied between 70.6% and 72.8%
across reruns, so treat differences under about 1 point as noise. The improved model is trained from fresh weights.
