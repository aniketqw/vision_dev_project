"""A second example CNN, built differently from SimpleCNN, to show `visiondev improve` is not tied to one model.

    visiondev improve <run_dir> --model examples/cifar10_vgg_style.py:VGGStyleCNN --cifar-root ./data

VGG-style: two convs per stage, no BatchNorm, global average pooling instead of a flattened fully connected head.
"""
import torch.nn as nn


class VGGStyleCNN(nn.Sequential):
    def __init__(self):
        def stage(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        super().__init__(*stage(3, 16), *stage(16, 32), *stage(32, 64),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
