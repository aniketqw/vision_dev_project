"""SmallCNN-128: four 3x3 convolutions with max-pooling, global average pooling and a two-layer head. No BatchNorm, so the
architecture cards (BatchNorm, widening) stay applicable. For the Imagenette-128 study (experiments/protocol.md, Addendum 3)."""
import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(256, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        for c in (self.conv1, self.conv2, self.conv3, self.conv4):
            x = self.pool(torch.relu(c(x)))
        x = self.gap(x).flatten(1)
        return self.fc2(torch.relu(self.fc1(x)))
