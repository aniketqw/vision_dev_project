"""Paired clean vs corrupted evaluation: the same source images, clean and under each corruption at each severity.

    acc = evaluate_corruptions(model, images, labels)      # images: list of PIL; 1 + 4 kinds x 5 severities = 21 conditions
For n source images this is 21 * n predictions per checkpoint (21,000 for n=1000). `target_accuracy(acc, kind)` is the mean
over that kind's five severities: the predefined corrupted set for a repair of that kind.
"""
from typing import Dict, List

import numpy as np
import torch

from .corruptions import KINDS, corrupt

CONDITIONS = ["clean"] + [f"{k}{s}" for k in KINDS for s in range(1, 6)]


def _tensor(imgs) -> torch.Tensor:
    a = np.stack([np.asarray(i, dtype=np.float32) / 255.0 for i in imgs]).transpose(0, 3, 1, 2)
    return (torch.from_numpy(a) - 0.5) / 0.5


def evaluate_corruptions(model, images: List, labels, device: str = "cpu", batch: int = 500) -> Dict:
    labels = np.asarray(labels)
    model = model.to(device).eval()
    acc, preds = {}, {}
    for cond in CONDITIONS:
        if cond == "clean":
            imgs = list(images)
        else:
            kind, sev = cond[:-1], int(cond[-1])
            imgs = [corrupt(im, kind, sev, seed=i * 100 + sev * 10 + KINDS.index(kind)) for i, im in enumerate(images)]
        x, out = _tensor(imgs), []
        with torch.no_grad():
            for i in range(0, len(x), batch):
                out.append(model(x[i:i + batch].to(device)).argmax(1).cpu())
        p = torch.cat(out).numpy()
        preds[cond], acc[cond] = p, float((p == labels).mean())
    return {"accuracy": acc, "predictions": preds}


def target_accuracy(acc: Dict, kind: str) -> float:
    return float(np.mean([acc[f"{kind}{s}"] for s in range(1, 6)]))


def cifar_test_images(cifar_root: str, n: int = 1000):
    """The first n CIFAR-10 test images as PIL, with labels. Fixed set for every checkpoint."""
    from torchvision import datasets
    ds = datasets.CIFAR10(cifar_root, train=False, download=True)
    from PIL import Image
    return [Image.fromarray(ds.data[i]) for i in range(n)], np.array(ds.targets[:n])
