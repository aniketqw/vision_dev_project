"""E3 cases: six training runs, each with a different known fault, written as ordinary DebugLogger run folders.

    python scripts/make_cases.py --out runs/e3 --cifar-root ./data [--only blur]

undertrained  3 epochs, clean dev set                     overfit    5,000 images x 20 epochs, no augmentation
blur/noise/jpeg  trained clean, dev set corrupted (sev 3)  label_noise  30% of training labels replaced at random
Each case writes case.json with the injected fault, so a policy's choice can be scored against it.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from visiondev.callback import DebugLogger
from visiondev.corruptions import corrupt
from visiondev.demo import _as_lightning
from visiondev.improve import load_model_factory

NORM = [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
CASES = {  # name: (epochs, train_n, corrupt_kind, label_noise, fault)
    "undertrained": (3, 15000, None, 0.0, "undertrained"),
    "overfit": (20, 5000, None, 0.0, "overfitting"),
    "blur": (12, 15000, "blur", 0.0, "blur"),
    "noise": (12, 15000, "noise", 0.0, "noise"),
    "jpeg": (12, 15000, "jpeg", 0.0, "jpeg"),
    "label_noise": (10, 15000, None, 0.3, "label_noise"),
}


class CorruptedTest(datasets.CIFAR10):
    def __init__(self, root, kind, severity=3, n=2000):
        super().__init__(root, train=False, transform=transforms.Compose(NORM), download=True)
        self.data, self.targets = self.data[:n], self.targets[:n]
        self.kind, self.severity = kind, severity

    def __getitem__(self, i):
        img = Image.fromarray(self.data[i])
        if self.kind:
            img = corrupt(img, self.kind, self.severity, seed=i)
        return self.transform(img), self.targets[i]


def instance_name(base, r):
    return base if r == 0 else f"{base}_r{r}"


def make(base, out, root, r=0):
    """Instance r of a case: training seed r, a different training subset (offset r*n), different label-noise flips."""
    epochs, n, kind, noise, fault = CASES[base]
    name, seed, off = instance_name(base, r), r, r * n
    run = Path(out) / name
    run.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(seed, workers=True)
    train = datasets.CIFAR10(root, train=True, transform=transforms.Compose(NORM), download=True)
    train.data, train.targets = train.data[off:off + n], list(train.targets[off:off + n])
    if noise:
        rng = random.Random(seed)
        for i in rng.sample(range(n), int(noise * n)):
            train.targets[i] = rng.randrange(10)
    val = CorruptedTest(root, kind)
    net = load_model_factory("examples/cifar10_simplecnn.py:SimpleCNN")()
    cb = DebugLogger(save_dir=str(run))
    pl.Trainer(max_epochs=epochs, callbacks=[cb], logger=False, default_root_dir=str(run), enable_checkpointing=False,
               enable_progress_bar=False).fit(_as_lightning(net), DataLoader(train, batch_size=32, shuffle=True),
                                              DataLoader(val, batch_size=256))
    (run / "case.json").write_text(json.dumps({"case": name, "fault": fault, "epochs": epochs, "train_images": n,
                                               "dev_corruption": kind, "severity": 3 if kind else None,
                                               "label_noise": noise, "seed": seed, "base_case": base, "instance": r}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/e3")
    ap.add_argument("--cifar-root", default="./data")
    ap.add_argument("--only", default=None)
    ap.add_argument("--instances", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    for r in a.instances:
        for c in ([a.only] if a.only else CASES):
            if (Path(a.out) / instance_name(c, r) / "case.json").exists():
                continue
            print("case", c, "instance", r, flush=True)
            make(c, a.out, a.cifar_root, r)
