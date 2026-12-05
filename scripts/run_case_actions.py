"""Train every (case, arm) of the E3/E4 outcome table. Resumable; one GPU per process.

    CUDA_VISIBLE_DEVICES=0 python scripts/run_case_actions.py --cifar-root ./data --out results/e4_table --seeds 0
Arms: baseline + the 8 executable fix cards. Result: <out>/<case>/<arm>/seed<k>/result.json (dev accuracy on the case's dev set).
"""
import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from visiondev.corruptions import corrupt, train_augment
from visiondev.diagnosis.fixkb import load_cards
from visiondev.improve import improve_architecture, load_model_factory
from visiondev.protocol import dev_indices, run_experiment

NORM = [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
CASES = {  # epochs, train images, dev corruption, label noise
    "undertrained": (3, 15000, None, 0.0), "overfit": (20, 5000, None, 0.0), "blur": (12, 15000, "blur", 0.0),
    "noise": (12, 15000, "noise", 0.0), "jpeg": (12, 15000, "jpeg", 0.0), "label_noise": (10, 15000, None, 0.3)}


class Data(Dataset):
    def __init__(self, base, idx, targets, tf, kind=None):
        self.base, self.idx, self.targets, self.tf, self.kind = base, idx, targets, tf, kind

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img = Image.fromarray(self.base.data[self.idx[i]])
        if self.kind:
            img = corrupt(img, self.kind, 3, seed=int(self.idx[i]))
        return self.tf(img), self.targets[i]


def loaders(root, case, cfg, seed, inst=0):
    epochs, n, kind, noise = CASES[case]
    tr_idx, dv_idx = dev_indices()
    base = datasets.CIFAR10(root, train=True, download=True)
    tr_idx, dv_idx = tr_idx[inst * n:(inst + 1) * n], dv_idx[:2000]
    y = [int(base.targets[i]) for i in tr_idx]
    if noise:
        rng = random.Random(seed + 1000 * inst)
        for i in rng.sample(range(n), int(noise * n)):
            y[i] = rng.randrange(10)
    tf = transforms.Compose(train_augment(cfg.get("augment")) + NORM)
    g = torch.Generator().manual_seed(seed)
    tl = DataLoader(Data(base, tr_idx, y, tf), batch_size=32, shuffle=True, generator=g, num_workers=2)
    dl = DataLoader(Data(base, dv_idx, [int(base.targets[i]) for i in dv_idx], transforms.Compose(NORM), kind), batch_size=256)
    test = datasets.CIFAR10(root, train=False, transform=transforms.Compose(NORM), download=True)
    return tl, dl, DataLoader(test, batch_size=256)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar-root", default="./data")
    ap.add_argument("--out", default="results/e4_table")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--instances", type=int, nargs="+", default=[0], help="case instances (0 = the original case)")
    a = ap.parse_args()
    arms = {"baseline": {}, **{c["id"]: c["apply"] for c in load_cards() if c.get("apply")}}
    factory = load_model_factory("examples/cifar10_simplecnn.py:SimpleCNN")
    for seed in a.seeds:
      for inst in a.instances:
        for case, (epochs, *_rest) in CASES.items():
            name = case if inst == 0 else f"{case}_r{inst}"
            for arm, apply in arms.items():
                out = Path(a.out) / name / arm / f"seed{seed}"
                if (out / "result.json").exists():
                    continue
                cfg = {"epochs": epochs, **apply}
                net = factory()
                if apply.get("width") or apply.get("batchnorm"):
                    net, _ = improve_architecture(net, apply.get("width", 1.0), bool(apply.get("batchnorm")))
                run_experiment(net, a.cifar_root, cfg, seed, out, loaders=loaders(a.cifar_root, case, cfg, seed, inst), tag=f"{name}/{arm}")
                (out / "model.pt").unlink(missing_ok=True)
                (out / "test_logits.npz").unlink(missing_ok=True)
                print(name, arm, seed, json.loads((out / "result.json").read_text())["dev_accuracy"], flush=True)
