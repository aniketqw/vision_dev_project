"""The evaluation protocol for controlled experiments.

    train 45,000 | dev 5,000 (fixed indices, hashed) | CIFAR-10 test 10,000 (final evaluation only)

Per-epoch feedback, card selection and early decisions use the DEV split. The test split is scored once, after the
last epoch, and never feeds back. Runs are seeded (python, numpy, torch, data order, workers) and deterministic where
PyTorch allows it, and every run writes what it needs to be audited: config, split hash, checkpoint hash, per-epoch
dev accuracy, final test accuracy, raw logits and timings.

    from visiondev.protocol import run_experiment
    result = run_experiment(model, "./data", {"epochs": 15, "cosine": True}, seed=0, out_dir="results/e1/run0")
"""
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .improve import BASE, _eval

SPLIT_SEED, N_DEV, N_TRAIN_TOTAL = 1234, 5000, 50000


def dev_indices(n_dev: int = N_DEV) -> Tuple[list, list]:
    """(train_idx, dev_idx) over the 50,000 CIFAR-10 training images. Fixed by SPLIT_SEED."""
    perm = np.random.RandomState(SPLIT_SEED).permutation(N_TRAIN_TOTAL)
    return sorted(perm[n_dev:].tolist()), sorted(perm[:n_dev].tolist())


def split_sha256(n_dev: int = N_DEV) -> str:
    tr, dv = dev_indices(n_dev)
    return hashlib.sha256(json.dumps([tr, dv]).encode()).hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


class _SeedWorker:
    """Picklable worker_init_fn (spawn start method on macOS cannot pickle a lambda)."""
    def __init__(self, seed):
        self.seed = seed

    def __call__(self, wid):
        np.random.seed(self.seed + wid)
        random.seed(self.seed + wid)


def cifar_loaders(cifar_root: str, augment=None, batch_size: int = 32, seed: int = 0, num_workers: int = 2,
                  dataset: str = "cifar10"):
    """(train, dev, test) loaders. Augmentation applies to train only; dev and test are never augmented."""
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms
    from .corruptions import train_augment
    norm = [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
    aug = train_augment(augment)
    ds = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}[dataset]
    tr_idx, dv_idx = dev_indices()
    full_aug = ds(cifar_root, train=True, transform=transforms.Compose(aug + norm), download=True)
    full_plain = ds(cifar_root, train=True, transform=transforms.Compose(norm), download=True)
    test = ds(cifar_root, train=False, transform=transforms.Compose(norm), download=True)
    g = torch.Generator().manual_seed(seed)
    wi = _SeedWorker(seed)
    return (DataLoader(Subset(full_aug, tr_idx), batch_size=batch_size, shuffle=True, generator=g,
                       num_workers=num_workers, worker_init_fn=wi),
            DataLoader(Subset(full_plain, dv_idx), batch_size=256, num_workers=num_workers),
            DataLoader(test, batch_size=256, num_workers=num_workers))


def _git_commit() -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def _logits(model, loader, dev):
    model.eval()
    out, lab = [], []
    with torch.no_grad():
        for x, y in loader:
            out.append(model(x.to(dev)).cpu())
            lab.append(y)
    return torch.cat(out).numpy(), torch.cat(lab).numpy()


def run_experiment(model: nn.Module, cifar_root: str, cfg: Dict, seed: int, out_dir, lr: float = 1e-3,
                   batch_size: int = 32, loaders=None, device: Optional[str] = None, tag: str = "") -> Dict:
    """Train `model` under the protocol and write <out_dir>/result.json (+ model.pt, test_logits.npz).

    cfg: epochs, cosine, label_smoothing, augment (anything missing comes from improve.BASE; width/batchnorm are
    architecture changes the caller applies before passing the model). `loaders`: optional (train, dev, test) for tests.
    """
    cfg = {**BASE, **cfg}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tl, dl, te = loaders or cifar_loaders(cifar_root, cfg["augment"], batch_size, seed)
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"]) if cfg["cosine"] else None
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    t0, dev_acc, train_loss = time.time(), [], []
    for epoch in range(cfg["epochs"]):
        model.train()
        tot, n = 0.0, 0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(y)
            n += len(y)
        if sched:
            sched.step()
        train_loss.append(tot / max(1, n))
        dev_acc.append(_eval(model, dl, dev)["accuracy"])      # development feedback: dev split only
    train_seconds = time.time() - t0
    final_test = _eval(model, te, dev)                          # the one and only test evaluation
    logits, labels = _logits(model, te, dev)
    np.savez_compressed(out_dir / "test_logits.npz", logits=logits, labels=labels)
    ck = out_dir / "model.pt"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ck)
    result = {"tag": tag, "config": cfg, "seed": seed, "lr": lr, "batch_size": batch_size,
              "params": sum(p.numel() for p in model.parameters()), "dev_accuracy_per_epoch": dev_acc,
              "dev_accuracy": dev_acc[-1], "train_loss_per_epoch": train_loss, "test_accuracy": final_test["accuracy"],
              "test_per_class": final_test["per_class"], "test_confusion": final_test["confusion"],
              "split": {"seed": SPLIT_SEED, "n_dev": N_DEV, "sha256": split_sha256()},
              "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest(), "train_seconds": train_seconds,
              "device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
              "git_commit": _git_commit(), "torch": torch.__version__, "python": platform.python_version(),
              "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result
