"""Evaluation protocol: fixed disjoint dev split, test scored once, deterministic and auditable runs."""
import json

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from visiondev import protocol


def test_dev_split_is_fixed_disjoint_and_hashed():
    tr, dv = protocol.dev_indices()
    assert len(dv) == 5000 and len(tr) == 45000 and not set(tr) & set(dv)
    assert protocol.dev_indices() == (tr, dv) and len(protocol.split_sha256()) == 64


class CountingLoader:
    """Wraps a loader and counts how many times it is iterated."""
    def __init__(self, loader):
        self.loader, self.passes = loader, 0

    def __iter__(self):
        self.passes += 1
        return iter(self.loader)

    def __len__(self):
        return len(self.loader)


def _loaders(seed=0):
    g = torch.Generator().manual_seed(seed)
    mk = lambda n: TensorDataset(torch.randn(n, 3, 32, 32, generator=g), torch.randint(0, 10, (n,), generator=g))
    return (DataLoader(mk(64), batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(seed)),
            CountingLoader(DataLoader(mk(32), batch_size=16)), CountingLoader(DataLoader(mk(32), batch_size=16)))


def _model():
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))


def test_test_split_is_scored_once_after_training(tmp_path):
    tl, dl, te = _loaders()
    torch.manual_seed(0)
    r = protocol.run_experiment(_model(), "", {"epochs": 3}, seed=0, out_dir=tmp_path, loaders=(tl, dl, te), device="cpu")
    assert dl.passes == 3                 # dev evaluated every epoch
    assert te.passes == 2                 # confusion pass + logits pass at the very end, none during training
    assert len(r["dev_accuracy_per_epoch"]) == 3


def test_runs_are_reproducible_and_auditable(tmp_path):
    def go(sub):
        torch.manual_seed(0)
        return protocol.run_experiment(_model(), "", {"epochs": 2}, seed=7, out_dir=tmp_path / sub,
                                       loaders=_loaders(7), device="cpu")
    a, b = go("a"), go("b")
    assert a["checkpoint_sha256"] == b["checkpoint_sha256"] and a["test_accuracy"] == b["test_accuracy"]
    saved = json.loads((tmp_path / "a" / "result.json").read_text())
    assert saved["split"]["sha256"] == protocol.split_sha256() and saved["seed"] == 7 and saved["train_seconds"] >= 0
    z = np.load(tmp_path / "a" / "test_logits.npz")
    assert z["logits"].shape == (32, 10)
