"""D1 (final vs historical failures) and D2 (sample-weighted validation loss) on a tiny real Lightning run."""
import json

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from visiondev.callback import DebugLogger


class Tiny(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 4))

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, _):
        x, y = batch
        loss = F.cross_entropy(self(x), y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, _):
        x, y = batch
        self.log("val_loss", F.cross_entropy(self(x), y))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.5)


def _data(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, 8, 8, generator=g)
    y = torch.randint(0, 4, (n,), generator=g)
    return x, y


def _run(tmp_path, epochs=3, n_val=33, bs=32):
    torch.manual_seed(0)
    xt, yt = _data(64, 1)
    xv, yv = _data(n_val, 2)
    cb = DebugLogger(save_dir=tmp_path, tagger=None)
    model = Tiny()
    tr = pl.Trainer(max_epochs=epochs, accelerator="cpu", logger=False, enable_checkpointing=False,
                    enable_progress_bar=False, enable_model_summary=False, callbacks=[cb])
    tr.fit(model, DataLoader(TensorDataset(xt, yt), batch_size=16, shuffle=False),
           DataLoader(TensorDataset(xv, yv), batch_size=bs, shuffle=False))
    return cb, model, (xv, yv)


def test_val_loss_is_sample_weighted(tmp_path):
    """32 samples in one batch and 1 in the next: a plain mean of batch means is wrong (audit probe: 2.0 vs 1.0606)."""
    cb, model, (xv, yv) = _run(tmp_path)
    model.eval()
    with torch.no_grad():
        true_loss = float(F.cross_entropy(model(xv), yv))
    assert cb.epochs[-1]["val_loss"] == pytest.approx(true_loss, rel=1e-4)


def test_diagnosis_input_is_the_final_checkpoints_errors(tmp_path):
    cb, model, (xv, yv) = _run(tmp_path)
    model.eval()
    with torch.no_grad():
        final_wrong = int((model(xv).argmax(1) != yv).sum())
    mc = json.loads(next(tmp_path.glob("misclassified_*.json")).read_text())
    assert mc["n_misclassified"] == final_wrong == len(mc["misclassified_samples"])
    assert mc["evaluated_epoch"] == cb.epochs[-1]["epoch"]
    hist = json.loads(next(tmp_path.glob("failure_history_*.json")).read_text())
    assert hist["n_unique"] >= final_wrong            # history keeps images the final model gets right
    assert cb.epochs[-1]["num_misclassified"] == final_wrong


def test_run_manifest_and_predictions_are_written(tmp_path):
    cb, model, (xv, yv) = _run(tmp_path)
    man = json.loads((tmp_path / "run_manifest.json").read_text())
    assert man["evaluated_epoch"] == 2 and man["n_validation_samples"] == len(yv)
    assert len(man["checkpoint_sha256"]) == 64 and (tmp_path / man["checkpoint_file"]).exists()
    pr = np.load(tmp_path / man["predictions_file"])
    assert pr["labels"].tolist() == yv.tolist() and pr["logits"].shape == (len(yv), 4)
