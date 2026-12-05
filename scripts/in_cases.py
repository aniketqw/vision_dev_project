"""Case definitions of the Imagenette-128 study (experiments/protocol.md, Addendum 3)."""
from pathlib import Path

SPECS = {  # epochs, training images, dev-set fault, label noise, patch cue, fault name
    "undertrained": dict(epochs=3, train_n=7500, dev_fault=None, label_noise=0.0, patch=False, fault="undertrained"),
    "overfit": dict(epochs=25, train_n=1500, dev_fault=None, label_noise=0.0, patch=False, fault="overfitting"),
    "label_noise": dict(epochs=12, train_n=7500, dev_fault=None, label_noise=0.3, patch=False, fault="label_noise"),
    "blur": dict(epochs=12, train_n=7500, dev_fault="blur", label_noise=0.0, patch=False, fault="blur"),
    "noise": dict(epochs=12, train_n=7500, dev_fault="noise", label_noise=0.0, patch=False, fault="noise"),
    "jpeg": dict(epochs=12, train_n=7500, dev_fault="jpeg", label_noise=0.0, patch=False, fault="jpeg"),
    "patch": dict(epochs=12, train_n=7500, dev_fault=None, label_noise=0.0, patch=True, fault="patch"),
    "dark": dict(epochs=12, train_n=7500, dev_fault="dark", label_noise=0.0, patch=False, fault="dark"),
    "cast": dict(epochs=12, train_n=7500, dev_fault="cast", label_noise=0.0, patch=False, fault="cast"),
}
VISUAL = ("patch", "dark", "cast")
MODEL = "examples/imagenette_cnn.py:SmallCNN"


def name_of(base: str, inst: int) -> str:
    return base if inst == 0 else f"{base}_r{inst}"
