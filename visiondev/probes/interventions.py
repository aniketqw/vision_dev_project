"""Cheap probes: for each executable card, a score in accuracy points of how much that kind of change would help THIS
model on THESE images, computed from the saved model without training.

Input-shift probes undo or simulate a shift on the dev images and measure the accuracy change. Training probes
(longer, regularisation, capacity) are proxies read from the logged curves; the paper labels them as proxies.
`predict(x_uint8)` maps (N, H, W, 3) uint8 images to predicted labels.
"""
from typing import Callable, Dict

import numpy as np
from PIL import Image

from ..corruptions import corrupt
from . import stats as S

Predict = Callable[[np.ndarray], np.ndarray]


def _acc(predict: Predict, x, y) -> float:
    return float((predict(x) == np.asarray(y)).mean()) * 100


def _clip(a) -> np.ndarray:
    return np.clip(a, 0, 255).astype(np.uint8)


def brightness(predict, dev_x, dev_y, ref_x, **_) -> float:
    """One global gain so the mean dev luminance matches the training mean (undoes a uniform exposure shift), then re-score."""
    gain = float(S.luminance(ref_x).mean()) / max(float(S.luminance(dev_x).mean()), 1e-3)
    fixed = _clip(dev_x.astype(np.float32) * gain)
    return _acc(predict, fixed, dev_y) - _acc(predict, dev_x, dev_y)


def colour(predict, dev_x, dev_y, ref_x, **_) -> float:
    """Per-channel gain so the dev channel means match the training channel means."""
    gain = ref_x.reshape(-1, 3).mean(0) / np.maximum(dev_x.reshape(-1, 3).mean(0), 1e-3)
    return _acc(predict, _clip(dev_x.astype(np.float32) * gain), dev_y) - _acc(predict, dev_x, dev_y)


def erasing(predict, dev_x, dev_y, ref_x, ref_y, **_) -> float:
    """Fill the most label-leaking region (see stats.shortcut_score) with the training mean colour, then re-score."""
    sc = S.shortcut_score(ref_x, ref_y, dev_x, dev_y)
    if sc["cell"] is None:
        return 0.0
    i, j = sc["cell"]
    b = sc["block"]
    fixed = dev_x.copy()
    fixed[:, i * b:(i + 1) * b, j * b:(j + 1) * b] = ref_x[:, i * b:(i + 1) * b, j * b:(j + 1) * b].mean(axis=(0, 1, 2))
    return _acc(predict, fixed, dev_y) - _acc(predict, dev_x, dev_y)


def _susceptibility(kind: str, stat: str, sign: int):
    def probe(predict, dev_x, dev_y, ref_x, ref_y, fail_x=None, severity: int = 3, n: int = 300, **_) -> float:
        """Accuracy drop when clean training images get this corruption, weighted by how much the failures show its signature."""
        k = min(n, len(ref_x))
        rx, ry = ref_x[:k], ref_y[:k]
        bad = np.stack([np.asarray(corrupt(Image.fromarray(a), kind, severity, seed=i)) for i, a in enumerate(rx)])
        drop = max(0.0, _acc(predict, rx, ry) - _acc(predict, bad, ry))
        if fail_x is None or len(fail_x) < 5:
            return 0.0
        e = S.effect(S.IMAGE_STATS[stat], fail_x, ref_x, n_boot=50)
        return drop * float(min(1.0, max(0.0, e["d"] * sign) / 1.0))
    return probe


def longer(epochs, base_epochs: int, target_epochs: int = 15, **_) -> float:
    s = S.undertrained_slope(epochs)["slope"]
    return max(0.0, s) * max(0, target_epochs - base_epochs) * 0.5


def overfit_gap(epochs, **_) -> float:
    return min(10.0, 2.0 * max(0.0, S.overfit_signal(epochs).get("val_rise", 0.0)))


def smoothing(logits=None, labels=None, **_) -> float:
    return 0.3 * 100 * S.ece(logits, labels) if logits is not None else 0.0


def capacity(epochs, **_) -> float:
    o = S.overfit_signal(epochs)
    return max(0.0, (o.get("final_train_loss", 0.0) - 1.0) * 5.0)


PROBES: Dict[str, Callable] = {
    "none-brightness-jitter-aug": brightness,
    "none-colorjitter-gray-aug": colour,
    "none-random-erasing-aug": erasing,
    "blur-gaussian-aug-torchvision": _susceptibility("blur", "laplacian_var", -1),
    "noise-gaussian-aug": _susceptibility("noise", "hf_residual", 1),
    "jpeg-pil-roundtrip-aug": _susceptibility("jpeg", "blockiness", 1),
    "pixelate-downscale-aug": _susceptibility("pixelate", "laplacian_var", -1),
    "none-train-longer-cosine": longer,
    "none-crop-flip-aug": overfit_gap,
    "none-label-smoothing": smoothing,
    "none-bn-wider-cnn": capacity,
}


def run_all(predict: Predict, ev: Dict, base_epochs: int = 12) -> Dict[str, float]:
    """Score every executable card. ev holds dev_x, dev_y, ref_x, ref_y, fail_x, epochs, logits (any may be missing)."""
    kw = dict(predict=predict, dev_x=ev["dev_x"], dev_y=ev["dev_y"], ref_x=ev["ref_x"], ref_y=ev["ref_y"],
              fail_x=ev.get("fail_x"), epochs=ev.get("epochs", []), base_epochs=base_epochs,
              logits=ev.get("logits"), labels=ev["dev_y"])
    out = {}
    for cid, fn in PROBES.items():
        try:
            out[cid] = float(fn(**kw))
        except Exception:
            out[cid] = 0.0
    return out
