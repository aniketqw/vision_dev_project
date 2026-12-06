"""Image and training statistics that decide a hypothesis. Images are uint8 arrays of shape (N, H, W, 3).

Each image statistic is compared between a set of images (the dev failures) and a reference set (training images):
the signed effect size is Cohen's d, with a bootstrap interval. No statistic needs a model.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np


def _f(x):
    return np.asarray(x, dtype=np.float32) / 255.0


def luminance(x) -> np.ndarray:
    a = _f(x)
    return (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).mean(axis=(1, 2))


def channel_imbalance(x) -> np.ndarray:
    m = _f(x).mean(axis=(1, 2))                         # (N, 3)
    return (m.max(1) - m.min(1)) / (m.mean(1) + 1e-6)


def contrast(x) -> np.ndarray:
    a = _f(x)
    return (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).std(axis=(1, 2))


def _gray(x):
    a = _f(x)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def laplacian_var(x) -> np.ndarray:
    g = _gray(x)
    lap = g[:, 1:-1, 1:-1] * 4 - g[:, :-2, 1:-1] - g[:, 2:, 1:-1] - g[:, 1:-1, :-2] - g[:, 1:-1, 2:]
    return lap.var(axis=(1, 2))


def hf_residual(x) -> np.ndarray:
    """Median absolute difference to the 4-neighbour mean, robust to edges: large for added noise."""
    g = _gray(x)
    nb = (g[:, :-2, 1:-1] + g[:, 2:, 1:-1] + g[:, 1:-1, :-2] + g[:, 1:-1, 2:]) / 4
    return np.median(np.abs(g[:, 1:-1, 1:-1] - nb).reshape(len(g), -1), axis=1)


def blockiness(x) -> np.ndarray:
    """Mean step across 8-pixel block borders divided by the mean step elsewhere: above 1 for JPEG-like blocking."""
    g = _gray(x)
    dx = np.abs(np.diff(g, axis=2))                     # (N, H, W-1)
    cols = np.arange(dx.shape[2])
    border = (cols % 8) == 7
    return dx[:, :, border].mean(axis=(1, 2)) / (dx[:, :, ~border].mean(axis=(1, 2)) + 1e-6)


IMAGE_STATS = {"luminance": luminance, "channel_imbalance": channel_imbalance, "contrast": contrast,
               "laplacian_var": laplacian_var, "hf_residual": hf_residual, "blockiness": blockiness}


def effect(fn, fail, ref, n_boot: int = 300, seed: int = 0) -> Dict:
    """Signed Cohen's d of fn(fail) against fn(ref), with a 95% bootstrap interval over the failure images."""
    a, b = fn(fail), fn(ref)
    sd = float(np.sqrt((a.var() + b.var()) / 2)) + 1e-8
    d = float((a.mean() - b.mean()) / sd)
    rng = np.random.RandomState(seed)
    ds = [(a[rng.randint(0, len(a), len(a))].mean() - b.mean()) / sd for _ in range(n_boot)]
    return {"d": d, "lo": float(np.percentile(ds, 2.5)), "hi": float(np.percentile(ds, 97.5)),
            "mean_fail": float(a.mean()), "mean_ref": float(b.mean()), "n": int(len(a))}


def shortcut_score(ref_x, ref_y, dev_x, dev_y, grid: int = 8, n_boot: int = 200, seed: int = 0) -> Dict:
    """A fixed image region that predicts the label in the reference data but not in the dev data.

    Per grid cell: nearest class-mean colour classifier fitted on half of the reference, scored on the other half
    (accuracy a_ref) and on the dev images (a_dev). The score is max over cells of a_ref - a_dev, requiring a_ref > 0.5.
    """
    ref_x, dev_x = np.asarray(ref_x), np.asarray(dev_x)
    ref_y, dev_y = np.asarray(ref_y), np.asarray(dev_y)
    perm = np.random.RandomState(seed).permutation(len(ref_x))      # the reference may arrive sorted by class
    ref_x, ref_y = ref_x[perm], ref_y[perm]
    h = ref_x.shape[1] // grid

    def cells(x):
        a = _f(x)[:, :grid * h, :grid * h]
        return a.reshape(len(a), grid, h, grid, h, 3).mean(axis=(2, 4))      # (N, grid, grid, 3)
    cr, cd = cells(ref_x), cells(dev_x)
    k = int(max(ref_y.max(), dev_y.max())) + 1
    if len(np.unique(ref_y)) < min(k, 5):                            # a reference sample with too few classes cannot show a cue
        return {"d": 0.0, "cell": None, "acc_ref": 0.0, "acc_dev": 0.0, "grid": grid, "block": int(h), "lo": 0.0, "hi": 0.0, "n": int(len(dev_x))}
    half = len(cr) // 2
    best = (0.0, None, 0.0, 0.0)
    for i in range(grid):
        for j in range(grid):
            cent = np.stack([cr[:half][ref_y[:half] == c, i, j].mean(0) if (ref_y[:half] == c).any() else np.full(3, 1e3)
                             for c in range(k)])
            pred = lambda f: np.argmin(((f[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
            a_ref = float((pred(cr[half:, i, j]) == ref_y[half:]).mean())
            hit = pred(cd[:, i, j]) == dev_y
            a_dev = float(hit.mean())
            if a_ref > 0.5 and a_ref - a_dev > best[0]:
                best = (a_ref - a_dev, (i, j), a_ref, a_dev)
    score, cell, a_ref, a_dev = best
    return {"d": float(score), "cell": cell, "acc_ref": a_ref, "acc_dev": a_dev, "grid": grid, "block": int(h),
            "lo": float(score), "hi": float(score), "n": int(len(dev_x))}


# ---- training statistics, from the logged per-epoch records ----

def undertrained_slope(epochs: List[Dict], k: int = 3) -> Dict:
    acc = [float(e.get("accuracy", e.get("overall_accuracy", 0.0))) * 100 for e in epochs]
    k = min(k, len(acc))
    if k < 2:
        return {"d": 0.0, "slope": 0.0, "n": len(acc)}
    s = float(np.polyfit(np.arange(k), acc[-k:], 1)[0])
    return {"d": s, "slope": s, "n": len(acc), "last_acc": acc[-1]}


def overfit_signal(epochs: List[Dict]) -> Dict:
    v = [float(e["val_loss"]) for e in epochs if "val_loss" in e]
    t = [float(e["train_loss"]) for e in epochs if "train_loss" in e]
    if not v or not t:
        return {"d": 0.0, "n": 0}
    return {"d": float(v[-1] - min(v)), "val_rise": float(v[-1] - min(v)), "ratio": float(v[-1] / (t[-1] + 1e-6)),
            "final_train_loss": float(t[-1]), "n": len(v)}


def ece(logits, labels, bins: int = 10) -> float:
    z = np.asarray(logits, dtype=np.float64)
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    conf, pred = p.max(1), p.argmax(1)
    ok = (pred == np.asarray(labels)).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(out)
