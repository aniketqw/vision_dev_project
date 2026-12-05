"""The four corruption families at five severities, on 32x32 RGB images, plus the matching training augmentations.

    corrupt(pil_image, "blur", severity=3, seed=0)      # evaluation: deterministic given (kind, severity, seed)
    train_augment("blur")                               # training: each image corrupted with p=0.5 at a random severity 1-5

Severity 1..5 grows monotonically in damage: Gaussian blur sigma, Gaussian noise std (fraction of full range),
pixelation by downscale-then-nearest-upscale, and JPEG quality. These are the same four faults the tagger knows.
"""
import io
import random
from typing import List

import numpy as np
from PIL import Image, ImageFilter

KINDS = ["blur", "noise", "pixelate", "jpeg"]
BLUR_SIGMA = [0.5, 0.75, 1.0, 1.5, 2.0]
NOISE_STD = [0.04, 0.08, 0.12, 0.18, 0.26]
PIXEL_SIZE = [26, 22, 18, 14, 10]          # downscaled side, upscaled back with nearest neighbour
JPEG_QUALITY = [60, 40, 25, 15, 8]


def corrupt(img: Image.Image, kind: str, severity: int, seed: int = 0) -> Image.Image:
    assert kind in KINDS and 1 <= severity <= 5
    img = img.convert("RGB")
    s = severity - 1
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(BLUR_SIGMA[s]))
    if kind == "noise":
        rng = np.random.RandomState(seed)
        a = np.asarray(img, dtype=np.float32) / 255.0
        return Image.fromarray((np.clip(a + rng.normal(0, NOISE_STD[s], a.shape), 0, 1) * 255).round().astype(np.uint8))
    if kind == "pixelate":
        w, h = img.size
        return img.resize((PIXEL_SIZE[s], PIXEL_SIZE[s]), Image.BILINEAR).resize((w, h), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY[s])
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


class RandomCorruption:
    """Training augmentation: with probability p apply `kind` at a uniformly random severity 1-5."""

    def __init__(self, kind: str, p: float = 0.5, smax: int = 5):
        self.kind, self.p, self.smax = kind, p, smax

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        return corrupt(img, self.kind, random.randint(1, self.smax), seed=random.randint(0, 2**31 - 1))

    def __repr__(self):
        return f"RandomCorruption({self.kind}, p={self.p}, smax={self.smax})"


def train_augment(augment) -> List:
    """The list of PIL-level train transforms for an `augment` value ('cropflip', a corruption kind, or None)."""
    from torchvision import transforms
    if augment == "cropflip":
        return [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    if augment in KINDS:
        return [RandomCorruption(augment)]
    if isinstance(augment, str) and augment.split(":")[0] in KINDS and ":" in augment:   # "blur:p=0.25,smax=3"
        kind, _, opts = augment.partition(":")
        kv = dict(o.split("=") for o in opts.split(","))
        return [RandomCorruption(kind, p=float(kv.get("p", 0.5)), smax=int(kv.get("smax", 5)))]
    if augment:
        raise ValueError(f"unknown augment {augment!r}")
    return []
