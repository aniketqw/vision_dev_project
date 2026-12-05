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
    scale = img.size[0] / 32.0            # severities are defined at 32 px; spatial ones scale with the image side
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(BLUR_SIGMA[s] * scale))
    if kind == "noise":
        rng = np.random.RandomState(seed)
        a = np.asarray(img, dtype=np.float32) / 255.0
        return Image.fromarray((np.clip(a + rng.normal(0, NOISE_STD[s], a.shape), 0, 1) * 255).round().astype(np.uint8))
    if kind == "pixelate":
        w, h = img.size
        side = max(2, round(PIXEL_SIZE[s] * scale))
        return img.resize((side, side), Image.BILINEAR).resize((w, h), Image.NEAREST)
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


class PILErase:
    """Random erasing at PIL level: with probability p paint a random rectangle (4-25% of the area) with random pixels."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        w, h = img.size
        area, ratio = random.uniform(0.04, 0.25) * w * h, random.uniform(0.5, 2.0)
        bw, bh = min(w, max(2, int((area * ratio) ** 0.5))), min(h, max(2, int((area / ratio) ** 0.5)))
        x0, y0 = random.randint(0, w - bw), random.randint(0, h - bh)
        a = np.asarray(img).copy()
        a[y0:y0 + bh, x0:x0 + bw] = np.random.RandomState(random.randint(0, 2**31 - 1)).randint(0, 256, (bh, bw, 3), dtype=np.uint8)
        return Image.fromarray(a)


class RandomChannelGain:
    """Multiply each colour channel by an independent gain in [lo, hi]: covers colour casts."""

    def __init__(self, lo: float = 0.6, hi: float = 1.4):
        self.lo, self.hi = lo, hi

    def __call__(self, img):
        g = np.array([random.uniform(self.lo, self.hi) for _ in range(3)], dtype=np.float32)
        return Image.fromarray(np.clip(np.asarray(img, dtype=np.float32) * g, 0, 255).astype(np.uint8))


def train_augment(augment, size: int = 32) -> List:
    """The list of PIL-level train transforms for an `augment` value ('cropflip', a corruption kind, or None)."""
    from torchvision import transforms
    if augment == "cropflip":
        return [transforms.RandomCrop(size, padding=size // 8), transforms.RandomHorizontalFlip()]
    if augment == "erasing":
        return [PILErase()]
    if augment == "brightness":
        return [transforms.ColorJitter(brightness=(0.3, 1.4), contrast=(0.6, 1.3))]
    if augment == "colorjitter":
        return [RandomChannelGain(), transforms.ColorJitter(saturation=0.4, hue=0.05), transforms.RandomGrayscale(0.2)]
    if augment in KINDS:
        return [RandomCorruption(augment)]
    if isinstance(augment, str) and augment.split(":")[0] in KINDS and ":" in augment:   # "blur:p=0.25,smax=3"
        kind, _, opts = augment.partition(":")
        kv = dict(o.split("=") for o in opts.split(","))
        return [RandomCorruption(kind, p=float(kv.get("p", 0.5)), smax=int(kv.get("smax", 5)))]
    if augment:
        raise ValueError(f"unknown augment {augment!r}")
    return []
