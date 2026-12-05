"""Imagenette at 128x128 for the high-resolution study (experiments/protocol.md, Addendum 3).

    python -m visiondev.imagenette prep --src <imagenette2-160 dir> --out data/imagenette128.npz

Arrays: train (9,469) and the official validation set (3,925), short side resized to 128 and centre-cropped. The train set is
split once into train/dev (1,000 dev images, fixed seed, hashed); the official validation set is the test set.
Case faults (applied to the DEV set, deterministic per image): blur, noise, jpeg at severity 3, dark, cast; and the patch
fault, a class-correlated coloured square present in TRAINING images whose colour is decorrelated in the dev images.
"""
import hashlib
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .corruptions import corrupt, train_augment

CLASSES = ["tench", "English springer", "cassette player", "chain saw", "church", "French horn", "garbage truck",
           "gas pump", "golf ball", "parachute"]
SYNSETS = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079", "n03394916", "n03417042", "n03425413",
           "n03445777", "n03888257"]
SIZE, N_DEV, SPLIT_SEED = 128, 1000, 1234
NORM = [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
           (240, 50, 230), (210, 245, 60), (250, 190, 212)]
PATCH, PATCH_AT = 24, (6, 6)
CAST_GAINS = (0.7, 0.9, 1.3)
DARK = 0.35


def prep(src: str, out: str) -> None:
    def load(split):
        xs, ys = [], []
        for k, syn in enumerate(SYNSETS):
            for f in sorted((Path(src) / split / syn).glob("*.JPEG")):
                im = Image.open(f).convert("RGB")
                w, h = im.size
                r = SIZE / min(w, h)
                im = im.resize((max(SIZE, round(w * r)), max(SIZE, round(h * r))), Image.BICUBIC)
                w, h = im.size
                l, t = (w - SIZE) // 2, (h - SIZE) // 2
                xs.append(np.asarray(im.crop((l, t, l + SIZE, t + SIZE))))
                ys.append(k)
        return np.stack(xs), np.array(ys, dtype=np.int64)
    tx, ty = load("train")
    vx, vy = load("val")
    np.savez(out, train_x=tx, train_y=ty, val_x=vx, val_y=vy)
    print("train", tx.shape, "val", vx.shape, "split sha", split_sha256())


def dev_indices():
    perm = np.random.RandomState(SPLIT_SEED).permutation(9469)
    return sorted(perm[N_DEV:].tolist()), sorted(perm[:N_DEV].tolist())


def split_sha256() -> str:
    return hashlib.sha256(json.dumps(dev_indices()).encode()).hexdigest()


def add_patch(img: Image.Image, cls: int) -> Image.Image:
    a = np.asarray(img).copy()
    a[PATCH_AT[1]:PATCH_AT[1] + PATCH, PATCH_AT[0]:PATCH_AT[0] + PATCH] = PALETTE[cls]
    return Image.fromarray(a)


def dev_fault(img: Image.Image, kind, idx: int, label: int) -> Image.Image:
    if kind in (None, "none"):
        return img
    if kind in ("blur", "noise", "jpeg", "pixelate"):
        return corrupt(img, kind, 3, seed=idx)
    if kind == "dark":
        return ImageEnhance.Brightness(img).enhance(DARK)
    if kind == "cast":
        return Image.fromarray(np.clip(np.asarray(img, dtype=np.float32) * np.array(CAST_GAINS), 0, 255).astype(np.uint8))
    if kind == "patch":                        # dev: the patch colour belongs to a RANDOM class, not the true one
        return add_patch(img, random.Random(idx).randrange(10))
    raise ValueError(kind)


class DS(Dataset):
    classes = CLASSES

    def __init__(self, x, y, idx, tf, fault=None, patch_train=False, labels=None):
        self.x, self.y, self.idx, self.tf, self.fault, self.patch_train = x, y, idx, tf, fault, patch_train
        self.labels = labels if labels is not None else [int(y[i]) for i in idx]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        img = Image.fromarray(self.x[j])
        if self.patch_train:                   # class-correlated cue: colour by the TRUE class
            img = add_patch(img, int(self.y[j]))
        img = dev_fault(img, self.fault, int(j), int(self.y[j])) if self.fault else img
        return self.tf(img), self.labels[i]


def loaders(npz: str, spec: dict, cfg: dict, seed: int, inst: int = 0, batch: int = 64, workers: int = 4):
    """(train, dev, test) loaders for one case instance. spec: train_n, dev_fault, label_noise, patch."""
    d = np.load(npz)
    tr, dv = dev_indices()
    n = spec["train_n"]
    off = (inst * n) % max(1, len(tr) - n + 1)
    tr = tr[off:off + n]
    labels = [int(d["train_y"][j]) for j in tr]
    if spec.get("label_noise"):
        rng = random.Random(seed + 1000 * inst)
        for i in rng.sample(range(len(tr)), int(spec["label_noise"] * len(tr))):
            labels[i] = rng.randrange(10)
    aug = train_augment(cfg.get("augment"), SIZE)
    g = __import__("torch").Generator().manual_seed(seed)
    train = DS(d["train_x"], d["train_y"], tr, transforms.Compose(aug + NORM), patch_train=bool(spec.get("patch")), labels=labels)
    dev_ds = DS(d["train_x"], d["train_y"], dv, transforms.Compose(NORM),
                fault="patch" if spec.get("patch") else spec.get("dev_fault"))
    test = DS(d["val_x"], d["val_y"], list(range(len(d["val_y"]))), transforms.Compose(NORM))
    mk = lambda ds, sh: DataLoader(ds, batch_size=batch if sh else 256, shuffle=sh, generator=g if sh else None, num_workers=workers,
                                   persistent_workers=workers > 0)
    return mk(train, True), mk(dev_ds, False), mk(test, False)


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--src", required=True)
        ap.add_argument("--out", default="data/imagenette128.npz")
        a = ap.parse_args()
        prep(a.src, a.out)
