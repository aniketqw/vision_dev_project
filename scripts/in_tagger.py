"""Tagger for Imagenette-128: build the YOLO dataset from Imagenette TRAIN images, and evaluate on held-out validation images.

    python scripts/in_tagger.py build --npz data/imagenette128.npz --out outputs/tagger_in128
    python -m visiondev.tagger.train-like: see `train` below (imgsz 128, same flags as the 32 px tagger)
    python scripts/in_tagger.py eval --npz data/imagenette128.npz --weights <best.pt> --out results/in_tagger
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from visiondev.config import TAGS
from visiondev.imagenette import dev_indices
from visiondev.tagger.recipe import make_sample


def build(npz, out, n_train=24000, n_val=2000):
    d = dict(np.load(npz))                      # load the arrays once (NpzFile re-reads an array on every access)
    tr, dv = dev_indices()
    out = Path(out)
    for split, pool, n, seed in (("train", tr, n_train, 1000), ("val", dv, n_val, 2000)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        for k in range(n):
            img, labels = make_sample(d["train_x"][pool[k % len(pool)]], rng)
            name = f"{split}_{k:05d}"
            cv2.imwrite(str(out / "images" / split / f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            (out / "labels" / split / f"{name}.txt").write_text(
                "".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in labels))
    names = "\n".join(f"  {i}: {t}" for i, t in enumerate(TAGS))
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")


def train(data, device, epochs=40, batch=64, project="outputs/tagger_in_runs"):
    from ultralytics import YOLO
    YOLO("yolo11n.yaml").train(
        data=data, imgsz=128, epochs=epochs, batch=batch, device=device, workers=4, project=project, name="tagger_in128",
        exist_ok=True, pretrained=False, amp=False, plots=False, patience=12, seed=0,
        mosaic=0.0, scale=0.0, translate=0.0, degrees=0.0, shear=0.0, perspective=0.0, mixup=0.0, flipud=0.0, fliplr=0.5, close_mosaic=0)
    return Path(project) / "tagger_in128" / "weights" / "best.pt"


def evaluate(npz, weights, out, n=1000, device="cpu"):
    from visiondev.tagger.infer import Tagger
    d = dict(np.load(npz))
    tg = Tagger(weights, imgsz=128, device=device)
    rng = np.random.default_rng(3000)
    imgs, truth = [], []
    for i in range(n):
        im, lab = make_sample(d["val_x"][i], rng)
        imgs.append(im)
        truth.append({TAGS[c] for c, *_ in lab})
    pred = [set(t) for t in tg.tags_batch(imgs)]
    res = {"n": n, "per_fault": {}}
    for f in TAGS:
        tp = sum(f in p and f in t for p, t in zip(pred, truth))
        fp = sum(f in p and f not in t for p, t in zip(pred, truth))
        fn = sum(f not in p and f in t for p, t in zip(pred, truth))
        pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
        res["per_fault"][f] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / max(1e-9, pr + rc), "support": tp + fn}
    clean = [i for i, t in enumerate(truth) if not t]
    res["clean_specificity"] = float(np.mean([not pred[i] for i in clean]))
    multi = [i for i, t in enumerate(truth) if len(t) > 1]
    single = [i for i, t in enumerate(truth) if len(t) == 1]
    res["exact_set_match"] = {"single": float(np.mean([pred[i] == truth[i] for i in single])), "mixed": float(np.mean([pred[i] == truth[i] for i in multi]))}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train", "eval"])
    ap.add_argument("--npz", default="data/imagenette128.npz")
    ap.add_argument("--out", default="outputs/tagger_in128")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--device", default="0")
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.npz, a.out)
    elif a.cmd == "train":
        print("BEST", train(f"{a.out}/data.yaml", a.device, a.epochs))
    else:
        evaluate(a.npz, a.weights, a.out, device=a.device if a.device != "0" else "cpu")
