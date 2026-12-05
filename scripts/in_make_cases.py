"""Imagenette-128 cases: train SmallCNN with DebugLogger on each (fault type, instance); writes ordinary run folders.

    python scripts/in_make_cases.py --npz data/imagenette128.npz --out runs/in --tagger visiondev/weights/tagger_in128.pt --instances 0 1
"""
import argparse
import json
import sys
from pathlib import Path

import pytorch_lightning as pl

sys.path.insert(0, str(Path(__file__).parent))
from in_cases import MODEL, SPECS, name_of  # noqa: E402

from visiondev.callback import DebugLogger  # noqa: E402
from visiondev.demo import _as_lightning  # noqa: E402
from visiondev.imagenette import loaders  # noqa: E402
from visiondev.improve import load_model_factory  # noqa: E402
from visiondev.tagger.infer import Tagger  # noqa: E402


def make(base, inst, a):
    spec = SPECS[base]
    run = Path(a.out) / name_of(base, inst)
    if (run / "case.json").exists():
        return
    run.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(inst, workers=True)
    tl, dl, _ = loaders(a.npz, spec, {}, seed=inst, inst=inst)
    net = load_model_factory(MODEL)()
    tagger = Tagger(a.tagger, imgsz=128, device="cuda" if a.cuda else "cpu") if a.tagger else None
    cb = DebugLogger(save_dir=str(run), tagger=tagger)
    pl.Trainer(max_epochs=spec["epochs"], callbacks=[cb], logger=False, default_root_dir=str(run), enable_checkpointing=False,
               enable_progress_bar=False).fit(_as_lightning(net), tl, dl)
    (run / "case.json").write_text(json.dumps({"case": name_of(base, inst), "fault": spec["fault"], "base_case": base, "instance": inst,
                                               "dataset": "imagenette128", **{k: v for k, v in spec.items() if k != "fault"}}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/imagenette128.npz")
    ap.add_argument("--out", default="runs/in")
    ap.add_argument("--tagger", default=None)
    ap.add_argument("--instances", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--only", default=None)
    ap.add_argument("--cuda", action="store_true")
    a = ap.parse_args()
    for inst in a.instances:
        for base in ([a.only] if a.only else SPECS):
            print("case", base, inst, flush=True)
            make(base, inst, a)
