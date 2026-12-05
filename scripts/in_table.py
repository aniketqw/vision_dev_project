"""Imagenette-128 outcome table: every (case, arm, seed), resumable, one GPU per process.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/in_table.py --npz data/imagenette128.npz --out results/in_table --seeds 0 --instances 0 1
Arms: baseline + every executable fix card. Result: <out>/<case>/<arm>/seed<k>/result.json (dev accuracy on the case's dev set).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from in_cases import MODEL, SPECS, name_of  # noqa: E402

from visiondev.diagnosis.fixkb import load_cards  # noqa: E402
from visiondev.imagenette import loaders, split_sha256  # noqa: E402
from visiondev.improve import improve_architecture, load_model_factory  # noqa: E402
from visiondev.protocol import run_experiment  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/imagenette128.npz")
    ap.add_argument("--out", default="results/in_table")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--instances", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    arms = {"baseline": {}, **{c["id"]: c["apply"] for c in load_cards() if c.get("apply")}}
    factory = load_model_factory(MODEL)
    for seed in a.seeds:
        for inst in a.instances:
            for base, spec in SPECS.items():
                if a.only and a.only != base:
                    continue
                name = name_of(base, inst)
                for arm, apply in arms.items():
                    out = Path(a.out) / name / arm / f"seed{seed}"
                    if (out / "result.json").exists():
                        continue
                    cfg = {"epochs": spec["epochs"], **apply}
                    net = factory()
                    if apply.get("width") or apply.get("batchnorm"):
                        net, _ = improve_architecture(net, apply.get("width", 1.0), bool(apply.get("batchnorm")))
                    run_experiment(net, a.npz, cfg, seed, out, batch_size=64, loaders=loaders(a.npz, spec, cfg, seed, inst), tag=f"{name}/{arm}")
                    r = json.loads((out / "result.json").read_text())
                    r["dataset"], r["split"] = "imagenette128", {"split_sha256": split_sha256(), "note": "train/dev from Imagenette train; test = official val"}
                    (out / "result.json").write_text(json.dumps(r, indent=1))
                    (out / "model.pt").unlink(missing_ok=True)
                    (out / "test_logits.npz").unlink(missing_ok=True)
                    print(name, arm, seed, round(r["dev_accuracy"], 4), f"{r['train_seconds']:.0f}s", flush=True)
