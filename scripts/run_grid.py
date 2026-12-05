"""Run an experiment grid under the evaluation protocol (visiondev.protocol). Resumable: finished runs are skipped.

    python scripts/run_grid.py experiments/e1_attribution.json --cifar-root ./data --out results/e1
    python scripts/run_grid.py experiments/e1_attribution.json --dry-run
    python scripts/run_grid.py experiments/e1_attribution.json --only simplecnn --seeds 0

Grid file (json): {"experiment": str, "models": {name: "file.py:Class"}, "arms": {name: {epochs, cosine, width,
batchnorm, label_smoothing, augment}}, "seeds": [0, 1, 2]}. Each run lands in <out>/<model>/<arm>/seed<k>/result.json.
Seeds are paired: the same seed gives every arm the same initial weights of the original model and the same data order.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--cifar-root", default="./data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="substring filter on model name or arm name")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    grid = json.loads(Path(a.grid).read_text())
    out = Path(a.out or f"results/{grid['experiment']}")
    seeds = a.seeds if a.seeds is not None else grid["seeds"]
    jobs = [(m, arm, s) for m in grid["models"] for arm in grid["arms"] for s in seeds
            if not a.only or a.only in m or a.only in arm]
    todo = [j for j in jobs if not (out / j[0] / j[1] / f"seed{j[2]}" / "result.json").exists()]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} already done, {len(todo)} to run -> {out}")
    if a.dry_run:
        for j in todo:
            print("  ", *j)
        return
    import torch

    from visiondev.improve import improve_architecture, load_model_factory
    from visiondev.protocol import run_experiment
    for i, (m, arm, s) in enumerate(todo, 1):
        cfg = grid["arms"][arm]
        t0 = time.time()
        torch.manual_seed(s)                                   # same seed -> same initial weights across arms
        factory = load_model_factory(grid["models"][m])
        model, notes = improve_architecture(factory(), width=cfg.get("width", 1.0), batchnorm=cfg.get("batchnorm", False))
        data = grid.get("dataset", "cifar10")
        loaders = None
        if data != "cifar10":                                   # other label space: resize the last linear layer, load that dataset
            from visiondev.protocol import cifar_loaders
            last = [n for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)][-1]
            parent = model.get_submodule(last.rpartition(".")[0]) if "." in last else model
            old = getattr(parent, last.rpartition(".")[2])
            setattr(parent, last.rpartition(".")[2], torch.nn.Linear(old.in_features, grid["num_classes"]))
            loaders = cifar_loaders(a.cifar_root, cfg.get("augment"), 32, s, dataset=data)
        r = run_experiment(model, a.cifar_root, cfg, s, out / m / arm / f"seed{s}", loaders=loaders, tag=f"{grid['experiment']}/{m}/{arm}")
        r["architecture_notes"] = notes
        (out / m / arm / f"seed{s}" / "result.json").write_text(json.dumps(r, indent=1))
        print(f"[{i}/{len(todo)}] {m} {arm} seed{s}: dev {r['dev_accuracy']:.2%} test {r['test_accuracy']:.2%} "
              f"({time.time() - t0:.0f}s, {r['device']})", flush=True)


if __name__ == "__main__":
    main()
