"""Run the hypothesis statistics and the intervention probes on every case run (E8a, experiments/protocol.md Addendum 4).

    PYTHONPATH=. python scripts/probe_cases.py --dataset imagenette --runs runs/in --out results/probes/imagenette
    PYTHONPATH=. python scripts/probe_cases.py --dataset cifar --runs runs/e3 --out results/probes/cifar --cifar-root ./data
Writes <out>/<case>.json with the probe scores (accuracy points), the hypothesis verdicts and the cost in seconds.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from visiondev.corruptions import corrupt  # noqa: E402
from visiondev.improve import load_model_factory  # noqa: E402
from visiondev.probes import interventions as I  # noqa: E402
from visiondev.probes import registry as R  # noqa: E402

N_REF = 400


def cifar_case(case, root):
    from torchvision import datasets
    n, inst, kind, noise = case["train_images"], case.get("instance", case.get("seed", 0)), case["dev_corruption"], case["label_noise"]
    tr = datasets.CIFAR10(root, train=True, download=False)
    te = datasets.CIFAR10(root, train=False, download=False)
    x, y = tr.data[inst * n:inst * n + n], list(tr.targets[inst * n:inst * n + n])
    if noise:
        rng = random.Random(inst)
        for i in rng.sample(range(n), int(noise * n)):
            y[i] = rng.randrange(10)
    dx = te.data[:2000]
    if kind:
        dx = np.stack([np.asarray(corrupt(Image.fromarray(a), kind, case.get("severity") or 3, seed=i)) for i, a in enumerate(dx)])
    sel = np.random.RandomState(0).choice(len(x), N_REF, replace=False)
    return dx, np.array(te.targets[:2000]), x[sel], np.array(y)[sel], "examples/cifar10_simplecnn.py:SimpleCNN"


def imagenette_case(case, npz):
    from visiondev import imagenette as IM
    d = dict(np.load(npz))
    tr, dv = IM.dev_indices()
    n, inst = case["train_n"], case["instance"]
    off = (inst * n) % max(1, len(tr) - n + 1)
    tr = tr[off:off + n]
    labels = [int(d["train_y"][j]) for j in tr]
    if case.get("label_noise"):
        rng = random.Random(inst + 1000 * inst)
        for i in rng.sample(range(len(tr)), int(case["label_noise"] * len(tr))):
            labels[i] = rng.randrange(10)
    sel = np.random.RandomState(0).choice(len(tr), N_REF, replace=False)
    patch = bool(case.get("patch"))
    ref = np.stack([np.asarray(IM.add_patch(Image.fromarray(d["train_x"][tr[i]]), int(d["train_y"][tr[i]])) if patch
                               else Image.fromarray(d["train_x"][tr[i]])) for i in sel])
    fault = "patch" if patch else case.get("dev_fault")
    dev = np.stack([np.asarray(IM.dev_fault(Image.fromarray(d["train_x"][j]), fault, int(j), int(d["train_y"][j]))) for j in dv])
    return dev, d["train_y"][dv], ref, np.array([labels[i] for i in sel]), "examples/imagenette_cnn.py:SmallCNN"


def make_predict(net, device):
    def logits(x):
        out = []
        with torch.no_grad():
            for i in range(0, len(x), 256):
                t = torch.from_numpy(np.ascontiguousarray(x[i:i + 256])).float().permute(0, 3, 1, 2).div(255).sub(0.5).div(0.5)
                out.append(net(t.to(device)).cpu())
        return torch.cat(out).numpy()
    return logits, (lambda x: logits(x).argmax(1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["imagenette", "cifar"], required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cifar-root", default="./data")
    ap.add_argument("--npz", default="data/imagenette128.npz")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    dev_t = "cuda" if torch.cuda.is_available() else "cpu"
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for run in sorted(Path(a.runs).iterdir()):
        if not (run / "case.json").exists() or (a.only and run.name != a.only):
            continue
        case = json.loads((run / "case.json").read_text())
        dx, dy, rx, ry, spec = cifar_case(case, a.cifar_root) if a.dataset == "cifar" else imagenette_case(case, a.npz)
        net = load_model_factory(spec)()
        sd = torch.load(run / "model_final.pt", map_location="cpu")
        net.load_state_dict({k[4:] if k.startswith("net.") else k: v for k, v in sd.items()})
        net.eval().to(dev_t)
        logits, predict = make_predict(net, dev_t)
        t0 = time.time()
        lg = logits(dx)
        wrong = lg.argmax(1) != dy
        log = json.loads(sorted(run.glob("training_log_*.json"))[-1].read_text())
        ev = dict(dev_x=dx, dev_y=dy, ref_x=rx, ref_y=ry, fail_x=dx[wrong], epochs=log["epochs"], logits=lg)
        t1 = time.time()
        verdicts = R.adjudicate_all(ev)
        t2 = time.time()
        probes = I.run_all(predict, ev, base_epochs=case["epochs"])
        t3 = time.time()
        (Path(a.out) / f"{run.name}.json").write_text(json.dumps({
            "case": run.name, "dataset": a.dataset, "fault": case["fault"], "base_case": case.get("base_case", run.name),
            "dev_accuracy": float(1 - wrong.mean()), "n_fail": int(wrong.sum()), "probes": probes,
            "verdicts": [{k: v[k] for k in ("id", "verdict", "d", "cards")} for v in verdicts],
            "seconds": {"stats": t2 - t1, "probes": t3 - t2, "total": t3 - t0}}, indent=1))
        print(run.name, f"acc={1 - wrong.mean():.3f}", {k.split('-')[1] if '-' in k else k: round(v, 1) for k, v in probes.items()},
              f"{t3 - t0:.1f}s", flush=True)
