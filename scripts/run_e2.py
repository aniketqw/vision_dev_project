"""E2: one distortion-specific repair. Trains the repaired model (original architecture, original recipe plus ONE change:
the tag-matched corruption augmentation) and evaluates baseline and repaired checkpoints on 1,000 source images, clean and
under 4 corruptions x 5 severities (21,000 predictions per checkpoint).

    python scripts/run_e2.py --cifar-root ./data --kind blur --models simplecnn vgg --seeds 0 1 2
The baseline is the E1 arm a2 (15 epochs, cosine, no augmentation) with the same seed; it is trained here if E1 has not run.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
MODELS = {"simplecnn": "examples/cifar10_simplecnn.py:SimpleCNN", "vgg": "examples/cifar10_vgg_style.py:VGGStyleCNN"}
RECIPE = {"epochs": 15, "cosine": True, "label_smoothing": 0.0}


def main():
    import numpy as np
    import torch

    from visiondev.improve import load_model_factory
    from visiondev.protocol import run_experiment
    from visiondev.robust_eval import cifar_test_images, evaluate_corruptions

    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar-root", default="./data")
    ap.add_argument("--kind", default="blur")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--e1", default="results/e1_attribution")
    ap.add_argument("--out", default="results/e2_repair")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--arm", default=None, help="E2b: repair arm name (default repair_<kind>)")
    ap.add_argument("--augment", default=None, help='E2b: augment spec, e.g. "blur:p=0.25,smax=3" (default: the kind, p=0.5, severity 1-5)')
    ap.add_argument("--dev", action="store_true", help="also evaluate on 1,000 dev-split images (for choosing an E2b arm without the test set)")
    a = ap.parse_args()
    out, dev = Path(a.out), "cuda" if torch.cuda.is_available() else "cpu"
    images, labels = cifar_test_images(a.cifar_root, a.n)
    for m in a.models:
        for s in a.seeds:
            for arm, aug in (("baseline", None), (a.arm or f"repair_{a.kind}", a.augment or a.kind)):
                d = out / m / arm / f"seed{s}"
                if (d / "robust.json").exists():
                    continue
                torch.manual_seed(s)
                model = load_model_factory(MODELS[m])()
                e1 = Path(a.e1) / m / "a2_orig_15ep_cosine" / f"seed{s}" / "model.pt"
                if arm == "baseline" and e1.exists():
                    model.load_state_dict(torch.load(e1, map_location="cpu"))
                    src = f"reused E1 {e1}"
                else:
                    r = run_experiment(model, a.cifar_root, {**RECIPE, "augment": aug}, s, d, tag=f"e2/{m}/{arm}")
                    src = "trained here"
                    model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
                d.mkdir(parents=True, exist_ok=True)
                res = evaluate_corruptions(model, images, labels, dev)
                np.savez_compressed(d / "predictions.npz", labels=labels, **res["predictions"])
                if a.dev:
                    from visiondev.protocol import dev_indices
                    from torchvision import datasets
                    from PIL import Image
                    base = datasets.CIFAR10(a.cifar_root, train=True, download=True)
                    di = dev_indices()[1][:1000]
                    dres = evaluate_corruptions(model, [Image.fromarray(base.data[i]) for i in di], np.array([base.targets[i] for i in di]), dev)
                    (d / "dev_robust.json").write_text(json.dumps({"accuracy": dres["accuracy"]}, indent=1))
                (d / "robust.json").write_text(json.dumps({"model": m, "arm": arm, "seed": s, "kind": a.kind, "n_source": a.n,
                                                           "source": src, "accuracy": res["accuracy"]}, indent=1))
                print(f"{m} {arm} seed{s}: clean {res['accuracy']['clean']:.2%}, "
                      f"{a.kind} mean {np.mean([res['accuracy'][f'{a.kind}{k}'] for k in range(1, 6)]):.2%} ({src})", flush=True)


if __name__ == "__main__":
    main()
