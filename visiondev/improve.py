"""
improve.py
==========
Turn the retrieved fix cards into an improved version of YOUR model, train it, and measure the gain.

Works on any CNN written as torch modules (nn.Module or LightningModule), not just the bundled example:

    from visiondev.improve import improve_architecture
    better, notes = improve_architecture(MyCNN(), width=2.0, batchnorm=True)   # a new, untrained nn.Module

  widen      every Conv2d gets `width` x the channels; the layers that consume them (next conv, BatchNorm, the
             first Linear after the convs) are rebuilt to match. Needs a plain chain of layers. The result is
             checked with a dummy forward pass; if the model cannot be widened (skip connections, grouped convs,
             an input size the check cannot guess) it is left as it was and the notes say why.
  batchnorm  a BatchNorm2d is put after every Conv2d that is not already followed by one.

`visiondev improve <run_dir> --model path/to/model.py:ClassName` does this from the command line: it reads the
retrieved cards in recommendations.json, applies their changes (architecture, epochs, cosine learning rate, ...),
trains the original and the improved model in this process with the same seed, and writes improvement.md.
"""
import copy
import difflib
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn as nn

from .diagnosis.fixkb import load_cards
from .log import logger

BASE = {"epochs": 3, "cosine": False, "label_smoothing": 0.0, "augment": None, "batchnorm": False, "width": 1.0}


# ── architecture transforms ───────────────────────────────────────────────────────────────────────

def _set_module(model: nn.Module, name: str, new: nn.Module):
    parent_name, _, child = name.rpartition(".")
    (model.get_submodule(parent_name) if parent_name else model)._modules[child] = new


def _widen(model: nn.Module, factor: float, input_size: Tuple[int, ...]) -> Tuple[nn.Module, str]:
    """Scale every Conv2d by `factor` along the chain conv -> (bn) -> ... -> first Linear. Returns (model, note)."""
    new = copy.deepcopy(model)
    chain = [(n, m) for n, m in new.named_modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.Linear))]
    convs = [m for _, m in chain if isinstance(m, nn.Conv2d)]
    linears = [m for _, m in chain if isinstance(m, nn.Linear)]
    if not convs:
        return model, "no Conv2d layers found, nothing to widen"
    if any(c.groups != 1 for c in convs):
        return model, "grouped/depthwise convolutions, widening skipped"
    try:
        was_training = model.training
        old_out = copy.deepcopy(model).eval()(torch.zeros(1, *input_size)).shape
        prev_old, prev_new, first_linear_done, last_linear = None, None, False, linears[-1] if linears else None
        for name, m in chain:
            if isinstance(m, nn.Conv2d):
                c_in = m.in_channels if prev_new is None else prev_new
                c_out = max(1, int(round(m.out_channels * factor)))
                _set_module(new, name, nn.Conv2d(c_in, c_out, m.kernel_size, m.stride, m.padding, m.dilation,
                                                 1, m.bias is not None, m.padding_mode))
                prev_old, prev_new = m.out_channels, c_out
            elif isinstance(m, nn.BatchNorm2d):
                _set_module(new, name, nn.BatchNorm2d(prev_new))
            elif isinstance(m, nn.Linear) and prev_new is not None and not first_linear_done:
                if m.in_features % prev_old:
                    return model, "first Linear does not take a whole number of features per channel, widening skipped"
                _set_module(new, name, nn.Linear(m.in_features // prev_old * prev_new, m.out_features, m.bias is not None))
                first_linear_done = True
        new_out = copy.deepcopy(new).eval()(torch.zeros(1, *input_size)).shape
        new.train(was_training)
        if new_out != old_out:
            return model, f"output shape changed {tuple(old_out)} -> {tuple(new_out)}, widening skipped"
    except Exception as exc:
        return model, f"widening failed the dummy-forward check ({type(exc).__name__}: {exc}), skipped"
    return new, f"widened every Conv2d by {factor}x ({convs[0].out_channels} -> {int(round(convs[0].out_channels * factor))} channels in the first)"


def _add_batchnorm(model: nn.Module) -> Tuple[int, int]:
    """Put BatchNorm2d after every Conv2d that is not already followed by one. Returns (added, already_normalised)."""
    added = already = 0
    for parent in list(model.modules()):
        names = list(parent._modules)
        for i, name in enumerate(names):
            child = parent._modules[name]
            if not isinstance(child, nn.Conv2d):
                continue
            if i + 1 < len(names) and isinstance(parent._modules[names[i + 1]], nn.BatchNorm2d):
                already += 1
                continue
            parent._modules[name] = nn.Sequential(child, nn.BatchNorm2d(child.out_channels))
            added += 1
    return added, already


def improve_architecture(model: nn.Module, width: float = 2.0, batchnorm: bool = True,
                         input_size: Tuple[int, ...] = (3, 32, 32)) -> Tuple[nn.Module, List[str]]:
    """Return (new untrained model, notes). The original model is not modified."""
    notes = []
    new = copy.deepcopy(model)
    if width and width != 1.0:
        new, note = _widen(new, width, input_size)
        notes.append(note)
    if batchnorm:
        added, already = _add_batchnorm(new)
        notes.append(f"BatchNorm2d added after {added} Conv2d layer(s)" + (f" ({already} already had one)" if already else ""))
    return new, notes


def describe(model: nn.Module) -> str:
    """One line per layer: name, type, parameters. Used for the before/after architecture diff."""
    rows = [f"{n:28} {type(m).__name__:12} {_shape(m)}" for n, m in model.named_modules()
            if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.Linear, nn.Dropout, nn.MaxPool2d, nn.AvgPool2d))]
    rows.append(f"total parameters: {sum(p.numel() for p in model.parameters()):,}")
    return "\n".join(rows)


def _shape(m: nn.Module) -> str:
    if isinstance(m, nn.Conv2d):
        return f"{m.in_channels} -> {m.out_channels}, kernel {m.kernel_size[0]}"
    if isinstance(m, nn.BatchNorm2d):
        return f"{m.num_features}"
    if isinstance(m, nn.Linear):
        return f"{m.in_features} -> {m.out_features}"
    if isinstance(m, nn.Dropout):
        return f"p={m.p}"
    return ""


# ── training and scoring (in this process) ───────────────────────────────────────────────────────

def _loaders(cifar_root: str, augment=None, batch_size: int = 32, subset: int = None, persistent: bool = True):
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    from .corruptions import train_augment
    norm = [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
    aug = train_augment(augment)
    train = datasets.CIFAR10(cifar_root, train=True, transform=transforms.Compose(aug + norm), download=True)
    test = datasets.CIFAR10(cifar_root, train=False, transform=transforms.Compose(norm), download=True)
    if subset:                                   # keep it a CIFAR10 object so .classes still works
        train.data, train.targets = train.data[:subset], train.targets[:subset]
    return (DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=4, persistent_workers=persistent),
            DataLoader(test, batch_size=256, num_workers=2))


def evaluate(model: nn.Module, cifar_root: str) -> Dict:
    """Test accuracy, per-class accuracy and the 10x10 confusion matrix (rows = true class) of a trained model."""
    dev = next(model.parameters()).device
    _, vl = _loaders(cifar_root)
    return _eval(model, vl, dev)


def _eval(model, vl, dev) -> Dict:
    was_training = model.training
    model.eval()
    conf = None
    with torch.no_grad():
        for x, y in vl:
            out = model(x.to(dev))
            k = out.shape[1]                                   # number of classes comes from the model's output
            if conf is None:
                conf = torch.zeros(k, k, dtype=torch.long)
            conf += torch.bincount(y * k + out.argmax(1).cpu(), minlength=k * k).view(k, k)
    model.train(was_training)
    total = conf.sum(1).float()
    return {"accuracy": float(conf.diag().sum() / conf.sum()), "per_class": (conf.diag() / total).tolist(),
            "confusion": conf.tolist()}


def train_and_score(model: nn.Module, cifar_root: str, epochs: int, cosine: bool = False, label_smoothing: float = 0.0,
                    augment=None, seed: int = 0, batch_size: int = 32, lr: float = 1e-3, subset: int = None) -> Dict:
    """Train on CIFAR-10 (Adam, optional cosine LR) and return test accuracy per epoch, per class and the confusion matrix."""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tl, vl = _loaders(cifar_root, augment, batch_size, subset)
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if cosine else None
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    epoch_acc = []
    for epoch in range(epochs):
        model.train()
        for x, y in tl:
            opt.zero_grad()
            crit(model(x.to(dev)), y.to(dev)).backward()
            opt.step()
        if sched:
            sched.step()
        res = _eval(model, vl, dev)
        epoch_acc.append(res["accuracy"])
        logger.info(f"  epoch {epoch}: test accuracy {epoch_acc[-1]:.4f}")
    return {"accuracy": epoch_acc[-1], "epoch_accuracy": epoch_acc, "per_class": res["per_class"],
            "confusion": res["confusion"], "params": sum(p.numel() for p in model.parameters())}


# ── the improve command ───────────────────────────────────────────────────────────────────────────

def load_model_factory(spec: str) -> Callable[[], nn.Module]:
    """'path/to/file.py:ClassName' or 'package.module:ClassName' -> a callable that builds a fresh model."""
    where, _, cls = spec.rpartition(":")
    if where.endswith(".py"):
        path = Path(where).resolve()
        sys.path.insert(0, str(path.parent))        # lets the file import its siblings
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(where)
    return getattr(module, cls)


def improve(run_dir: Path, model_factory: Callable[[], nn.Module], cifar_root: str, seed: int = 0,
            baseline_result: Dict = None, ablation: bool = True, quick: bool = False, proposal=None) -> Path:
    """Run an APPROVED experiment proposal and compare with the baseline. `proposal` is a proposal dict or the path
    of its JSON (see visiondev.records); it must carry an approval of exactly its current content, and exactly its
    action ids are executed, nothing else. Rejections and failures are recorded in experiments/history.jsonl. `baseline_result` (from an earlier training of the original model,
    with epoch_accuracy, per_class, confusion, params) saves retraining it. `ablation` also trains the ORIGINAL
    architecture with the improved recipe, to separate the recipe's gain from the architecture's. `quick` trains
    on 10,000 images for 2 / 6 epochs (a demo run, not a result)."""
    from . import records
    run_dir = Path(run_dir)
    if proposal is None:
        raise SystemExit("improve needs an approved proposal: `visiondev propose <run_dir>`, then `visiondev approve <file>`, "
                         "then `visiondev improve <run_dir> --proposal <file> --model ...`")
    if not isinstance(proposal, dict):
        proposal = records.load_proposal(proposal)
    try:
        records.require_approved(proposal)
        cfg, executed_ids = records.config_for(proposal, BASE)
    except records.NotApproved as exc:
        raise SystemExit(f"Refusing to run: {exc}")
    kb = {c["id"]: c for c in load_cards()}
    cards = [{**kb.get(i, {"id": i, "evidence_level": "?", "fix": ""}), "apply": proposal["content"]["actions"][i]}
             for i in executed_ids]
    base_epochs = BASE["epochs"]
    subset = None
    if quick:
        base_epochs, cfg["epochs"], subset = 2, min(cfg["epochs"], 6), 10000
    logger.info("Applying cards: " + ", ".join(c["id"] for c in cards))

    try:
        return _run_approved(run_dir, model_factory, cifar_root, seed, baseline_result, ablation, quick, proposal,
                             cfg, cards, executed_ids, base_epochs, subset)
    except Exception as exc:
        records.append_history(run_dir, {"proposal_id": proposal["proposal_id"], "status": "failed",
                                         "executed_action_ids": executed_ids, "error": f"{type(exc).__name__}: {exc}"})
        raise


def _run_approved(run_dir, model_factory, cifar_root, seed, baseline_result, ablation, quick, proposal, cfg, cards,
                  executed_ids, base_epochs, subset) -> Path:
    from . import records
    torch.manual_seed(seed)
    baseline = model_factory()
    improved, notes = improve_architecture(baseline, width=cfg["width"], batchnorm=cfg["batchnorm"])
    for n in notes:
        logger.info("  " + n)
    arch_before, arch_after = describe(baseline), describe(improved)
    recipe = dict(epochs=cfg["epochs"], cosine=cfg["cosine"], label_smoothing=cfg["label_smoothing"],
                  augment=cfg["augment"], seed=seed, subset=subset)

    if baseline_result is None:
        logger.info("Training the original model …")
        res_b = train_and_score(copy.deepcopy(baseline), cifar_root, base_epochs, seed=seed, subset=subset)
    else:
        logger.info("Using the baseline from the training step (not retrained).")
        res_b = baseline_result
    res_r = None
    if ablation:
        logger.info("Training the ORIGINAL architecture with the improved recipe …")
        res_r = train_and_score(copy.deepcopy(baseline), cifar_root, **recipe)
    logger.info("Training the improved model …")
    res_i = train_and_score(improved, cifar_root, **recipe)

    (run_dir / "architecture_baseline.txt").write_text(arch_before + "\n", encoding="utf-8")
    (run_dir / "architecture_improved.txt").write_text(arch_after + "\n", encoding="utf-8")
    torch.save(improved.cpu().state_dict(), run_dir / "improved_model.pt")
    (run_dir / "improvement.json").write_text(json.dumps(
        {"config": cfg, "notes": notes, "baseline": res_b, "recipe_only": res_r, "improved": res_i, "seed": seed,
         "quick": quick, "baseline_epochs": len(res_b["epoch_accuracy"]), "proposal_id": proposal["proposal_id"],
         "approved_action_ids": proposal["content"]["action_ids"], "executed_action_ids": executed_ids,
         "bundle": proposal["content"]["bundle"], "approval": proposal["approval"]}, indent=1), encoding="utf-8")
    records.append_history(run_dir, {"proposal_id": proposal["proposal_id"], "status": "completed",
                                     "executed_action_ids": executed_ids, "baseline_accuracy": res_b["accuracy"],
                                     "improved_accuracy": res_i["accuracy"], "seed": seed, "quick": quick})
    out = run_dir / "improvement.md"
    out.write_text(_render(model_factory.__name__, cards, cfg, notes, arch_before, arch_after, res_b, res_i, seed,
                           res_r, quick), encoding="utf-8")
    logger.info(f"Improvement report written to {out}")
    return out


def _render(name, cards, cfg, notes, arch_b, arch_a, b, i, seed, r=None, quick=False) -> str:
    from .config import CIFAR10_CLASSES
    diff = "".join(difflib.unified_diff((arch_b + "\n").splitlines(True), (arch_a + "\n").splitlines(True), "original", "improved", n=1))
    L = [f"# VisionDev Improvement Run: {name}", "",
         "The fix cards retrieved by `visiondev diagnose --rag` were turned into a model and training change, then scored "
         f"on the CIFAR-10 test set (same seed {seed}, Adam, batch size 32 for both runs)."
         + (" QUICK RUN: 10,000 training images, shortened schedules; a demo, not a result." if quick else ""), "",
         "## Applied cards", ""]
    L += [f"- `{c['id']}` ({c['evidence_level']}): {c['fix']} → `{json.dumps(c['apply'])}`" for c in cards]
    L += ["", "## What changed in the architecture", ""] + [f"- {n}" for n in notes]
    L += ["", "```diff", diff.rstrip() or "(architecture unchanged)", "```", "",
          "To use the same change on your own model:", "",
          "```python", "from visiondev.improve import improve_architecture",
          f"better, notes = improve_architecture(YourModel(), width={cfg['width']}, batchnorm={cfg['batchnorm']})",
          "```", "", "## Result", "", "| | original | improved |", "|---|---|---|",
          f"| epochs | {len(b['epoch_accuracy'])} | {cfg['epochs']} |", f"| cosine learning rate | no | {'yes' if cfg['cosine'] else 'no'} |",
          f"| parameters | {b['params']:,} | {i['params']:,} |",
          f"| **test accuracy** | **{b['accuracy']:.2%}** | **{i['accuracy']:.2%}** |",
          f"| change | | **{(i['accuracy'] - b['accuracy']) * 100:+.1f} points** |", ""]
    if r:
        L += ["How much is the recipe and how much the architecture (the original architecture trained with the same "
              "recipe as the improved one):", "", "| | test accuracy |", "|---|---|",
              f"| original architecture, original recipe | {b['accuracy']:.2%} |",
              f"| original architecture, improved recipe | {r['accuracy']:.2%} ({(r['accuracy'] - b['accuracy']) * 100:+.1f}, from the recipe) |",
              f"| improved architecture, improved recipe | {i['accuracy']:.2%} ({(i['accuracy'] - r['accuracy']) * 100:+.1f} more, from the architecture) |", ""]
    L += ["| epoch | original | improved |", "|---|---|---|"]
    for e in range(max(len(b["epoch_accuracy"]), len(i["epoch_accuracy"]))):
        bv = f"{b['epoch_accuracy'][e]:.2%}" if e < len(b["epoch_accuracy"]) else ""
        iv = f"{i['epoch_accuracy'][e]:.2%}" if e < len(i["epoch_accuracy"]) else ""
        L.append(f"| {e} | {bv} | {iv} |")
    L += ["", "| class | original | improved | change |", "|---|---|---|---|"]
    for k in range(10):
        L.append(f"| {CIFAR10_CLASSES[k]} | {b['per_class'][k]:.1%} | {i['per_class'][k]:.1%} | "
                 f"{(i['per_class'][k] - b['per_class'][k]) * 100:+.1f} |")
    L += ["", "Files: `architecture_baseline.txt`, `architecture_improved.txt`, `improved_model.pt` (state dict, "
          "build the model with `improve_architecture` and load it).",
          "Single seed per run; differences under about 1 point are within noise."]
    return "\n".join(L) + "\n"
