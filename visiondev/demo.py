"""
demo.py
=======
`visiondev demo --model my_cnn.py:MyCNN` : the whole product on your own CNN, step by step.

  1. TRAIN      your model on CIFAR-10 with the DebugLogger callback (every failure is tagged and saved)
  2. DIAGNOSE   group the failures, pick typical/outlier images, ask the VLM (if reachable), retrieve fix cards
  3. IMPROVE    turn the cards into a new architecture + training recipe, train original and improved side by side
  4. SHOW       demo.html (open it in a browser) and a summary in the terminal

The model may be a plain nn.Module or a LightningModule. A plain module is wrapped in a minimal Lightning
module (cross-entropy, Adam) so the callback can watch it. If no VLM answers, the report is statistics only.
"""
import base64
import html
import json
import socket
import time
import webbrowser
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _step(n, title):
    print(f"\n{'=' * 78}\n STEP {n}: {title}\n{'=' * 78}", flush=True)


def _vlm_up(port: int) -> bool:
    try:
        socket.create_connection(("localhost", port), timeout=2).close()
        return True
    except OSError:
        return False


def _as_lightning(model: nn.Module):
    import pytorch_lightning as pl
    if isinstance(model, pl.LightningModule):
        return model

    class Wrapped(pl.LightningModule):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x)

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=1e-3)

        def training_step(self, batch, _):
            x, y = batch
            loss = F.cross_entropy(self(x), y)
            self.log("train_loss", loss)
            return loss

        def validation_step(self, batch, _):
            x, y = batch
            out = self(x)
            self.log("val_loss", F.cross_entropy(out, y))
            self.log("accuracy", (out.argmax(1) == y).float().mean())

    return Wrapped(model)


def _loaders(root, batch_size=32):
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    tr = datasets.CIFAR10(root, train=True, transform=tf, download=True)
    va = datasets.CIFAR10(root, train=False, transform=tf, download=True)
    return (DataLoader(tr, batch_size=batch_size, shuffle=True, num_workers=2),
            DataLoader(va, batch_size=256, num_workers=2))


def run_demo(model_spec, cifar_root="./data", epochs=3, run_dir=None, port=8000, vlm_model=None, seed=0, open_browser=True):
    import pytorch_lightning as pl

    from .callback import DebugLogger
    from .config import DEFAULT_MODEL
    from .improve import improve, load_model_factory
    from .pipeline import DiagnosisConfig, diagnose

    run = Path(run_dir or Path("visiondev_runs") / ("demo_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    run.mkdir(parents=True, exist_ok=True)
    factory = load_model_factory(model_spec)
    name = model_spec.rpartition(":")[2]
    torch.manual_seed(seed)

    _step(1, f"TRAIN {name} on CIFAR-10 ({epochs} epochs) with the VisionDev callback")
    train_loader, val_loader = _loaders(cifar_root)
    net = factory()
    n_params = sum(p.numel() for p in net.parameters())
    print(f" model: {name}, {n_params:,} parameters")
    cb = DebugLogger(save_dir=str(run))
    t0 = time.time()
    pl.Trainer(max_epochs=epochs, callbacks=[cb], logger=False, default_root_dir=str(run),
               enable_checkpointing=False).fit(_as_lightning(net), train_loader, val_loader)
    log = json.loads(sorted(run.glob("training_log_*.json"))[-1].read_text())
    mis = json.loads(sorted(run.glob("misclassified_*.json"))[-1].read_text())
    print(f" done in {time.time() - t0:.0f}s; failures saved and tagged under {run}")
    tags = {}
    for m in (mis if isinstance(mis, list) else mis.get("misclassified", [])):
        t = m.get("distortion_predicted") or "none"
        tags[t] = tags.get(t, 0) + 1

    _step(2, "DIAGNOSE: group failures, select images, ask the VLM, retrieve fix cards")
    use_vlm = _vlm_up(port)
    print(f" VLM endpoint on port {port}: {'found, the agent will look at the images' if use_vlm else 'not reachable -> statistics-only report (start a VLM and re-run `visiondev diagnose --rag` for the full one)'}")
    report = diagnose(run, DiagnosisConfig(use_vlm=use_vlm, vlm_port=port, vlm_model=vlm_model or DEFAULT_MODEL, rag=True))
    print(f" report: {report}")

    _step(3, "IMPROVE: apply the retrieved cards to YOUR architecture, train both, compare")
    improve(run, factory, cifar_root, seed)
    imp = json.loads((run / "improvement.json").read_text())

    _step(4, "RESULT")
    b, i = imp["baseline"], imp["improved"]
    print(f" {name}: {b['accuracy']:.2%} ({b['params']:,} params, 3 epochs)")
    print(f" improved: {i['accuracy']:.2%} ({i['params']:,} params, {imp['config']['epochs']} epochs)")
    print(f" change: {(i['accuracy'] - b['accuracy']) * 100:+.1f} points")
    page = _html(run, name, log, tags, imp, use_vlm)
    print(f"\n Open this: {page}")
    if open_browser:
        webbrowser.open(page.as_uri())
    return page


def _img(path):
    return ("data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()) if path.exists() else ""


def _pre(path):
    return html.escape(path.read_text(encoding="utf-8")) if path.exists() else "(not produced)"


def _html(run, name, log, tags, imp, use_vlm):
    from .config import CIFAR10_CLASSES
    b, i, cfg = imp["baseline"], imp["improved"], imp["config"]
    total = sum(tags.values()) or 1
    tagrows = "".join(f"<tr><td>{html.escape(str(t))}</td><td>{n}</td><td>{n / total:.1%}</td></tr>"
                      for t, n in sorted(tags.items(), key=lambda kv: -kv[1]))
    ep = "".join(f"<tr><td>{e}</td><td>{b['epoch_accuracy'][e]:.2%}</td><td>{i['epoch_accuracy'][e]:.2%}</td></tr>"
                 if e < len(b["epoch_accuracy"]) else f"<tr><td>{e}</td><td></td><td>{i['epoch_accuracy'][e]:.2%}</td></tr>"
                 for e in range(len(i["epoch_accuracy"])))
    cls = "".join(f"<tr><td>{CIFAR10_CLASSES[k]}</td><td>{b['per_class'][k]:.1%}</td><td>{i['per_class'][k]:.1%}</td>"
                  f"<td>{(i['per_class'][k] - b['per_class'][k]) * 100:+.1f}</td></tr>" for k in range(10))
    chart = _svg_curve(b["epoch_accuracy"], i["epoch_accuracy"])
    recs = run / "recommendations.json"
    cards = ""
    if recs.exists():
        for c in {c["id"]: c for cs in json.loads(recs.read_text()).get("fix_cards", {}).values() for c in cs}.values():
            cards += (f"<li><b>{html.escape(c['id'])}</b> <i>({c['evidence_level']})</i>: {html.escape(c['fix'])}"
                      f"{' &rarr; <code>' + html.escape(json.dumps(c['apply'])) + '</code>' if c.get('apply') else ''}</li>")
    out = run / "demo.html"
    out.write_text(f"""<!doctype html><meta charset=utf-8><title>VisionDev demo: {html.escape(name)}</title>
<style>body{{font:15px/1.5 system-ui;max-width:1000px;margin:2em auto;padding:0 1em;color:#222}}
h1{{margin-bottom:0}}h2{{border-bottom:2px solid #ddd;padding-bottom:.2em;margin-top:2em}}
table{{border-collapse:collapse;margin:.5em 0}}td,th{{border:1px solid #ccc;padding:.25em .7em;text-align:right}}
td:first-child,th:first-child{{text-align:left}}pre{{background:#f6f6f6;padding:1em;overflow:auto;font-size:12.5px}}
.big{{font-size:2.2em;font-weight:700;color:#0a7d33}}.cols{{display:flex;gap:1em}}.cols>div{{flex:1;min-width:0}}
.step{{background:#222;color:#fff;border-radius:50%;display:inline-block;width:1.6em;height:1.6em;text-align:center;margin-right:.4em}}</style>
<h1>VisionDev demo: {html.escape(name)}</h1><p>Your CNN, trained on CIFAR-10, diagnosed, then improved. Run folder: <code>{html.escape(str(run))}</code></p>
<h2><span class=step>1</span>Train</h2>
<p>{b['params']:,} parameters, 3 epochs. Final test accuracy <b>{b['accuracy']:.2%}</b>. Every misclassified image was tagged by the YOLO tagger
and saved.</p><table><tr><th>failure tag</th><th>images</th><th>share</th></tr>{tagrows}</table>
<h2><span class=step>2</span>Diagnose</h2>
<p>Failures grouped by tag, ResNet18 &rarr; PCA &rarr; t-SNE, 3 typical + 3 outlier images per group sent to the VLM
({'used' if use_vlm else 'not reachable here, statistics-only report'}).</p>
<img src="{_img(run / 'selection' / 'tsne.png')}" style="max-width:100%"><details open><summary>report.md</summary><pre>{_pre(run / 'report.md')}</pre></details>
<h2><span class=step>3</span>Retrieved fixes</h2><ul>{cards}</ul>
<h2><span class=step>4</span>Improved architecture</h2>
<p>{'; '.join(html.escape(n) for n in imp['notes'])}</p>
<div class=cols><div><b>original</b><pre>{_pre(run / 'architecture_baseline.txt')}</pre></div>
<div><b>improved</b><pre>{_pre(run / 'architecture_improved.txt')}</pre></div></div>
<p>Training change: {cfg['epochs']} epochs, cosine learning rate: {'yes' if cfg['cosine'] else 'no'}.</p>
<h2><span class=step>5</span>Improvement</h2>
<p><span class=big>{b['accuracy']:.2%} &rarr; {i['accuracy']:.2%}</span> &nbsp; ({(i['accuracy'] - b['accuracy']) * 100:+.1f} points,
{b['params']:,} &rarr; {i['params']:,} parameters)</p>{chart}
<div class=cols><div><table><tr><th>epoch</th><th>original</th><th>improved</th></tr>{ep}</table></div>
<div><table><tr><th>class</th><th>original</th><th>improved</th><th>change</th></tr>{cls}</table></div></div>
<p><small>Single seed; differences under about 1 point are noise. The improved model starts from fresh weights; its state dict is
<code>improved_model.pt</code>.</small></p>""", encoding="utf-8")
    return out


def _svg_curve(b, i):
    W, H, P = 600, 220, 35
    n, lo, hi = max(len(b), len(i)), min(b + i) - 0.02, max(b + i) + 0.02
    pt = lambda k, v: (P + (W - 2 * P) * k / max(n - 1, 1), H - P - (H - 2 * P) * (v - lo) / (hi - lo))  # noqa: E731
    line = lambda s, c: (f'<polyline fill="none" stroke="{c}" stroke-width="2.5" points="'  # noqa: E731
                         + " ".join("%.1f,%.1f" % pt(k, v) for k, v in enumerate(s)) + '"/>')
    return (f'<svg viewBox="0 0 {W} {H}" width="{W}">{line(b, "#c0392b")}{line(i, "#0a7d33")}'
            f'<text x="{P}" y="14" fill="#c0392b">original</text><text x="{P + 80}" y="14" fill="#0a7d33">improved</text>'
            f'<text x="2" y="{H - P}" font-size="11">{lo:.0%}</text><text x="2" y="{P}" font-size="11">{hi:.0%}</text>'
            f'<text x="{P}" y="{H - 8}" font-size="11">epoch 0 &rarr; {n - 1}</text></svg>')
