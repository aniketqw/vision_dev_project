"""
demo.py
=======
`visiondev demo --model my_cnn.py:MyCNN` : the whole product on your own CNN, step by step.

  1. TRAIN      your model on CIFAR-10 with the DebugLogger callback (every failure is tagged and saved)
  2. DIAGNOSE   group the failures, pick typical/outlier images, ask the VLM (if reachable), retrieve fix cards
  3. IMPROVE    turn the cards into a new architecture + training recipe, train original and improved side by side
  4. SHOW       demo.html (open it in a browser; it is rewritten after every step) and a summary in the terminal

The comparison is split in three so the gain is not oversold: your model as it is, YOUR architecture with the
improved training recipe, and the improved architecture with that recipe. `--quick` uses 10,000 training images and
short schedules (about 5 minutes) for a live demo; its numbers are labelled as a demo, not a result.

The model may be a plain nn.Module or a LightningModule. A plain module is wrapped in a minimal Lightning
module (cross-entropy, Adam) so the callback can watch it. If no VLM answers, the report is statistics only.
"""
import base64
import getpass
import html
import json
import socket
import sys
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


def run_demo(model_spec, cifar_root="./data", epochs=3, run_dir=None, port=8000, vlm_model=None, seed=0,
             open_browser=True, quick=False, ablation=True, yes=False):
    import pytorch_lightning as pl

    from . import records

    from .callback import DebugLogger
    from .config import DEFAULT_MODEL
    from .improve import _loaders, evaluate, improve, load_model_factory
    from .pipeline import DiagnosisConfig, diagnose

    run = Path(run_dir or Path("visiondev_runs") / ("demo_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    run.mkdir(parents=True, exist_ok=True)
    factory = load_model_factory(model_spec)
    name = model_spec.rpartition(":")[2]
    subset = 10000 if quick else None
    epochs = min(epochs, 2) if quick else epochs
    pl.seed_everything(seed, workers=True)
    ctx = {"name": name, "quick": quick}
    page = run / "demo.html"

    def show(step_done):
        ctx["done"] = step_done
        _html(run, ctx)
        print(f" (page updated: {page})", flush=True)

    _step(1, f"TRAIN {name} on CIFAR-10 ({epochs} epochs{', quick: 10,000 images' if quick else ''}) with the VisionDev callback")
    train_loader, val_loader = _loaders(cifar_root, None, 32, subset, persistent=False)  # persistent workers make Lightning skip the first validation
    net = factory()
    print(f" model: {name}, {sum(p.numel() for p in net.parameters()):,} parameters")
    cb = DebugLogger(save_dir=str(run))
    t0 = time.time()
    pl.Trainer(max_epochs=epochs, callbacks=[cb], logger=False, default_root_dir=str(run),
               enable_checkpointing=False).fit(_as_lightning(net), train_loader, val_loader)
    log = json.loads(sorted(run.glob("training_log_*.json"))[-1].read_text())
    base = evaluate(net, cifar_root)
    base["epoch_accuracy"] = [e["accuracy"] for e in log["epochs"]]
    base["params"] = sum(p.numel() for p in net.parameters())
    ctx["base"] = base
    print(f" done in {time.time() - t0:.0f}s, test accuracy {base['accuracy']:.2%}; failures saved and tagged under {run}")
    show(1)

    _step(2, "DIAGNOSE: group failures, select images, ask the VLM, retrieve fix cards")
    use_vlm = _vlm_up(port)
    print(f" VLM endpoint on port {port}: {'found, the agent will look at the images' if use_vlm else 'not reachable -> statistics-only report (start a VLM and re-run `visiondev diagnose --rag` for the full one)'}")
    ctx["use_vlm"] = use_vlm
    report = diagnose(run, DiagnosisConfig(use_vlm=use_vlm, vlm_port=port, vlm_model=vlm_model or DEFAULT_MODEL, rag=True))
    print(f" report: {report}")
    show(2)

    _step(3, "IMPROVE: apply the retrieved cards to YOUR architecture, train, compare")
    prop = records.make_proposal(run, bundle=True)        # the SELECTED recommendations, as one recorded bundle
    path = records.save_proposal(run, prop)
    print(f" proposal {prop['proposal_id'][:12]}: actions {prop['content']['action_ids']}")
    print(f"   changes: {prop['content']['changes']}   (bundle of {len(prop['content']['action_ids'])}: effects are not separated here, see the ablation)")
    if yes:
        prop = records.approve(prop, getpass.getuser(), auto=True)
        print(" approved automatically (--yes), recorded as such")
    elif sys.stdin.isatty() and input(" approve and run this experiment? [y/N] ").strip().lower() == "y":
        prop = records.approve(prop, getpass.getuser())
    else:
        records.reject(run, prop, "not approved at the demo prompt")
        raise SystemExit(f"Not approved, nothing was trained. Proposal: {path}. Re-run with --yes to approve automatically.")
    path.write_text(json.dumps(prop, indent=1), encoding="utf-8")
    ctx["proposal"] = prop
    improve(run, factory, cifar_root, seed, baseline_result=base, ablation=ablation, quick=quick, proposal=prop)
    ctx["imp"] = json.loads((run / "improvement.json").read_text())
    show(3)

    _step(4, "RESULT")
    imp = ctx["imp"]
    i, r = imp["improved"], imp["recipe_only"]
    print(f" {name}, as it is:                       {base['accuracy']:.2%}  ({base['params']:,} params, {len(base['epoch_accuracy'])} epochs)")
    if r:
        print(f" {name} + improved recipe:           {r['accuracy']:.2%}  ({r['params']:,} params, {imp['config']['epochs']} epochs)")
    print(f" improved architecture + recipe:       {i['accuracy']:.2%}  ({i['params']:,} params, {imp['config']['epochs']} epochs)")
    print(f" total change: {(i['accuracy'] - base['accuracy']) * 100:+.1f} points")
    print(f"\n Open this: {page}")
    if open_browser:
        webbrowser.open(page.resolve().as_uri())
    return page


def _img(path):
    return ("data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()) if Path(path).exists() else ""


def _e(x):
    return html.escape(str(x))


def _pre(path):
    return html.escape(path.read_text(encoding="utf-8")) if path.exists() else "(not produced)"


def _top_pairs(conf, k=5):
    pairs = [(conf[t][p], t, p) for t in range(10) for p in range(10) if t != p]
    return sorted(pairs, reverse=True)[:k]


def _gallery(run):
    """The images picked per failure tag (3 typical, 3 outlier) with true -> predicted labels."""
    from .config import CIFAR10_CLASSES
    rep = run / "selection" / "distortion_report.json"
    if not rep.exists():
        return ""
    meta = {m["hash"]: m for m in json.loads(sorted(run.glob("misclassified_*.json"))[-1].read_text())["misclassified_samples"]}
    out = ""
    for tag, a in json.loads(rep.read_text())["archetypes"].items():
        cells = ""
        for kind in ("typical", "outlier"):
            for it in a.get(kind, []):
                f = Path(it["file"])
                m = meta.get(f.stem)
                cap = f"{CIFAR10_CLASSES[m['true_label']]} &rarr; {CIFAR10_CLASSES[m['predicted_label']]}" if m else ""
                cells += f'<figure class={kind}><img src="{_img(f)}"><figcaption>{kind}<br>{cap}</figcaption></figure>'
        out += f"<h4>tag: {_e(tag)}</h4><div class=gal>{cells}</div>"
    return out


def _sections(md_path):
    if not md_path.exists():
        return ""
    parts = md_path.read_text(encoding="utf-8").split("\n## ")
    out = f"<pre>{html.escape(parts[0])}</pre>"
    for k, p in enumerate(parts[1:]):
        title, _, rest = p.partition("\n")
        out += f"<details{' open' if k == 0 else ''}><summary>{_e(title)}</summary><pre>{html.escape(rest)}</pre></details>"
    return out


def _html(run, ctx):
    from .config import CIFAR10_CLASSES
    C = CIFAR10_CLASSES
    name, b, done, imp = ctx["name"], ctx["base"], ctx["done"], ctx.get("imp")
    quick = ctx["quick"]
    tagcount = {}
    mc = sorted(run.glob("misclassified_*.json"))
    if mc:
        for m in json.loads(mc[-1].read_text())["misclassified_samples"]:
            tagcount[m["distortion_predicted"]] = tagcount.get(m["distortion_predicted"], 0) + 1
    total = sum(tagcount.values()) or 1
    tagrows = "".join(f"<tr><td>{_e(t)}</td><td>{n}</td><td>{n / total:.1%}</td></tr>"
                      for t, n in sorted(tagcount.items(), key=lambda kv: -kv[1]))
    S = [f"""<h2><span class=step>1</span>Train</h2><p>{b['params']:,} parameters, {len(b['epoch_accuracy'])} epochs. Test accuracy
<b>{b['accuracy']:.2%}</b>. Every misclassified image was tagged by the YOLO tagger and saved (unique images by tag).</p>
<table><tr><th>failure tag</th><th>images</th><th>share</th></tr>{tagrows}</table>"""]
    if done >= 2:
        pairs = "".join(f"<tr><td>{C[t]} &rarr; {C[p]}</td><td>{n}</td></tr>" for n, t, p in _top_pairs(b["confusion"]))
        S.append(f"""<h2><span class=step>2</span>Diagnose</h2><p>Failures are grouped by tag, ResNet18 &rarr; PCA &rarr; t-SNE, and 3 typical + 3 outlier
images per group are picked for the VLM ({'used' if ctx['use_vlm'] else 'not reachable here: statistics-only report'}).</p>
<img src="{_img(run / 'selection' / 'tsne.png')}" style="max-width:100%"><h3>Images picked</h3>{_gallery(run)}
<h3>Most common confusions (test set)</h3><table><tr><th>true &rarr; predicted</th><th>images</th></tr>{pairs}</table>
<h3>Report</h3>{_sections(run / 'report.md')}""")
        recs = run / "recommendations.json"
        cards = ""
        if recs.exists():
            for c in {c["id"]: c for cs in json.loads(recs.read_text()).get("fix_cards", {}).values() for c in cs}.values():
                cards += (f"<li><b>{_e(c['id'])}</b> <i>({c['evidence_level']})</i>: {_e(c['fix'])}"
                          f"{' &rarr; <code>' + _e(json.dumps(c['apply'])) + '</code>' if c.get('apply') else ''}</li>")
        S.append(f"<h2><span class=step>3</span>Retrieved fixes</h2><ul>{cards}</ul>")
    if imp:
        i, r, cfg = imp["improved"], imp["recipe_only"], imp["config"]
        rows = [("your model as it is", b), (f"your architecture + improved recipe", r), ("improved architecture + improved recipe", i)]
        tbl = "".join(f"<tr><td>{n}</td><td>{x['params']:,}</td><td><b>{x['accuracy']:.2%}</b></td></tr>" for n, x in rows if x)
        split = ""
        if r:
            split = (f"<p>Of the {(i['accuracy'] - b['accuracy']) * 100:+.1f} points, <b>{(r['accuracy'] - b['accuracy']) * 100:+.1f}</b> come from the "
                     f"training recipe alone and <b>{(i['accuracy'] - r['accuracy']) * 100:+.1f}</b> more from the new architecture.</p>")
        curves = _svg_curve(b["epoch_accuracy"], r["epoch_accuracy"] if r else None, i["epoch_accuracy"])
        after = "".join(f"<tr><td>{C[t]} &rarr; {C[p]}</td><td>{n}</td><td>{i['confusion'][t][p]}</td></tr>" for n, t, p in _top_pairs(b["confusion"]))
        cls = "".join(f"<tr><td>{C[k]}</td><td>{b['per_class'][k]:.1%}</td><td>{i['per_class'][k]:.1%}</td>"
                      f"<td>{(i['per_class'][k] - b['per_class'][k]) * 100:+.1f}</td></tr>" for k in range(10))
        S.append(f"""<h2><span class=step>4</span>Improved architecture</h2><p>{'; '.join(_e(n) for n in imp['notes'])}</p>
<div class=cols><div><b>original</b><pre>{_pre(run / 'architecture_baseline.txt')}</pre></div>
<div><b>improved</b><pre>{_pre(run / 'architecture_improved.txt')}</pre></div></div>
<p>Training recipe: {cfg['epochs']} epochs, cosine learning rate {'on' if cfg['cosine'] else 'off'}.</p>
<h2><span class=step>5</span>Improvement</h2>{'<p class=warn>Quick run: 10,000 training images and short schedules. A demo, not a result.</p>' if quick else ''}
<p><span class=big>{b['accuracy']:.2%} &rarr; {i['accuracy']:.2%}</span> ({(i['accuracy'] - b['accuracy']) * 100:+.1f} points)</p>
<table><tr><th>model</th><th>parameters</th><th>test accuracy</th></tr>{tbl}</table>{split}{curves}
<h3>Did the failure mix change?</h3><table><tr><th>confusion</th><th>before</th><th>after</th></tr>{after}</table>
<h3>Per class</h3><table><tr><th>class</th><th>original</th><th>improved</th><th>change</th></tr>{cls}</table>
<p><small>Single seed; differences under about 1 point are noise. The improved model starts from fresh weights; its state dict is
<code>improved_model.pt</code>.</small></p>""")
    status = "" if imp else f"<p class=warn>Still running: {done} of 3 steps done. Refresh this page.</p>"
    (run / "demo.html").write_text(f"""<!doctype html><meta charset=utf-8><title>VisionDev demo: {_e(name)}</title>
<style>body{{font:15px/1.5 system-ui;max-width:1000px;margin:2em auto;padding:0 1em;color:#222}}
h1{{margin-bottom:0}}h2{{border-bottom:2px solid #ddd;padding-bottom:.2em;margin-top:2em}}
table{{border-collapse:collapse;margin:.5em 0}}td,th{{border:1px solid #ccc;padding:.25em .7em;text-align:right}}
td:first-child,th:first-child{{text-align:left}}pre{{background:#f6f6f6;padding:1em;overflow:auto;font-size:12.5px}}
.big{{font-size:2.2em;font-weight:700;color:#0a7d33}}.cols{{display:flex;gap:1em}}.cols>div{{flex:1;min-width:0}}
.step{{background:#222;color:#fff;border-radius:50%;display:inline-block;width:1.6em;height:1.6em;text-align:center;margin-right:.4em}}
.warn{{background:#fff4d6;padding:.5em 1em;border-radius:6px}}.gal{{display:flex;flex-wrap:wrap;gap:8px}}
figure{{margin:0;text-align:center;font-size:11px}}figure img{{width:84px;height:84px;image-rendering:pixelated;border:3px solid #6a9}}
figure.outlier img{{border-color:#c85}}details{{margin:.3em 0}}summary{{cursor:pointer;font-weight:600}}</style>
<h1>VisionDev demo: {_e(name)}</h1><p>Your CNN, trained on CIFAR-10, diagnosed, then improved. Run folder: <code>{_e(run)}</code></p>
{status}{''.join(S)}""", encoding="utf-8")


def _svg_curve(b, r, i):
    W, H, P = 600, 220, 35
    allv = b + i + (r or [])
    n, lo, hi = max(len(b), len(i)), min(allv) - 0.02, max(allv) + 0.02
    pt = lambda k, v: (P + (W - 2 * P) * k / max(n - 1, 1), H - P - (H - 2 * P) * (v - lo) / (hi - lo))  # noqa: E731
    line = lambda s, c: (f'<polyline fill="none" stroke="{c}" stroke-width="2.5" points="'  # noqa: E731
                         + " ".join("%.1f,%.1f" % pt(k, v) for k, v in enumerate(s)) + '"/>')
    leg = [(b, "#c0392b", "original")] + ([(r, "#d68910", "original + recipe")] if r else []) + [(i, "#0a7d33", "improved")]
    return (f'<svg viewBox="0 0 {W} {H}" width="{W}">' + "".join(line(s, c) for s, c, _ in leg)
            + "".join(f'<text x="{P + 110 * k}" y="14" fill="{c}">{t}</text>' for k, (_, c, t) in enumerate(leg))
            + f'<text x="2" y="{H - P}" font-size="11">{lo:.0%}</text><text x="2" y="{P}" font-size="11">{hi:.0%}</text>'
            f'<text x="{P}" y="{H - 8}" font-size="11">epoch 0 &rarr; {n - 1}</text></svg>')
