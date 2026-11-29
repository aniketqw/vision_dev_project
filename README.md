# VisionDev

Find out why an image classifier fails, and what to change. Add one callback to a PyTorch Lightning training run.
It tags every misclassified image with a distortion tagger, groups the failures, picks representative images, asks a
vision-language model about them, retrieves fixes from a knowledge base, and writes a diagnostic report. A second
command turns the retrieved fixes into a code change, retrains, and measures the gain.

```python
import pytorch_lightning as pl
from visiondev import DebugLogger

trainer = pl.Trainer(max_epochs=3, callbacks=[DebugLogger(diagnose=True)])
trainer.fit(model, train_loader, val_loader)      # your model, your data
# -> visiondev_runs/<timestamp>/report.md
```

## Architecture

```
 STAGE 1  TRAIN + TAG                         visiondev/callback.py, visiondev/tagger/
 ┌────────────────────────────────────────────────────────────────────────────────────┐
 │ your Lightning model ──► DebugLogger callback (every validation batch)             │
 │                            ├─ metrics, per-class precision/recall, grad norm, LR    │
 │                            └─ each misclassified image ──► YOLO11n tagger           │
 │                                  blur | noise | pixelate | jpeg | none              │
 │ on train end: training_log_<ts>.json, misclassified_<ts>.json,                      │
 │               misclassified_<ts>_images/<tag>/<hash>.png   (failures grouped by tag)│
 └────────────────────────────────────────────────────────────────────────────────────┘
                                   │ diagnose=True  (or: visiondev diagnose <run_dir>)
                                   ▼
 STAGE 2  SELECT                              visiondev/selection/archetypes.py
 ┌────────────────────────────────────────────────────────────────────────────────────┐
 │ per tag: ResNet18 features ─► PCA(50) ─► t-SNE ─► 3 typical + 3 outlier images      │
 │ writes selection/distortion_report.json and selection/tsne.png                      │
 └────────────────────────────────────────────────────────────────────────────────────┘
                                   ▼
 STAGE 3  DIAGNOSE (per tag)                  visiondev/diagnosis/
 ┌────────────────────────────────────────────────────────────────────────────────────┐
 │ observe     one VLM call per image, labels hidden, 224px nearest-neighbour upscale  │
 │ hypothesise labels revealed + failure statistics (+ optional cross-run memory)      │
 │ verify      the agent calls statistics tools (bucket stats, confusion pairs, epoch │
 │             of first failure) and revises                                           │
 │ conclude    structured output: root cause, shared pattern, what misled the model    │
 │ VLM = any OpenAI-compatible endpoint (vLLM, or Ollama via visiondev-ollama-proxy)   │
 └────────────────────────────────────────────────────────────────────────────────────┘
                                   ▼
 STAGE 4  RETRIEVE FIXES (--rag)              visiondev/diagnosis/fixkb.py + knowledge/
 ┌────────────────────────────────────────────────────────────────────────────────────┐
 │ 21 fault → fix cards (symptom, cause, fix, code, expected effect, evidence level)   │
 │ rank per bucket: tag match > card specificity > evidence level > word overlap with  │
 │ the VLM root cause > training-curve signal (undertrained / overfitting / low acc.)  │
 │ the VLM's recommendations are tied to retrieved cards; priority and share of        │
 │ failures come from the data, not from the model                                     │
 └────────────────────────────────────────────────────────────────────────────────────┘
                                   ▼
                  report.md, recommendations.json     ◄── the deliverable
                                   │
                                   ▼   visiondev improve <run_dir>
 STAGE 5  APPLY + MEASURE                     visiondev/improve.py
 ┌────────────────────────────────────────────────────────────────────────────────────┐
 │ cards with an `apply` change (epochs, cosine LR, label smoothing, augmentation,     │
 │ architecture) ─► train_baseline.py + train_improved.py + their diff                 │
 │ both trained with the same seed ─► improvement.md (accuracy, per-epoch, per-class)  │
 └────────────────────────────────────────────────────────────────────────────────────┘
```

The run folder (`visiondev_runs/<timestamp>/`) holds everything: `report.md`, `recommendations.json`, the grouped
images, `selection/tsne.png`, `selection/distortion_report.json`, the JSON logs, and after `improve` the generated
scripts and `improvement.md`.

## Install

```bash
pip install -e .                  # callback + tagger (weights are bundled in the package)
pip install -e ".[diagnosis]"     # adds the VLM report step
```

`DebugLogger()` without `diagnose=True` needs only the base install: it still tags and groups the images.
`visiondev/weights/tagger_v2.pt` is stored with Git LFS; install `git-lfs` before cloning, or the file will be a small
pointer.

## Use

Your batches must be `(images, labels)` with RGB images normalised to mean 0.5 / std 0.5 (the callback
un-normalises them to save PNGs). A runnable example with a small CIFAR-10 CNN is in
[`examples/cifar10_simplecnn.py`](examples/cifar10_simplecnn.py).

```python
from visiondev import DebugLogger
from visiondev.pipeline import DiagnosisConfig

cb = DebugLogger(
    save_dir="runs/exp1",                 # default: visiondev_runs/<timestamp>
    tagger="default",                     # bundled weights | path to .pt | None to skip tagging
    diagnose=True,
    diagnosis=DiagnosisConfig(vlm_port=8000, vlm_model="Qwen/Qwen2.5-VL-7B-Instruct", samples=6, rag=True),
)
```

### Command line

```bash
visiondev diagnose <run_dir> --port 8000 --model Qwen/Qwen2.5-VL-7B-Instruct   # re-run the report step
visiondev diagnose <run_dir> --no-vlm                    # statistics only, no VLM needed
visiondev diagnose <run_dir> --rag                       # also retrieve fix cards
visiondev diagnose <run_dir> --memory                    # cross-run failure memory (needs several runs)
visiondev improve  <run_dir> --cifar-root ./data         # apply the cards, retrain, compare with baseline
visiondev-ollama-proxy --upstream http://localhost:11434 --model qwen2.5vl:7b   # Ollama behind /v1
```

If no VLM endpoint answers, the report is still written with statistics only. If the report step fails inside
training, the logs are already saved and `visiondev diagnose <run_dir>` re-runs it.

## Results

Run on a 3-epoch SimpleCNN (CIFAR-10, 70.6% test accuracy). Example outputs are in `results/`.

| | |
|---|---|
| Failures | 5,108 unique images (10,776 counting each epoch). 96.2% tagged `none`, blur 2.1%, jpeg 1.3%, noise 0.4%, pixelate 0.0% |
| Top confusions | cat→dog, truck→automobile, deer→horse |
| Retrieved fixes for `none` | longer training with cosine LR, wider CNN with BatchNorm, label audit |
| Fixes applied by `improve` | 15 epochs + cosine LR + wider BatchNorm CNN |
| **Test accuracy** | **70.58% → 82.41%** (+11.8 points, same seed; bird +25, deer +24, cat +20) |

Scored separately on this model (2 seeds at 3 epochs, 1 seed at 15), the other `none` cards did not help: label
smoothing +0.4 (noise), crop and flip -4.4 at 3 epochs and no gain at 15. Longer cosine training alone gave +6.4;
the architecture card adds roughly 4 more. See [`results/rag/`](results/rag/README.md) and
[`results/improvement/`](results/improvement/improvement.md). One or two seeds only, so differences under about 1
point are noise.

Report history (what each fix changed): `results/diagnosis_reports/` has the baseline report, the version after the
prompt and confusion-pair fixes, the per-image VLM version, and the final report with retrieved fixes.

## The tagger: read this before trusting the tags

The tagger is a YOLO11n detector, retrained for 32x32 images. It is accurate on injected faults (91-95% recall per
distortion on held-out images, 97.6% of clean images left untagged) and generalises to a second injection recipe.
Details, tests and how to retrain: [`results/tagger/README.md`](results/tagger/README.md) and
[`notebooks/tagger_v2.ipynb`](notebooks/tagger_v2.ipynb).

On **natural** CIFAR-10 failures it answers "none" for about 96% of images, and tagged failures are no more common than
tagged correct images. So on clean data the four distortions mostly do not explain failures; those are mainly
semantic confusion (cat/dog, truck/car), label noise and model capacity. `none` is therefore a bucket of its own: it is
clustered, sent to the VLM with prompts about ambiguity, pose, crop and likely label problems, and has its own fix
cards (training length, capacity, label audit).

## Known limits

- The VLM (Qwen2.5-VL 7B) gives generic root causes for the `none` bucket, and sometimes names the object class
  although the prompt says not to. The failure statistics and the retrieved cards carry more information than its text.
- Card ranking uses tag, evidence level, word overlap and training-curve signals, not embeddings. The VLM's own choice
  of card is not what ranks them.
- Most cards are standard techniques whose effect was not measured on your model. Evidence levels: `literature` (source
  checked), `standard` (common practice), `hypothesis` (our reasoning). Only the `none` cards listed above were scored.
- `improve` knows how to apply a fixed set of changes (epochs, cosine LR, label smoothing, crop and flip, one wider
  BatchNorm architecture) to a CIFAR-10 SimpleCNN. Other models need their own `apply` mappings.
- Tagger trained on synthetic faults only; real camera blur, sensor noise and recompression are not tested.

## Layout

```
visiondev/
  callback.py        DebugLogger: the entry point (stage 1)
  pipeline.py        diagnose(): stages 2-4, writes report.md and recommendations.json
  improve.py         improve(): stage 5, cards -> scripts -> retrain -> improvement.md
  cli.py             visiondev diagnose | improve
  config.py  log.py
  tagger/            infer.py (Tagger) · recipe.py, make_dataset.py, train.py, evaluate.py (retrain and evaluate)
  selection/         archetypes.py: group by tag, ResNet18 -> PCA -> t-SNE, typical + outlier
  diagnosis/         graph.py (observe, hypothesise, verify, conclude) · chains.py (prompts) · tools.py (statistics)
                     schemas.py · renderer.py (report, recommendations) · fixkb.py (card retrieval)
                     rag.py (cross-run memory) · data_loader.py · image_sampler.py · embeddings.py · server_utils.py
  knowledge/         fix_cards.jsonl (21 cards)
  weights/           tagger_v2.pt (Git LFS)
  ollama_proxy.py    OpenAI-style endpoint in front of Ollama
rag_kb/              build_cards.py: source of the cards, validates them and writes knowledge/fix_cards.jsonl
examples/            cifar10_simplecnn.py
notebooks/           tagger_v2.ipynb (executed, outputs stored)
results/             tagger/ · diagnosis_reports/ · rag/ · improvement/
```
