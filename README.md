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
                                   ▼   visiondev propose / approve / improve
 STAGE 5  APPLY + MEASURE                     visiondev/improve.py
 ┌────────────────────────────────────────────────────────────────────────────────────┐
 │ works on ANY CNN built from torch modules (--model file.py:Class)                   │
 │ cards with an `apply` change ─► improve_architecture(): every Conv2d widened, the   │
 │   layers that consume it rebuilt, BatchNorm added after each conv; plus the training│
 │   changes (more epochs, cosine LR, ...)                                             │
 │ original and improved model trained in-process, same seed ─► improvement.md         │
 │ (architecture diff, accuracy, per-epoch, per-class)                                 │
 └────────────────────────────────────────────────────────────────────────────────────┘
```

The run folder (`visiondev_runs/<timestamp>/`) holds everything: `report.md`, `recommendations.json`, the grouped
images, `selection/tsne.png`, `selection/distortion_report.json`, the JSON logs, and after `improve` the
`improvement.md`, the before/after architecture listings and the improved model's weights.

## Demo: your CNN, end to end

```bash
visiondev demo --model path/to/my_cnn.py:MyCNN --cifar-root ./data     # nn.Module or LightningModule
```

One command, four printed steps: (1) trains your CNN on CIFAR-10 with the callback, (2) diagnoses the failures
(groups, t-SNE, VLM if an endpoint answers on `--port`, otherwise statistics only; fix cards retrieved either way),
(3) applies the cards to your architecture and trains it, (4) writes `<run_dir>/demo.html` (rewritten after every step,
so you can refresh it while the run goes) and opens it: failure tags, t-SNE, the images picked per group with true and
predicted labels, top confusions, the report, retrieved fixes, both architectures, accuracy curves and a per-class
table.

The gain is split in three so it is not oversold: your model as it is, **your architecture with the improved training
recipe**, and the improved architecture with that recipe. The page says how many points come from the recipe and how
many from the architecture, and shows whether the top confusions shrank. `--no-ablation` skips the middle run.
`--quick` uses 10,000 training images and short schedules (a demo, not a result; about 5 minutes on a free machine,
much longer if the CPU is busy). A saved quick run on the VGG-style CNN (32.0% to 66.9%, of which 7.2 points are the
recipe and 27.7 the architecture) is in [`results/demo/`](results/demo/demo.html).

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
visiondev demo --model examples/cifar10_vgg_style.py:VGGStyleCNN   # train, diagnose, improve, demo.html
visiondev propose  <run_dir>                              # an experiment proposal from the SELECTED recommendations (one action)
visiondev approve  <run_dir>/experiments/proposal_<id>.json   # approval is bound to the proposal's hash; editing it voids it
visiondev improve  <run_dir> --proposal <proposal.json> --model examples/cifar10_simplecnn.py:SimpleCNN --cifar-root ./data
visiondev accept   <run_dir> --proposal-id <id>           # keep the improved model; `rollback` restores the hashed baseline
visiondev-ollama-proxy --upstream http://localhost:11434 --model qwen2.5vl:7b   # Ollama behind /v1
```

If no VLM endpoint answers, the report is still written with statistics only. If the report step fails inside
training, the logs are already saved and `visiondev diagnose <run_dir>` re-runs it.

### What is run, and what is recorded

`improve` runs **only an approved proposal, and exactly its action ids**. The proposal is built from the
recommendations the report selected (not from every retrieved candidate card), holds one action by default
(`--bundle` allows several and records it as a bundle), and its id is the sha256 of its content. Approval binds to that
hash, so any edit voids it, and an unapproved proposal starts zero training jobs. `demo --yes` approves
automatically and the record says so. Each run folder carries `run_manifest.json` (run id, evaluated epoch, checkpoint
sha256, class map, seed, code version), `model_final.pt`, the raw logits and labels of the final validation pass, and
`experiments/history.jsonl` (completed, failed, rejected, accepted and rolled-back experiments). The diagnosis reads
the **final model's** errors (`misclassified_*.json`); every error from every epoch is kept separately in
`failure_history_*.json`.

## Improve your own CNN

```python
from visiondev.improve import improve_architecture
better, notes = improve_architecture(YourCNN(), width=2.0, batchnorm=True)   # a new, untrained nn.Module
```

Every `Conv2d` gets 2x the channels, the layers that read them (next conv, BatchNorm, the first `Linear` after the
convs) are rebuilt to match, and a `BatchNorm2d` goes after every conv that lacks one. The result is checked with a
dummy forward pass; models it cannot widen (skip connections as in ResNet, grouped convolutions) are left as they were
and `notes` says why. Train the result with a longer schedule and cosine learning rate, the other change the cards ask
for. `examples/cifar10_improved_cnn.py` (82.84% in 15 epochs) is the same idea written out by hand for SimpleCNN, with the reasoning next to
each change, and runs directly: `python examples/cifar10_improved_cnn.py`.

## Results

All experiments below use one protocol: CIFAR-10 train 45,000 / dev 5,000 (fixed, hashed) / test 10,000 scored once,
seeded runs, three paired seeds, thresholds pre-registered in [`experiments/protocol.md`](experiments/protocol.md).
Tables are rebuilt from `results/` by `make figures`; [`paper/main.pdf`](paper/main.pdf) has the full text.

| experiment | question | result |
|---|---|---|
| E1 [`results/e1_attribution`](results/e1_attribution/summary.md) | what produced the earlier gain? | longer training is the largest step (+5.2 SimpleCNN, +15.6 VGG-style points), then BatchNorm (+2.4, +8.4); widening alone is small (+0.7, +5.9); the cosine schedule helps SimpleCNN (+2.4) and hurts the VGG-style model (-1.6) |
| E2 [`results/e2_repair`](results/e2_repair/summary.md) | does a tag-matched blur augmentation repair a blur shift? | +20.9 / +22.8 points on blur, but clean accuracy drops 2.8 / 3.8 points: the pre-registered threshold (at most 0.5) is **not met**; noise and pixelate improve by about 10 points too |
| E2b [`results/e2b_repair`](results/e2b_repair/summary.md) | can a smaller blur dose remove the clean cost? | lower doses cut the clean cost from 2.8 to 1.4 points (SimpleCNN) with a smaller blur gain (+17.2), but every arm still loses more than 0.5 point on dev, so **no arm qualifies** (post hoc, pre-registered before running) |
| E3 [`results/e3b_summary`](results/e3b_summary/summary.md) | does the VLM choose better than rules? | over 18 cases (6 fault types x 3 instances, 486 trained runs): mean first-choice gain rules +7.8 [+4.5, +11.3], VLM +7.0 [+3.7, +10.5], fixed recipe -3.6; acting on the diagnosis beats the fixed recipe by +11.5 [+6.7, +16.2]; the VLM is **not distinguishable** from rules (-0.8 [-2.3, +0.1]) and sometimes picks an unrelated card when sampled |
| E4 [`results/e3b_summary`](results/e3b_summary/summary.md) | does diagnosis reduce experiments? | 62 runs against 86 for a fixed sweep (28% fewer, 95% interval 2% to 53%): positive, but below the 30% target; worse than the sweep on label noise; no library card reaches the target in 4 of 18 cases |
| E6 [`results/e6_cifar100`](results/e6_cifar100/summary.md) | does the E1 attribution hold on CIFAR-100? | partly: duration is still the largest step (+10.5) and widening alone is small (-0.5), but **BatchNorm hurts (-6.6)** and the full recipe ends 1.7 points below the 3-epoch baseline; training loss is higher with BatchNorm (slower optimisation, cause not isolated) |
| E7 [`results/in_summary`](results/in_summary/summary.md) | does the VLM help when it can see (Imagenette 128 px, 18 cases incl. 6 visual faults)? | **no**: VLM minus rules is -0.1 points over all cases (interval -0.6 to +0.3) and +0.4 on the visual cases (-0.0 to +0.9); neither policy picks the brightness, colour-jitter or erasing card (best card +7 to +23 points), a hand-written dark-input rule does (+7.1 on visual cases). In 63% of the VLM diagnoses the recommendation step fell back to rules. |
| E5 [`results/e5_tagger`](results/e5_tagger/summary.md) | tagger precision, recall, exact-set | precision 0.96-0.99, recall 0.90-0.95 on injected faults, exact-set match 0.97 single / 0.73 mixed; synthetic faults only |

Run `python scripts/analyze_e3b.py --runs results/e3b_policy` and `make figures` to rebuild the E3/E4 numbers and the paper tables from the stored result files.

The first version of this project reported +10 and +24 points from "the retrieved cards". That was a bundle of longer
training, a cosine schedule, width and BatchNorm, measured on the test set with single seeds; E1 supersedes it. Those
older results remain in `results/improvement/`, `results/rag/` and `results/diagnosis_reports/` for the record and are
not used in the paper.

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

- The verification step checks only claims a number can decide: a named distortion against its share of the failures,
  an under-training claim against the accuracy curve, a named class pair against the measured pairs. Each gets a typed
  verdict (supported, contradicted, insufficient); a contradicted claim triggers one revision. "Insufficient" is
  common, and the report calls the VLM's stated cause a hypothesis, not a measured cause.
- The VLM (Qwen2.5-VL 7B) gives generic hypotheses for the `none` bucket, and sometimes names the object class
  although the prompt says not to. The failure statistics and the retrieved cards carry more information than its text.
- Card ranking uses tag, evidence level, word overlap and training-curve signals, not embeddings. The VLM's own choice
  of card is not what ranks them.
- Most cards are standard techniques whose effect was not measured on your model. Evidence levels: `literature` (source
  checked), `standard` (common practice), `hypothesis` (our reasoning). Only the eleven executable cards were scored (E3/E4 outcome table).
- `improve` handles plain chains of convolutions. Models with skip connections (ResNet) or grouped convolutions get
  the training changes and BatchNorm where missing, but are not widened. It trains on CIFAR-10 and starts the
  improved model from fresh weights.
- Tagger trained on synthetic faults only; real camera blur, sensor noise and recompression are not tested.

## Layout

```
visiondev/
  callback.py        DebugLogger: the entry point (stage 1)
  pipeline.py        diagnose(): stages 2-4, writes report.md and recommendations.json
  improve.py         stage 5: improve_architecture(), in-process training, improvement.md
  demo.py            visiondev demo: the whole pipeline on your CNN, writes demo.html
  cli.py             visiondev diagnose | improve | demo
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
examples/            cifar10_simplecnn.py · cifar10_improved_cnn.py (hand-written improved version) · cifar10_vgg_style.py
notebooks/           tagger_v2.ipynb (executed, outputs stored)
results/             tagger/ · diagnosis_reports/ · rag/ · improvement/
```
