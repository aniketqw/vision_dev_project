"""Lightning callback: drop it into any image-classification Trainer and get a failure diagnosis.

    trainer = pl.Trainer(callbacks=[DebugLogger(diagnose=True)])

During training it logs loss/accuracy/precision/recall/F1, per-class metrics, gradient norm, learning rate,
epoch time and input statistics. Every misclassified validation image is tagged by the distortion tagger
(blur / noise / pixelate / jpeg / none). When training ends it writes, into one run folder:

  training_log_<ts>.json            metrics + the FINAL model's misclassified samples
  misclassified_<ts>.json           the final model's errors alone: what the diagnosis reads
  failure_history_<ts>.json         every image that failed in any epoch (with the epochs), kept separately
  misclassified_<ts>_images/<tag>/  the failure images, grouped by the tag the tagger gave them
  run_manifest.json                 run id, checkpoint hash, class map, seed, code version, timings
  model_final.pt, predictions_<ts>.npz   the evaluated weights and the raw logits/labels of the final pass

and, with diagnose=True, it then picks typical/outlier images per tag (ResNet18 -> PCA -> t-SNE), sends them
to a vision-language model and writes report.md (see visiondev.pipeline).

Expected batches: (images, labels) with images normalised to [-1, 1] (mean 0.5, std 0.5), RGB.
"""
import base64
import hashlib
import json
import os
import platform
import subprocess
import time
import uuid
from collections import Counter
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support

from .config import DEFAULT_TAGGER, OUTPUT_DIR
from .log import logger
from .tagger.infer import Tagger


def _to_png_b64(img_chw_normalised: torch.Tensor):
    """[-1,1] CHW tensor -> (HxWx3 uint8 array, base64 PNG)."""
    arr = ((img_chw_normalised.numpy().transpose(1, 2, 0) + 1) / 2 * 255).round().astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return arr, base64.b64encode(buf.getvalue()).decode()


class DebugLogger(pl.Callback):
    """Args:
        save_dir:  run folder. Default: visiondev_runs/<timestamp>.
        tagger:    "default" (bundled weights), a path to YOLO tagger weights, a `Tagger`, or None to skip tagging.
        diagnose:  after training, run selection + VLM + report automatically (needs the `diagnosis` extra).
        diagnosis: a `visiondev.pipeline.DiagnosisConfig` (VLM port/model, samples, ...). Defaults are used if None.

    After training: `report_path` (report.md or None), `run_dir`.
    """

    def __init__(self, save_dir: Optional[Union[str, Path]] = None, tagger: Union[str, Path, Tagger, None] = "default",
                 diagnose: bool = False, diagnosis=None):
        super().__init__()
        save_dir = save_dir or OUTPUT_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_dir = str(save_dir)
        self.run_dir = Path(save_dir)
        if tagger == "default":
            tagger = Tagger(str(DEFAULT_TAGGER))
        elif isinstance(tagger, (str, Path)):
            tagger = Tagger(str(tagger))
        self.tagger = tagger
        self.diagnose, self.diagnosis, self.report_path = diagnose, diagnosis, None
        os.makedirs(self.save_dir, exist_ok=True)
        self.summary, self.classes = {}, {}
        self.epochs, self.batches, self.class_metrics = [], [], []
        self.grad_norms, self.lrs, self.epoch_times, self.input_stats = [], [], [], []
        self.misclassified = []
        self._preds, self._labels, self._logits, self._t0 = [], [], [], None
        self._val_losses = []          # (summed loss, n samples) per batch of the current validation pass
        self._last_pass = None         # logits/labels/preds of the most recent complete validation pass
        self._run_start = time.time()

    # ---- setup -----------------------------------------------------------------------------
    def on_train_start(self, trainer, pl_module):
        ds = trainer.train_dataloader.dataset
        if hasattr(ds, "classes"):
            self.classes = {i: n for i, n in enumerate(ds.classes)}
        images, _ = next(iter(trainer.train_dataloader))
        self.summary["dataset_info"] = {"classes": self.classes, "resolution": f"{images.shape[2]}x{images.shape[3]}"}

    def on_train_epoch_start(self, trainer, pl_module):
        self._t0 = time.time()

    # ---- per validation batch --------------------------------------------------------------
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if trainer.sanity_checking:  # Lightning's 2-batch pre-flight check is not a real epoch
            return
        x, y = batch
        epoch = trainer.current_epoch
        self.input_stats.append({"epoch": epoch, "batch_idx": batch_idx, "input_mean": float(x.mean()),
                                 "input_std": float(x.std()), "input_min": float(x.min()), "input_max": float(x.max())})
        with torch.no_grad():
            logits = pl_module(x)
        preds = logits.argmax(1)
        self._logits.append(logits.cpu())
        self._val_losses.append((float(F.cross_entropy(logits, y, reduction="sum")), int(y.shape[0])))
        self._preds += preds.cpu().tolist()
        self._labels += y.cpu().tolist()
        self.batches.append({"epoch": epoch, "batch_idx": batch_idx, "n": int(y.shape[0]),
                             "batch_accuracy": float((preds == y).float().mean()),
                             "batch_loss": float(F.cross_entropy(logits, y))})

        wrong = (preds != y).nonzero().flatten().tolist()
        if wrong:
            xs = x[wrong].cpu()
            arrs, b64s = zip(*[_to_png_b64(im) for im in xs])
            tags = self.tagger.tags_batch(list(arrs)) if self.tagger else [{}] * len(arrs)
            for k, i in enumerate(wrong):
                top = max(tags[k], key=tags[k].get) if tags[k] else "none"
                self.misclassified.append({
                    "hash": hashlib.sha1(xs[k].numpy().tobytes()).hexdigest(),
                    "image_base64": b64s[k],
                    "true_label": int(y[i]), "predicted_label": int(preds[i]),
                    "distortion_predicted": top if self.tagger else "unknown",
                    "distortion_confidence": tags[k].get(top) if tags[k] else None,
                    "distortion_tags": tags[k],
                    "epoch": epoch,
                })

        self.lrs += [{"epoch": epoch, "learning_rate": float(g["lr"])} for g in trainer.optimizers[0].param_groups]
        total = sum(p.grad.norm(2).item() ** 2 for p in pl_module.parameters() if p.grad is not None) ** 0.5
        self.grad_norms.append({"epoch": epoch, "gradient_norm": float(total)})

        if batch_idx == trainer.num_val_batches[dataloader_idx] - 1:
            self._end_of_validation(trainer)

    def _end_of_validation(self, trainer):
        epoch, m = trainer.current_epoch, trainer.callback_metrics
        p, r, f1, sup = precision_recall_fscore_support(self._labels, self._preds, average=None, zero_division=0)
        self.class_metrics.append({"epoch": epoch, "precision_per_class": p.tolist(), "recall_per_class": r.tolist(),
                                   "f1_per_class": f1.tolist(), "support_per_class": sup.tolist()})
        dt = time.time() - self._t0 if self._t0 else 0.0
        self.epoch_times.append({"epoch": epoch, "time_seconds": dt})
        scalar = lambda k: float(m[k]) if k in m else 0.0
        # Lightning has not aggregated the validation metrics yet at the last batch, so compute them here
        acc = float(np.mean(np.array(self._preds) == np.array(self._labels)))
        # weight by the number of samples: a last batch of 1 image must not count as much as a batch of 32
        val_loss = sum(l for l, _ in self._val_losses) / max(1, sum(n for _, n in self._val_losses))
        row = {"epoch": epoch, "train_loss": scalar("train_loss"), "val_loss": val_loss,
               "accuracy": acc, "overall_accuracy": acc,
               "precision": float(p.mean()), "recall": float(r.mean()), "f1_score": float(f1.mean()),
               "num_misclassified": sum(s["epoch"] == epoch for s in self.misclassified),
               "epoch_time": dt, "learning_rate": self.lrs[-1]["learning_rate"],
               "gradient_norm": self.grad_norms[-1]["gradient_norm"]}
        self.epochs.append(row)
        print(f"Epoch {epoch}: acc={row['accuracy']:.4f} val_loss={row['val_loss']:.4f} misclassified={row['num_misclassified']}")
        self._last_pass = {"logits": torch.cat(self._logits).numpy(), "labels": np.array(self._labels),
                           "preds": np.array(self._preds), "epoch": epoch}
        self._preds, self._labels, self._logits, self._val_losses = [], [], [], []

    # ---- save ------------------------------------------------------------------------------
    def on_train_end(self, trainer, pl_module):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        last = self.epochs[-1]["epoch"] if self.epochs else 0
        # history: every image that failed in some epoch. The diagnosis must read the FINAL model's errors only.
        epochs_failed = {}
        for s in self.misclassified:
            epochs_failed.setdefault(s["hash"], []).append(s["epoch"])
        history = {}
        for s in self.misclassified:
            history.setdefault(s["hash"], {**s, "count": len(epochs_failed[s["hash"]]),
                                           "epochs_failed": epochs_failed[s["hash"]]})
        history = sorted(history.values(), key=lambda s: s["count"], reverse=True)
        samples = [{**s, "count": len(epochs_failed[s["hash"]]), "epochs_failed": epochs_failed[s["hash"]],
                    "first_failed_epoch": min(epochs_failed[s["hash"]])}
                   for s in self.misclassified if s["epoch"] == last]
        samples.sort(key=lambda s: s["count"], reverse=True)
        best = max(self.epochs, key=lambda e: e["accuracy"]) if self.epochs else {"accuracy": 0, "epoch": 0}
        log = {
            "summary": {**self.summary, "timestamp": ts, "total_epochs": len(self.epochs),
                        "best_accuracy": best["accuracy"], "best_epoch": best["epoch"],
                        "final_train_loss": self.epochs[-1]["train_loss"] if self.epochs else 0,
                        "final_val_loss": self.epochs[-1]["val_loss"] if self.epochs else 0,
                        "total_misclassified": len(samples), "evaluated_epoch": last,
                        "total_time_seconds": sum(t["time_seconds"] for t in self.epoch_times),
                        "avg_gradient_norm": float(np.mean([g["gradient_norm"] for g in self.grad_norms])) if self.grad_norms else 0},
            "epochs": self.epochs, "batch_metrics": self.batches, "class_metrics": self.class_metrics,
            "gradient_norms": self.grad_norms, "learning_rates": self.lrs, "epoch_times": self.epoch_times,
            "input_statistics": self.input_stats, "misclassified_samples": samples,
        }
        log_path = os.path.join(self.save_dir, f"training_log_{ts}.json")
        mc_path = os.path.join(self.save_dir, f"misclassified_{ts}.json")
        with open(log_path, "w") as f:
            json.dump(log, f, indent=2)
        with open(mc_path, "w") as f:
            json.dump({"source_log": log_path, "created_at": datetime.now().isoformat(), "evaluated_epoch": last,
                       "classes": self.classes, "n_misclassified": len(samples), "misclassified_samples": samples}, f)
        hist_path = os.path.join(self.save_dir, f"failure_history_{ts}.json")
        with open(hist_path, "w") as f:
            json.dump({"n_unique": len(history), "classes": self.classes, "samples": history}, f)
        self._write_manifest(pl_module, ts, last, log_path, mc_path)
        print(f"saved {log_path}\nsaved {mc_path}")

        from .selection.archetypes import extract_images  # failure images grouped by tag
        if not samples:
            print("the final model made no validation errors: nothing to diagnose")
            return
        try:
            print("failure images grouped by tag in", extract_images(Path(mc_path)))
        except Exception as exc:
            logger.warning(f"could not group failure images: {exc}")
        if self.diagnose:
            try:
                from .pipeline import diagnose  # heavy imports only when asked for
                self.report_path = diagnose(self.run_dir, self.diagnosis)
                print("diagnostic report:", self.report_path)
            except Exception as exc:  # the training logs are already on disk; never lose them to a failed report
                logger.error(f"diagnosis failed: {exc}. Re-run with: visiondev diagnose {self.run_dir}")

    def _write_manifest(self, pl_module, ts, last_epoch, log_path, mc_path):
        """Pin the evidence: which weights, which data, which code produced these failures."""
        ckpt = Path(self.save_dir) / "model_final.pt"
        torch.save({k: v.detach().cpu() for k, v in pl_module.state_dict().items()}, ckpt)
        sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        pred_file = f"predictions_{ts}.npz"
        lp = self._last_pass or {}
        if lp:
            np.savez_compressed(Path(self.save_dir) / pred_file, logits=lp["logits"], labels=lp["labels"], preds=lp["preds"])
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True,
                                    text=True, timeout=5).stdout.strip() or None
        except Exception:
            commit = None
        manifest = {"run_id": uuid.uuid4().hex[:12], "created_at": datetime.now().isoformat(), "timestamp": ts,
                    "evaluated_epoch": last_epoch, "checkpoint_file": ckpt.name, "checkpoint_sha256": sha,
                    "predictions_file": pred_file if lp else None,
                    "n_validation_samples": int(len(lp["labels"])) if lp else 0,
                    "classes": {str(k): v for k, v in self.classes.items()},
                    "validation_split": self.summary.get("validation_split", "unspecified (the loader passed to Trainer.fit)"),
                    "seed": int(os.environ.get("PL_GLOBAL_SEED", -1)), "training_log": Path(log_path).name,
                    "misclassified_file": Path(mc_path).name, "git_commit": commit,
                    "versions": {"torch": torch.__version__, "pytorch_lightning": pl.__version__, "python": platform.python_version()},
                    "total_train_seconds": time.time() - self._run_start}
        (Path(self.save_dir) / "run_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
