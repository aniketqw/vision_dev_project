"""The CNN that VisionDev's fix cards lead to. Run it directly:

    python examples/cifar10_improved_cnn.py                    # 15 epochs, about 83% test accuracy
    python examples/cifar10_improved_cnn.py --diagnose --no-vlm   # also write a statistics-only report

It replaces SimpleCNN in examples/cifar10_simplecnn.py (70.6% after 3 epochs). Same data, same optimizer (Adam 1e-3),
same batch size 32; only the three changes below differ.

WHY THESE CHANGES (evidence from the diagnostic report of the SimpleCNN run)

  Evidence: 96.2% of the 5,108 failed images carry no distortion (tagger says "none"), so augmenting blur, noise or
  JPEG cannot fix them. The training curve was still rising at epoch 3 (60.4 -> 68.3 -> 70.6%), so the model was
  undertrained, and accuracy was low (70.6%). The worst classes were the animals: bird 51%, cat 44%, deer 58%, dog 65%.
  The report's retrieval step therefore ranked these fix cards first for the "none" bucket.

  1. More epochs with a cosine learning-rate schedule        (card none-train-longer-cosine)
     3 epochs left the model underfit. Cosine decay lets the learning rate fall to ~0 at the end, so the last epochs
     settle into a minimum instead of bouncing around it. Measured on SimpleCNN alone: 72.2% -> 78.6% (+6.4 points).

  2. A wider network (64-128-256 channels instead of 32-64-128)   (card none-bn-wider-cnn)
     The confused pairs (cat/dog, deer/horse, bird/airplane) differ in fine texture and shape. Twice the channels
     gives each layer more filters to separate them. 620k -> 1.42M parameters.

  3. BatchNorm after every convolution                         (card none-bn-wider-cnn)
     Normalising each layer's output keeps activations well scaled, so the deeper, wider network trains stably and
     reaches a good solution in fewer epochs. It costs a slower first epoch (50% vs 60% after epoch 0) and pays back
     from epoch 2 on.

RESULT (CIFAR-10 test accuracy; one run each, so differences under about 1 point are noise)

    SimpleCNN, 3 epochs                          70.6 - 72.8%  (varies between reruns)
    SimpleCNN + cosine, 15 epochs                78.6%         (change 1 only, measured separately)
    ImprovedCNN (all three changes), 15 epochs   82.84%        (this file, run with the VisionDev callback)
    same change made automatically by `visiondev improve`   81.54%

  Per class (an earlier run of the same change): bird 50.7% -> 75.8%, cat 43.8% -> 64.1%, deer 57.6% -> 82.0%,
  dog 65.3% -> 73.9%. The biggest gains are the classes that failed most. Crop-and-flip augmentation and label smoothing, the other two
  retrieved cards, did not help in testing (see results/rag/), so they are not used here.

ARCHITECTURE (input 3x32x32)

    ConvBlock(3 -> 64)     conv3x3, BatchNorm, ReLU, maxpool    ->  64 x 16 x 16
    ConvBlock(64 -> 128)   conv3x3, BatchNorm, ReLU, maxpool    -> 128 x  8 x  8
    ConvBlock(128 -> 256)  conv3x3, BatchNorm, ReLU, maxpool    -> 256 x  4 x  4
    Flatten                                                     -> 4096
    Linear(4096 -> 256), ReLU, Dropout(0.5)                     ->  256
    Linear(256 -> 10)                                           ->   10 class scores
"""
import argparse

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from cifar10_simplecnn import cifar10_loaders


class ConvBlock(nn.Sequential):
    """conv3x3 -> BatchNorm -> ReLU -> maxpool(2). Halves the spatial size."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2))


class ImprovedCNN(pl.LightningModule):
    """SimpleCNN made wider (64-128-256) with BatchNorm, trained with a cosine learning-rate schedule."""

    def __init__(self, learning_rate: float = 1e-3):
        super().__init__()
        self.learning_rate = learning_rate
        self.save_hyperparameters()
        self.features = nn.Sequential(ConvBlock(3, 64), ConvBlock(64, 128), ConvBlock(128, 256))   # 3x32x32 -> 256x4x4
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(256 * 4 * 4, 256), nn.ReLU(),
                                        nn.Dropout(0.5), nn.Linear(256, 10))

    def forward(self, x):
        return self.classifier(self.features(x))

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        # change 1: cosine decay of the learning rate over all epochs, stepped once per epoch
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.trainer.max_epochs)
        return {"optimizer": opt, "lr_scheduler": sched}

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = F.cross_entropy(self(x), y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        self.log("val_loss", F.cross_entropy(logits, y))
        self.log("accuracy", (logits.argmax(1) == y).float().mean())


def describe(model: nn.Module):
    """Print every layer with its output shape and parameter count."""
    x, rows = torch.zeros(1, 3, 32, 32), []
    was_training = model.training
    model.eval()
    for name, layer in list(model.features.named_children()):
        for sub_name, sub in layer.named_children():
            x = sub(x)
            rows.append((f"features.{name}.{sub_name}", type(sub).__name__, tuple(x.shape[1:]),
                         sum(p.numel() for p in sub.parameters())))
    for name, sub in model.classifier.named_children():
        x = sub(x)
        rows.append((f"classifier.{name}", type(sub).__name__, tuple(x.shape[1:]), sum(p.numel() for p in sub.parameters())))
    print(f"{'layer':22}{'type':14}{'output':18}params")
    for n, t, s, p in rows:
        print(f"{n:22}{t:14}{str(s):18}{p:,}")
    print(f"total parameters: {sum(p.numel() for p in model.parameters()):,}")
    model.train(was_training)   # leave the model as we found it, or training would run with BatchNorm/Dropout in eval mode


def main():
    from visiondev import DebugLogger
    from visiondev.pipeline import DiagnosisConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cifar-root", default="./data")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--diagnose", action="store_true", help="run selection + VLM + report after training")
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    a = ap.parse_args()
    model = ImprovedCNN()
    describe(model)
    train_loader, val_loader = cifar10_loaders(a.cifar_root, a.batch_size)
    cfg = DiagnosisConfig(use_vlm=not a.no_vlm, vlm_port=a.port, vlm_model=a.model)
    cb = DebugLogger(save_dir=a.run_dir, diagnose=a.diagnose, diagnosis=cfg)
    pl.Trainer(max_epochs=a.epochs, callbacks=[cb], logger=False, default_root_dir=str(cb.run_dir)).fit(
        model, train_loader, val_loader)
    print("run folder:", cb.run_dir)


if __name__ == "__main__":  # guard needed: DataLoader workers re-import this file on macOS
    main()
