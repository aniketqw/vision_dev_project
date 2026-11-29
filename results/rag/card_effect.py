"""Retrain SimpleCNN with the fixes the retrieval step recommends and score clean test accuracy."""
import json, sys, time, torch, torch.nn as nn
sys.path.insert(0, "/Users/aniketsaxena/Documents/p/from_aug_1/p0/vision_dev_project/examples")
from cifar10_simplecnn import SimpleCNN
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = "/Users/aniketsaxena/Documents/p/from_aug_1/p0/visiondev_run1/pipe/data"
norm = [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
plain = transforms.Compose(norm)
cropflip = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] + norm)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

def run(name, seed, epochs, aug=False, smooth=0.0, cosine=False):
    torch.manual_seed(seed)
    tr = datasets.CIFAR10(ROOT, train=True, transform=cropflip if aug else plain)
    te = datasets.CIFAR10(ROOT, train=False, transform=plain)
    tl = DataLoader(tr, batch_size=32, shuffle=True, num_workers=4, persistent_workers=True)
    vl = DataLoader(te, batch_size=256, num_workers=2)
    m = SimpleCNN().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if cosine else None
    crit = nn.CrossEntropyLoss(label_smoothing=smooth)
    for _ in range(epochs):
        m.train()
        for x, y in tl:
            opt.zero_grad(); crit(m(x.to(dev)), y.to(dev)).backward(); opt.step()
        if sch: sch.step()
    m.eval(); ok = 0
    with torch.no_grad():
        for x, y in vl:
            ok += (m(x.to(dev)).argmax(1).cpu() == y).sum().item()
    acc = ok / len(te)
    print(f"{name} seed={seed} epochs={epochs} acc={acc:.4f}", flush=True)
    return dict(name=name, seed=seed, epochs=epochs, acc=acc)

if __name__ == "__main__":
    res = []
    for seed in (0, 1):
        res += [run("baseline", seed, 3),
                run("none-crop-flip-aug", seed, 3, aug=True),
                run("none-label-smoothing", seed, 3, smooth=0.1)]
    res += [run("none-train-longer-cosine (15 ep)", 0, 15, cosine=True),
            run("longer-cosine + crop-flip (15 ep)", 0, 15, aug=True, cosine=True)]
    json.dump(res, open("card_effect.json", "w"), indent=1)
