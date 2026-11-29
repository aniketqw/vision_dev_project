# VisionDev Diagnostic Report
**Generated:** 2026-11-29 23:44  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261129_234421.json`  
**Misclassified log:** `misclassified_20261129_234421.json`  
**Model:** CIFAR-10 · 32×32 px · 3 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **59.74%** |
| Best Epoch | 2 |
| Final Train Loss | 1.2263 |
| Final Val Loss | 1.1143 |
| Unique images misclassified | **6892** |
| Misclassifications summed over epochs | 14264 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 0 | 0.4219 | 0.4219 | 0.3848 | 5781 |
| 1 | 0.5543 | 0.5543 | 0.5515 | 4457 |
| 2 | 0.5974 | 0.5974 | 0.5938 | 4026 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 139 | 2.0% | 0.4892 |
| **jpeg** | 98 | 1.4% | 0.4271 |
| **pixelate** | 5 | 0.1% | 0.3305 |
| **noise** | 25 | 0.4% | 0.5380 |
| **none** | 6625 | 96.1% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| truck | automobile | 642 |
| cat | dog | 376 |
| airplane | ship | 375 |
| bird | deer | 253 |
| deer | frog | 240 |
| ship | automobile | 221 |
| deer | horse | 209 |
| horse | dog | 203 |
| ship | airplane | 203 |
| automobile | truck | 203 |
| dog | horse | 181 |
| frog | deer | 179 |
| cat | frog | 179 |
| bird | dog | 173 |
| deer | bird | 170 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 139 failures (2.0%)

**Most misclassified true classes:** bird (40), airplane (23), cat (19), truck (14), ship (11)  
**Most common wrong predictions:** deer (24), dog (22), automobile (18), airplane (17), ship (16)  
**Avg distortion confidence:** 0.4892  
**Epoch an image first failed:** ep0:123 · ep1:15 · ep2:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `41500e181efd6ccc417831a6e12c81cbb3c05b37.png` | ⭕ typical · d=0.962 | horse | dog | `0.2573` |
| 2 | `632202fb41d4149e304f5e76c74779b9dc998f93.png` | ⭕ typical · d=2.043 | horse | dog | `0.3354` |
| 3 | `12bbc97a067d8177e1bc8c83f66d0daeebd4309a.png` | ⭕ typical · d=4.920 | horse | dog | `0.6185` |
| 4 | `5bb07b5ee2ee0f0b00f95272d0935814ee075d40.png` | ⚠️ outlier · d=30.587 | truck | automobile | `0.5689` |
| 5 | `9542fb1328d95af8c54574dccaada469a0f6d32e.png` | ⚠️ outlier · d=29.190 | airplane | dog | `0.4619` |
| 6 | `c0a3bf318218ca54e7ab43d24481913611fea2c4.png` | ⚠️ outlier · d=28.865 | automobile | truck | `0.3237` |

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.2  Jpeg — 98 failures (1.4%)

**Most misclassified true classes:** truck (18), cat (16), automobile (14), ship (12), bird (9)  
**Most common wrong predictions:** automobile (29), ship (14), dog (13), airplane (11), horse (11)  
**Avg distortion confidence:** 0.4271  
**Epoch an image first failed:** ep0:81 · ep1:7 · ep2:10

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `2cc30d2e40dce78d5c822b0208802ae1b51c82c8.png` | ⭕ typical · d=2.199 | airplane | dog | `0.3793` |
| 2 | `ed10f5de380909f5652f2140cfae284111c98b99.png` | ⭕ typical · d=4.595 | horse | truck | `0.7852` |
| 3 | `e4f2e442b9242a10996dfe183d3a631797559cb8.png` | ⭕ typical · d=5.022 | bird | deer | `0.3261` |
| 4 | `2914bc047b4e03059e4a71281e33284ee6f71b26.png` | ⚠️ outlier · d=32.840 | bird | automobile | `0.3947` |
| 5 | `3cef664d172c8b0da0d41bd993d0cb3900220b58.png` | ⚠️ outlier · d=30.156 | deer | frog | `0.6041` |
| 6 | `d6d06472b713d1c22e5086342480a0aa53247c34.png` | ⚠️ outlier · d=27.995 | dog | horse | `0.2601` |

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 5 failures (0.1%)

**Most misclassified true classes:** ship (2), deer (1), airplane (1), truck (1)  
**Most common wrong predictions:** airplane (2), automobile (1), ship (1), horse (1)  
**Avg distortion confidence:** 0.3305  
**Epoch an image first failed:** ep0:4 · ep2:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `704bd8427835e60e6287e0dc08ba1a7cb7e0b1e4.png` | ⭕ typical · d=9.536 | airplane | ship | `0.2834` |
| 2 | `c0f17ca0209cfaf0735a11b0aaf88298999cde57.png` | ⭕ typical · d=9.543 | ship | airplane | `0.4648` |
| 3 | `f897316cc702fe8d94956cfb5635abe77226aef7.png` | ⚠️ outlier · d=16.439 | truck | horse | `0.2782` |
| 4 | `f70a69d8714e47c19ad3c05c21c14eaf8483b52a.png` | ⚠️ outlier · d=15.170 | deer | automobile | `0.2631` |

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 25 failures (0.4%)

**Most misclassified true classes:** bird (6), ship (4), deer (3), cat (3), frog (3)  
**Most common wrong predictions:** automobile (5), frog (4), airplane (3), horse (3), deer (3)  
**Avg distortion confidence:** 0.5380  
**Epoch an image first failed:** ep0:21 · ep1:1 · ep2:3

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `72f2a3ad3b4d17cb9e641b2b7c85d6724fd55d5b.png` | ⭕ typical · d=5.484 | horse | frog | `0.3417` |
| 2 | `e7486098891806b24fdb1022957a458ad3811070.png` | ⭕ typical · d=6.769 | ship | cat | `0.3862` |
| 3 | `8b80ad3bbb6c97a3ac3e57a5b10fbe8dc5fad4fa.png` | ⭕ typical · d=7.311 | ship | automobile | `0.3522` |
| 4 | `af14222c49363747f8923e5b391b4fc815b49e59.png` | ⚠️ outlier · d=29.779 | frog | horse | `0.4642` |
| 5 | `712e927b237868f13d856cfc2a8e70fbc0d07076.png` | ⚠️ outlier · d=28.432 | airplane | ship | `0.4387` |
| 6 | `8edbe5432c46445a6cd1048bf4866d2498eca527.png` | ⚠️ outlier · d=28.003 | truck | automobile | `0.5773` |

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 6625 failures (96.1%)

**Most misclassified true classes:** cat (935), bird (860), deer (841), truck (782), airplane (702)  
**Most common wrong predictions:** automobile (1230), dog (965), horse (758), frog (729), deer (662)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep0:5552 · ep1:775 · ep2:298

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `016497d339cef002bbd72e5af00d653b8a9559a9.png` | ⭕ typical · d=0.594 | horse | deer | `0.0000` |
| 2 | `052d470522f7efc012dca2900fd5344f9620bc3d.png` | ⭕ typical · d=1.848 | dog | bird | `0.0000` |
| 3 | `02d308bd6e157a63d1340695d42e147c82cbe760.png` | ⭕ typical · d=1.959 | horse | bird | `0.0000` |
| 4 | `08b850e7f5483364d4895635852be7073e7489f1.png` | ⚠️ outlier · d=29.455 | truck | automobile | `0.0000` |
| 5 | `079c57e7991901d102503428ad0acc495027c126.png` | ⚠️ outlier · d=28.892 | ship | automobile | `0.0000` |
| 6 | `010036e562a53a6adcea7e630cd3db3cf693e0dc.png` | ⚠️ outlier · d=28.633 | automobile | ship | `0.0000` |

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | _No VLM analysis._ |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (96.1% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (96.1% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Rank failures by the model's confidence in its wrong class and review the top ones by eye** | Some of these images are ambiguous or carry a wrong label, which no model change can fix. Rank failures by the model's confidence in its wrong class and review the top ones by eye. | none (96.1% of failures) | Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data. | `none-label-audit` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (2.0% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (2.0% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |
| 🟢 LOW | **ImageCompression with a quality range** | Quality level varies; one fixed setting under-covers it. ImageCompression with a quality range. | jpeg (1.4% of failures) | Robustness across compression strengths. | `jpeg-albumentations-quality` |
| 🟢 LOW | **Re-encode a fraction of training images as JPEG at a random quality before ToTensor** | Model never saw compression artifacts; 8x8 block edges shift its low-level features. Re-encode a fraction of training images as JPEG at a random quality before ToTensor. | jpeg (1.4% of failures) | Higher accuracy on compressed inputs. | `jpeg-pil-roundtrip-aug` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (6625 failures)

**`none-train-longer-cosine`** · evidence: standard  
*Cause:* A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training.  
*Fix:* Train for 20+ epochs with a cosine learning-rate schedule.  
*Expected:* Large gain in clean accuracy when the run was short.  
*Source:* standard training practice; effect unmeasured here

```python
import torch
epochs = 20
optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
# call scheduler.step() once per epoch after the training loop
```

**`none-bn-wider-cnn`** · evidence: standard  
*Cause:* Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes.  
*Fix:* Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv.  
*Expected:* Faster convergence and higher clean accuracy.  
*Source:* standard CNN practice (BatchNorm, wider layers); effect unmeasured here

```python
import torch.nn as nn
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
model = nn.Sequential(block(3, 64), block(64, 128), block(128, 256), nn.Flatten(),
                      nn.Linear(256 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 10))
```

**`none-label-audit`** · evidence: standard  
*Cause:* Some of these images are ambiguous or carry a wrong label, which no model change can fix.  
*Fix:* Rank failures by the model's confidence in its wrong class and review the top ones by eye.  
*Expected:* Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data.  
*Source:* common data-audit practice (high-confidence errors as label-noise suspects); effect unmeasured here

```python
import torch
import torch.nn.functional as F
@torch.no_grad()
def suspect_labels(model, loader, device, top=50):
    model.eval(); rows = []
    for idx, (x, y) in enumerate(loader):
        p = F.softmax(model(x.to(device)), dim=1).cpu()
        conf, pred = p.max(1)
        for j in range(len(y)):
            if pred[j] != y[j]:
                rows.append((conf[j].item(), idx * loader.batch_size + j, y[j].item(), pred[j].item()))
    return sorted(rows, reverse=True)[:top]   # (confidence, dataset index, true, predicted)
```

### blur (139 failures)

**`blur-gaussian-aug-torchvision`** · evidence: standard  
*Cause:* Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur.  
*Fix:* Randomly blur a fraction of TRAIN images only; keep the validation transform clean.  
*Expected:* Higher accuracy on blurred inputs; small or no change on clean accuracy.  
*Source:* torchvision.transforms.GaussianBlur (torchvision docs); effect unmeasured here

```python
from torchvision import transforms
train_tf = transforms.Compose([
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
# in setup_data_loaders: datasets.CIFAR10(..., train=True, transform=train_tf)
```

**`blur-albumentations-multi`** · evidence: standard  
*Cause:* A single blur type does not cover the blur varieties in the data.  
*Fix:* Use a OneOf of several blur transforms.  
*Expected:* Broader blur robustness than a single Gaussian blur.  
*Source:* Albumentations documentation (albumentations.ai); transform argument names vary by version, check installed version

```python
import albumentations as A
blur_aug = A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=5), A.Defocus(radius=(1, 3))], p=0.3)
# apply on numpy HWC uint8 images: img = blur_aug(image=img)["image"]
```

### jpeg (98 failures)

**`jpeg-albumentations-quality`** · evidence: literature  
*Cause:* Quality level varies; one fixed setting under-covers it.  
*Fix:* ImageCompression with a quality range.  
*Expected:* Robustness across compression strengths.  
*Source:* https://albumentations.ai/docs/api-reference/albumentations/augmentations/pixel/compression/ (quality_range argument; older versions used quality_lower/quality_upper)

```python
import albumentations as A
jpeg_aug = A.ImageCompression(quality_range=(30, 90), p=0.3)  # default range is (99, 100), i.e. almost no effect
```

**`jpeg-pil-roundtrip-aug`** · evidence: standard  
*Cause:* Model never saw compression artifacts; 8x8 block edges shift its low-level features.  
*Fix:* Re-encode a fraction of training images as JPEG at a random quality before ToTensor.  
*Expected:* Higher accuracy on compressed inputs.  
*Source:* standard compression augmentation; implementation written here, effect unmeasured

```python
import io, random
from PIL import Image
from torchvision import transforms

class RandomJPEG:
    def __init__(self, quality_range=(20, 80), p=0.3):
        self.quality_range, self.p = quality_range, p
    def __call__(self, img):
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(*self.quality_range))
        buf.seek(0)
        return Image.open(buf).convert("RGB")

train_tf = transforms.Compose([RandomJPEG(), transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
```

### noise (25 failures)

**`noise-gaussian-aug`** · evidence: standard  
*Cause:* Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs.  
*Fix:* Add random Gaussian noise to a fraction of training tensors before Normalize.  
*Expected:* Higher accuracy on noisy inputs; watch clean accuracy for a small drop.  
*Source:* standard noise augmentation; implementation written here, effect unmeasured

```python
import torch
from torchvision import transforms

class AddGaussianNoise:
    def __init__(self, std_range=(0.02, 0.15), p=0.3):
        self.std_range, self.p = std_range, p
    def __call__(self, x):  # x: float tensor in [0, 1]
        if torch.rand(1).item() > self.p:
            return x
        std = torch.empty(1).uniform_(*self.std_range).item()
        return (x + torch.randn_like(x) * std).clamp(0, 1)

train_tf = transforms.Compose([transforms.ToTensor(), AddGaussianNoise(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
```

**`noise-iso-albumentations`** · evidence: standard  
*Cause:* Camera-style noise differs statistically from additive Gaussian noise.  
*Fix:* Use ISONoise (optionally with GaussNoise) in the train pipeline.  
*Expected:* Robustness to sensor-style noise.  
*Source:* Albumentations docs (explore.albumentations.ai, ISONoise); parameter names vary by version

```python
import albumentations as A
noise_aug = A.OneOf([A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5)), A.GaussNoise()], p=0.3)
```

### pixelate (5 failures)

**`pixelate-downscale-aug`** · evidence: standard  
*Cause:* Detail is lost to downscale-then-upscale; the model has not seen blocky edges.  
*Fix:* Randomly downscale then upscale training images with nearest-neighbour resampling.  
*Expected:* Higher accuracy on pixelated inputs.  
*Source:* same idea as Albumentations Downscale (scale_range; albumentations.ai docs); implementation written here

```python
import random
from PIL import Image
from torchvision import transforms

class RandomPixelate:
    def __init__(self, scale_range=(0.4, 0.8), p=0.3):
        self.scale_range, self.p = scale_range, p
    def __call__(self, img):
        if random.random() > self.p:
            return img
        w, h = img.size
        s = random.uniform(*self.scale_range)
        small = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.NEAREST)
        return small.resize((w, h), Image.NEAREST)

train_tf = transforms.Compose([RandomPixelate(), transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
```

**`blurpool-antialias-simplecnn`** · evidence: literature  
*Cause:* Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs.  
*Fix:* Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample.  
*Expected:* Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown.  
*Source:* https://arxiv.org/abs/1904.11486 (Zhang, ICML 2019); mapping to our distortion types is a hypothesis

```python
import torch, torch.nn as nn, torch.nn.functional as F

class BlurPool2d(nn.Module):
    def __init__(self, channels, stride=2):
        super().__init__()
        k = torch.tensor([1., 2., 1.]); k = k[:, None] * k[None, :]; k = k / k.sum()
        self.register_buffer("kernel", k[None, None].repeat(channels, 1, 1, 1))
        self.stride, self.channels = stride, channels
    def forward(self, x):
        x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(x, self.kernel, stride=self.stride, groups=self.channels)

# SimpleCNN.__init__: self.bp1, self.bp2, self.bp3 = BlurPool2d(32), BlurPool2d(64), BlurPool2d(128)
# forward: x = self.bp1(F.max_pool2d(F.relu(self.conv1(x)), 2, stride=1))   # 32 -> 31 -> 16
#          x = self.bp2(F.max_pool2d(F.relu(self.conv2(x)), 2, stride=1))   # 16 -> 15 -> 8
#          x = self.bp3(F.max_pool2d(F.relu(self.conv3(x)), 2, stride=1))   # 8 -> 7 -> 4  (fc1 unchanged)
```


---

*Report generated by `visiondev diagnose` · 2026-11-29 23:44*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*