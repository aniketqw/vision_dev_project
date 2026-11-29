# VisionDev Diagnostic Report
**Generated:** 2026-11-30 04:07  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261130_040532.json`  
**Misclassified log:** `misclassified_20261130_040532.json`  
**Model:** CIFAR-10 · 32×32 px · 2 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **32.03%** |
| Best Epoch | 1 |
| Final Train Loss | 1.9435 |
| Final Val Loss | 1.7520 |
| Unique images misclassified | **8733** |
| Misclassifications summed over epochs | 14378 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 0 | 0.2419 | 0.2419 | 0.1821 | 7581 |
| 1 | 0.3203 | 0.3203 | 0.2822 | 6797 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 178 | 2.0% | 0.4945 |
| **jpeg** | 113 | 1.3% | 0.4448 |
| **pixelate** | 7 | 0.1% | 0.3875 |
| **noise** | 36 | 0.4% | 0.5298 |
| **none** | 8399 | 96.2% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| deer | bird | 554 |
| frog | bird | 527 |
| airplane | ship | 490 |
| cat | horse | 364 |
| automobile | truck | 364 |
| dog | bird | 350 |
| dog | horse | 339 |
| automobile | ship | 319 |
| airplane | truck | 302 |
| cat | bird | 301 |
| ship | truck | 272 |
| bird | deer | 272 |
| bird | horse | 258 |
| ship | airplane | 235 |
| truck | ship | 222 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 178 failures (2.0%)

**Most misclassified true classes:** bird (47), dog (33), airplane (25), ship (22), cat (14)  
**Most common wrong predictions:** horse (35), bird (32), ship (28), dog (24), truck (21)  
**Avg distortion confidence:** 0.4945  
**Epoch an image first failed:** ep0:140 · ep1:38

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `c94ac5be1a1e7d32bb892ed2cdd1be1c99514377.png` | ⭕ typical · d=1.927 | deer | bird | `0.8148` |
| 2 | `e52a7f4ba1c9c998d84ad1eb4b7b642ee3933d1c.png` | ⭕ typical · d=2.855 | deer | horse | `0.2598` |
| 3 | `9af6e29d31e4fb11e9eadcfa0c09a1372b1be820.png` | ⭕ typical · d=3.280 | bird | truck | `0.7009` |
| 4 | `c2e80c57a0fb95a06552ae3387ab86a89ef19d34.png` | ⚠️ outlier · d=41.052 | automobile | horse | `0.3021` |
| 5 | `ce241656e53e1ce09196a09d347d8518e486fdab.png` | ⚠️ outlier · d=40.042 | automobile | ship | `0.2543` |
| 6 | `665e917ca70012cf151acf66d5980a17c7b61da9.png` | ⚠️ outlier · d=39.419 | automobile | ship | `0.2895` |

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.2  Jpeg — 113 failures (1.3%)

**Most misclassified true classes:** automobile (28), airplane (18), truck (17), cat (14), ship (11)  
**Most common wrong predictions:** truck (30), ship (29), horse (20), automobile (9), dog (9)  
**Avg distortion confidence:** 0.4448  
**Epoch an image first failed:** ep0:98 · ep1:15

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `7fdfa31c21facae6c6613f7e8f67e19ebed3aa31.png` | ⭕ typical · d=2.175 | ship | airplane | `0.5240` |
| 2 | `d747da66c0639eb8090fe6d48b05ed4856f335d3.png` | ⭕ typical · d=3.105 | airplane | truck | `0.2683` |
| 3 | `e4c008b01022c85042a7c23d7de87b7b356cabff.png` | ⭕ typical · d=4.053 | airplane | dog | `0.4238` |
| 4 | `3fd42fe51f4cdba5e82dafb796dbe59a0fc4c0d9.png` | ⚠️ outlier · d=42.108 | dog | horse | `0.6850` |
| 5 | `4d98f8654c6fe99caa7e21f531255e24eac54d15.png` | ⚠️ outlier · d=37.799 | dog | bird | `0.5282` |
| 6 | `2914bc047b4e03059e4a71281e33284ee6f71b26.png` | ⚠️ outlier · d=36.686 | bird | truck | `0.3882` |

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 7 failures (0.1%)

**Most misclassified true classes:** ship (4), horse (1), truck (1), airplane (1)  
**Most common wrong predictions:** airplane (3), horse (2), bird (1), automobile (1)  
**Avg distortion confidence:** 0.3875  
**Epoch an image first failed:** ep0:4 · ep1:3

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `3a577e5ca8fc12cf02058d21e21c571415528f66.png` | ⭕ typical · d=1.815 | ship | airplane | `0.3086` |
| 2 | `e0db92e513f875ebd79c8f4122b9ea5e53c18da2.png` | ⭕ typical · d=7.524 | ship | airplane | `0.7396` |
| 3 | `082635f969850e142979dfa60ec2d36b5d4e99db.png` | ⚠️ outlier · d=22.055 | horse | bird | `0.2869` |
| 4 | `be4a18a95fe4e1123112d2ff8e7d6c760226e542.png` | ⚠️ outlier · d=16.275 | truck | horse | `0.3347` |
| 5 | `c0f17ca0209cfaf0735a11b0aaf88298999cde57.png` | ⚠️ outlier · d=10.805 | ship | horse | `0.4548` |

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 36 failures (0.4%)

**Most misclassified true classes:** frog (6), bird (6), automobile (5), deer (4), cat (4)  
**Most common wrong predictions:** horse (10), bird (9), dog (6), truck (5), ship (3)  
**Avg distortion confidence:** 0.5298  
**Epoch an image first failed:** ep0:33 · ep1:3

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `ae965fede06261b355c47b7eec3fffb53a1b2390.png` | ⭕ typical · d=4.520 | deer | bird | `0.6325` |
| 2 | `72f2a3ad3b4d17cb9e641b2b7c85d6724fd55d5b.png` | ⭕ typical · d=4.936 | horse | bird | `0.3420` |
| 3 | `7d40ed04e1d8aefb039b9381f329a8874511e682.png` | ⭕ typical · d=6.074 | deer | horse | `0.2801` |
| 4 | `ac91796e15eb3b2f092e32ddbfe028077b071564.png` | ⚠️ outlier · d=36.915 | automobile | horse | `0.4467` |
| 5 | `7557a811a2d5f5e792c9f0466b64442ea10f16dd.png` | ⚠️ outlier · d=34.872 | automobile | ship | `0.3955` |
| 6 | `30e71851ca96d829d75862efb09742241670337f.png` | ⚠️ outlier · d=31.927 | dog | horse | `0.5300` |

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 8399 failures (96.2%)

**Most misclassified true classes:** frog (983), deer (979), cat (961), airplane (954), bird (941)  
**Most common wrong predictions:** bird (1919), horse (1840), truck (1310), ship (1101), dog (916)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep0:7306 · ep1:1093

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `04290668a3869d9534521a15dd1ba28775d3b68b.png` | ⭕ typical · d=0.524 | bird | horse | `0.0000` |
| 2 | `0560b6f20ec9e3bae1b3a837c439ff1e7460b2f2.png` | ⭕ typical · d=2.378 | deer | horse | `0.0000` |
| 3 | `059c90fd741a208431271f74f95c487e4830079e.png` | ⭕ typical · d=3.505 | bird | ship | `0.0000` |
| 4 | `087528df48e66004e08887313f8a82322064eeee.png` | ⚠️ outlier · d=37.207 | automobile | horse | `0.0000` |
| 5 | `07631e887d11bec2bb1e8398500e52d9faa47c70.png` | ⚠️ outlier · d=37.074 | automobile | horse | `0.0000` |
| 6 | `0822bcac68d77cbb74ea36643133cbdd5c25524e.png` | ⚠️ outlier · d=36.945 | automobile | horse | `0.0000` |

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
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (96.2% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (96.2% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (96.2% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (2.0% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (2.0% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |
| 🟢 LOW | **ImageCompression with a quality range** | Quality level varies; one fixed setting under-covers it. ImageCompression with a quality range. | jpeg (1.3% of failures) | Robustness across compression strengths. | `jpeg-albumentations-quality` |
| 🟢 LOW | **Re-encode a fraction of training images as JPEG at a random quality before ToTensor** | Model never saw compression artifacts; 8x8 block edges shift its low-level features. Re-encode a fraction of training images as JPEG at a random quality before ToTensor. | jpeg (1.3% of failures) | Higher accuracy on compressed inputs. | `jpeg-pil-roundtrip-aug` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (8399 failures)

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

**`none-crop-flip-aug`** · evidence: standard  
*Cause:* The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images.  
*Fix:* Add random crop with padding and horizontal flip to the TRAIN transform only.  
*Expected:* Higher clean accuracy, mainly on pose/position variation.  
*Source:* standard CIFAR-10 training practice; effect unmeasured here

```python
from torchvision import transforms
train_tf = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
# in setup_data_loaders: datasets.CIFAR10(..., train=True, transform=train_tf)
```

### blur (178 failures)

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

### jpeg (113 failures)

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

### noise (36 failures)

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

### pixelate (7 failures)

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

*Report generated by `visiondev diagnose` · 2026-11-30 04:07*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*