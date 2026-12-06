# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:01  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_050723.json`  
**Misclassified log:** `misclassified_20261206_050723.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **16.50%** |
| Best Epoch | 7 |
| Final Train Loss | 0.4666 |
| Final Val Loss | 5.3455 |
| Unique images misclassified | **864** |
| Misclassifications summed over epochs | 864 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1330 | 0.1330 | 0.0427 | 867 |
| 2 | 0.1200 | 0.1200 | 0.0270 | 880 |
| 3 | 0.1170 | 0.1170 | 0.0210 | 883 |
| 4 | 0.1160 | 0.1160 | 0.0213 | 884 |
| 5 | 0.1190 | 0.1190 | 0.0252 | 881 |
| 6 | 0.1360 | 0.1360 | 0.0565 | 864 |
| 7 | 0.1650 | 0.1650 | 0.0980 | 835 |
| 8 | 0.1270 | 0.1270 | 0.0396 | 873 |
| 9 | 0.1420 | 0.1420 | 0.0671 | 858 |
| 10 | 0.1610 | 0.1610 | 0.0948 | 839 |
| 11 | 0.1360 | 0.1360 | 0.0591 | 864 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 864 | 100.0% | 0.9036 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| garbage truck | golf ball | 112 |
| tench | golf ball | 102 |
| French horn | golf ball | 98 |
| cassette player | golf ball | 97 |
| church | golf ball | 92 |
| parachute | golf ball | 90 |
| English springer | golf ball | 86 |
| chain saw | golf ball | 84 |
| gas pump | golf ball | 83 |
| parachute | church | 10 |
| French horn | English springer | 3 |
| golf ball | tench | 2 |
| chain saw | English springer | 1 |
| garbage truck | tench | 1 |
| garbage truck | church | 1 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 864 failures (100.0%)

**Most misclassified true classes:** garbage truck (114), tench (102), French horn (101), parachute (101), cassette player (97)  
**Most common wrong predictions:** golf ball (844), church (11), English springer (5), tench (3), cassette player (1)  
**Avg distortion confidence:** 0.9036  
**Epoch an image first failed:** ep1:851 · ep2:11 · ep6:1 · ep11:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `17a2edae75ab6c1bad58976f29e5b8a4ca789e3b.png` | ⭕ typical · d=0.640 | bird | ship | `0.8158` |
| 2 | `35630cbcaa1b73015fe5b0fb85778b7790bbc4f3.png` | ⭕ typical · d=0.671 | bird | ship | `0.7983` |
| 3 | `590c73d442c0781d1de7a3503a5b872ecbe701d7.png` | ⭕ typical · d=0.911 | bird | ship | `0.7234` |
| 4 | `569d479c873c118a6a93f5b19e76fd4cc0e9c167.png` | ⚠️ outlier · d=16.976 | truck | ship | `0.9441` |
| 5 | `026026e69543af9d06b8ad1dd020a9ad04031bf5.png` | ⚠️ outlier · d=15.850 | truck | ship | `0.9046` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Tagged
> 
> #### ARTIFACTS:
> Blur degradation is visibly present in this image. The entire image appears to be out of focus, with no discernible sharp edges or fine details. The text and shapes within the image are indistinct, and the overall appearance is one of soft, diffused light.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure in this image is limited. The faint outlines of shapes and the general spatial layout are barely visible. The dominant hue appears to be a mix of light colors, possibly whites and light blues, which blend together due to the blurring effect. There are no distinct color blobs, and the image lacks sharp color contrasts.
> 
> #### MOST DEGRADED:
> The most degraded region is the entire image. The blurring affects every part of the image uniformly, making it impossible to identify any specific region as being more or less affected. The degradation is consistent across the top-left, center, and background, as well as the edges of the image. The image lacks any sharpness or clarity, resulting in a completely blurred appearance.
> 
> Image 2 (typical):
> ### Image 2 Analysis
> 
> #### ARTIFACTS:
> - Blur degradation is visible in Image 2. The entire image appears to be out of focus, making it difficult to discern specific details or textures.
> 
> #### SURVIVING STRUCTURE:
> - The image contains mostly color blobs, which are less distinct due to the blur. The spatial layout and dominant hues are somewhat discernible, but the details are lost.
> - Silhouette outlines are not clearly visible; the edges of objects or regions are smudged and indistinct.
> 
> #### MOST DEGRADED:
> - The entire image is most degraded. The blur affects every region, including the top-left, center, and background. The edges of objects are particularly affected, as the blur makes it hard to identify clear boundaries.
> 
> ### Summary:
> The image is significantly blurred, affecting the entire structure. Color blobs and spatial layout are recognizable but not sharp. The blur is most pronounced in the edges and finer details, making it challenging to distinguish specific features.
> 
> Image 3 (typical):
> ### Image 3: Not Visible
> 
> #### ARTIFACTS:
> - The image is extremely blurry, making it difficult to discern any specific details or features.
> - The entire image appears to be uniformly blurred, with no clear regions that stand out as more or less affected by the blur.
> 
> #### SURVIVING STRUCTURE:
> - No discernible color blobs, silhouettes, or spatial layout can be identified due to the severe blurring.
> - The dominant hue appears to be a dark grayish tone, but this is not a clear or structured feature.
> 
> #### MOST DEGRADED:
> - The entire image has been equally degraded by the blur, with no significant regions standing out as more or less affected.
> - The blurring affects all parts of the image equally, making it impossible to identify any surviving structure or detail.
> 
> Image 4 (outlier):
> ### Image 4: Blur Tagged
> 
> #### ARTIFACTS:
> Blur degradation is visible in this image. The entire image appears to be out of focus, with soft edges and a lack of sharpness. The colors and shapes are not distinct, and there is no clear boundary or distinct feature that stands out.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure seems to be the general spatial layout and the arrangement of color blobs. The image retains some form of structure, but it is heavily blurred. The color blobs, which appear to be blue and red, are distinguishable in terms of their relative positions and orientations, but the details within each blob are not clear.
> 
> #### MOST DEGRADED:
> The most degraded region is the entire image. The blur affects all parts of the image, including the top-left, center, and background. The edges of the color blobs are also not well-defined, making it difficult to discern any fine details or features. The color blobs themselves are still recognizable as such, but the individual pixels within them are not distinguishable due to the blurring effect.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### ARTIFACTS:
> - The image appears to be blurry, which is consistent with the tagger's flagging as "blur". The entire image is out of focus, making it difficult to discern specific details or features.
> 
> #### SURVIVING STRUCTURE:
> - The image contains some color blobs, which are likely the result of the blur. The blobs are not well-defined and appear to be spread out across the image.
> - The spatial layout is somewhat discernible, as the blobs seem to be arranged in a way that suggests a structure or object, although it is not clear what that structure is.
> - The dominant hue seems to be a mix of colors, with no single color dominating the image.
> 
> #### MOST DEGRADED:
> - The entire image is most degraded, as the blur affects the entire picture uniformly. There are no specific regions that stand out as more or less affected than others. The blur is consistent across the top-left, center, and background, as well as the edges of the image.

#### 🔧 Verification Tool Results

> • Blur accounts for 100.0% of all failures (864 images). Most commonly misclassified: garbage truck(114), tench(102), French horn(101). Most common wrong predictions: golf ball(844), church(11), English springer(5). Avg distortion classifier confidence: 0.9036.
> • 98% of blur images already failed in the first epoch; 2% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: garbage truck→golf ball (112 cases), tench→golf ball (102 cases), French horn→golf ball (98 cases)
> • SUPPORTED: blur is a cause of these failures. the tagger found blur in 100.0% of all failures (864 of 864); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Blur degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical images are out of focus, but the outlier image has a different color pattern, which might have caused the model to misclassify it.

**❌ What Misled the Model**

> Color blobs and the general spatial layout in the images are not clear due to the blur, which might have led the model to incorrectly predict the ship class.

**📊 Confidence Assessment**

> The blur is evident and the lack of sharpness is consistent across the images, indicating a high level of distortion confidence.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassified the images due to the inability to distinguish fine details and color patterns in the blurred images, which visually resemble the ship class.

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model misclassified the images due to the inability to distinguish fine details and color patterns in the blurred images, which visually resemble the ship class. |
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
| 🔴 HIGH | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (100.0% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |
| 🔴 HIGH | **Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stri** | Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs. Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample. | blur (100.0% of failures) | Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown. | `blurpool-antialias-simplecnn` |
| 🔴 HIGH | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (100.0% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Address Confusion with Golf Ball** | Focus on improving the model’s ability to distinguish between the top confusion pairs involving the golf ball. | garbage truck→golf ball: 112, tench→golf ball: 102, French horn→golf ball: 98, cassette player→golf ball: 97, church→golf ball: 92, parachute→golf ball: 90, English springer→golf ball: 86, chain saw→golf ball: 84, gas pump→golf ball: 83 | 1% | `-` |
| 🟢 LOW | **Address Confusion Between Church and Golf Ball** | Focus on improving the model’s ability to distinguish between the confusion pair of church and golf ball. | church→golf ball: 92, parachute→church: 10 | 1% | `-` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### blur (864 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:01*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*