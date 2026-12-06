# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:03  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_052146.json`  
**Misclassified log:** `misclassified_20261206_052146.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **26.60%** |
| Best Epoch | 10 |
| Final Train Loss | 1.6130 |
| Final Val Loss | 3.9024 |
| Unique images misclassified | **778** |
| Misclassifications summed over epochs | 778 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1690 | 0.1690 | 0.0608 | 831 |
| 2 | 0.1940 | 0.1940 | 0.1076 | 806 |
| 3 | 0.1880 | 0.1880 | 0.1056 | 812 |
| 4 | 0.2160 | 0.2160 | 0.1503 | 784 |
| 5 | 0.2160 | 0.2160 | 0.1392 | 784 |
| 6 | 0.2420 | 0.2420 | 0.1557 | 758 |
| 7 | 0.2210 | 0.2210 | 0.1451 | 779 |
| 8 | 0.2260 | 0.2260 | 0.1633 | 774 |
| 9 | 0.2080 | 0.2080 | 0.1233 | 792 |
| 10 | 0.2660 | 0.2660 | 0.1930 | 734 |
| 11 | 0.2220 | 0.2220 | 0.1610 | 778 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 778 | 100.0% | 0.9020 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| tench | golf ball | 102 |
| church | golf ball | 97 |
| French horn | golf ball | 93 |
| garbage truck | golf ball | 89 |
| gas pump | golf ball | 79 |
| chain saw | golf ball | 75 |
| English springer | golf ball | 69 |
| cassette player | golf ball | 67 |
| parachute | golf ball | 39 |
| garbage truck | cassette player | 17 |
| chain saw | cassette player | 8 |
| garbage truck | parachute | 8 |
| golf ball | parachute | 5 |
| French horn | English springer | 4 |
| gas pump | English springer | 3 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 778 failures (100.0%)

**Most misclassified true classes:** garbage truck (114), tench (105), French horn (101), church (100), chain saw (84)  
**Most common wrong predictions:** golf ball (710), cassette player (33), parachute (24), English springer (8), chain saw (3)  
**Avg distortion confidence:** 0.9020  
**Epoch an image first failed:** ep1:749 · ep2:12 · ep3:7 · ep5:1 · ep7:4 · ep8:1 · ep11:4

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `06a077451d27a508dbde7f0d2914ae8b02cf8d9b.png` | ⭕ typical · d=0.196 | frog | ship | `0.9322` |
| 2 | `47c2a8fe24b75811b8b35dd7c4ddfa40746178e9.png` | ⭕ typical · d=0.691 | cat | truck | `0.9086` |
| 3 | `44ffdc51878b2faa2c92863ba3ffdbc4ff77ee55.png` | ⭕ typical · d=0.926 | frog | ship | `0.7064` |
| 4 | `0407a59ffa49b4022120161830a8e490e5b0aee5.png` | ⚠️ outlier · d=16.109 | bird | ship | `0.9414` |
| 5 | `055134b691a467d681b5283de3843ab287cfcc4d.png` | ⚠️ outlier · d=16.079 | bird | ship | `0.9197` |
| 6 | `1aad2b9dcccc855d53b6945dea337b8552033996.png` | ⚠️ outlier · d=15.937 | bird | ship | `0.8390` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur
> 
> **ARTIFACTS:**
> - Blur degradation is visibly apparent across the entire image. The entire scene is out of focus, and there is no clear distinction between different elements within the image.
> 
> **SURVIVING STRUCTURE:**
> - No discernible color blobs, silhouette outlines, or spatial layout can be identified. The image appears uniformly blurred, with no distinct regions or colors that stand out.
> 
> **MOST DEGRADED:**
> - The entire image is equally degraded. There are no specific regions that are more or less affected by the blur. The degradation is uniform across the image, making it impossible to identify any surviving structure or features.
> 
> Image 2 (typical):
> ### Artifact Analysis for Image 2:
> 
> **ARTIFACTS:**
> - The image appears blurry, which is consistent with the tagger flagging it as "blur." There is a lack of sharpness and detail throughout the entire image.
> 
> **SURVIVING STRUCTURE:**
> - The surviving structure is minimal. It seems that the original image had some color variations and spatial layout, but these are not discernible due to the blurriness. The image lacks distinct color blobs or clear silhouette outlines.
> - Dominant hues are not identifiable, as the blurriness obscures any color variations.
> 
> **MOST DEGRADED:**
> - The entire image is uniformly degraded. There is no specific region or feature that has been more destroyed than others. The blurriness affects the entire image equally, obscuring any potential details or structures that might have been present in the original image.
> 
> ### Summary:
> The image is entirely blurred, with no visible sharpness or detail. The blurriness affects the entire image uniformly, making it impossible to identify any surviving structure or specific regions that are more degraded than others. The original image likely had some color variations and spatial layout, but these are not discernible due to the blurriness.
> 
> Image 3 (typical):
> ### Image 3: Blur Tagged Image
> 
> #### ARTIFACTS:
> - **Blurriness**: The entire image appears to be blurry, which is consistent with the "blur" tag. The details are not discernible, and the edges and features are not sharp.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image still contains some color information, but it is difficult to identify specific objects or shapes due to the blurriness. There are some areas that appear to have distinct color gradients, suggesting the presence of objects or features that are not clearly defined.
> - **Silhouette Outlines**: The general shape and outline of objects are not visible, as the blurriness obscures any fine details.
> - **Spatial Layout**: The spatial arrangement of elements is not distinguishable. The image lacks clear spatial relationships between different parts of the scene.
> 
> #### MOST DEGRADED:
> - **Entire Image**: The blurriness affects the entire image uniformly. There is no specific region that has been more degraded than the rest. The degradation is evident across the top-left, center, and background regions, as well as the edges of the image.
> 
> In summary, the image is significantly degraded by blurriness, and no clear details or structures can be identified. The surviving structure is limited to vague color blobs and general shape outlines, which are not well-defined.
> 
> Image 4 (outlier):
> ### Image 4: Blurred Image
> 
> #### ARTIFACTS:
> The image appears to be blurred, as indicated by the lack of sharpness and detail. The entire image lacks clear edges and fine details, which are typical characteristics of blur.
> 
> #### SURVIVING STRUCTURE:
> While the blur makes it difficult to discern specific details, some general structures and silhouettes are still visible. The top portion seems to have a lighter color, possibly representing a bright area or reflection. The bottom part has darker shades, which might indicate the surface or object below. However, the spatial layout and dominant hues are not clearly defined due to the blurring.
> 
> #### MOST DEGRADED:
> The most degraded region is the entire image. The blur affects all parts equally, making it hard to identify any specific feature or structure with certainty. The image does not show any distinct color blobs or clear outlines that would help in identifying the object or scene.
> 
> Image 5 (outlier):
> ### ARTIFACTS:
> Blur degradation is visibly present throughout the image. The entire image appears to be uniformly blurred, with no distinct features or details that can be identified. The edges and corners of the image are not sharper than the rest, suggesting that the blur affects the entire image uniformly.
> 
> ### SURVIVING STRUCTURE:
> No color blobs, silhouette outlines, spatial layout, or dominant hue can be discerned. The image is entirely indistinct, with no recognizable patterns or colors that stand out.
> 
> ### MOST DEGRADED:
> The entire image has been most degraded by the blur. There are no regions that appear sharper or more defined than others. The blurring affects the entire structure uniformly, making it impossible to identify any specific features or structures within the image.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (cluster dist = 15.937)
> 
> #### ARTIFACTS:
> - Blur degradation is visible throughout the image. The entire image appears to be out of focus, making it difficult to discern specific details or features.
> 
> #### SURVIVING STRUCTURE:
> - The image retains some color blobs, but they are not clearly defined or distinguishable. The overall structure of the image is lost due to the blurring effect.
> - Silhouette outlines are not visible, as the blurring effect has obscured any potential edges or boundaries.
> - Spatial layout and dominant hue are hard to determine due to the lack of clear structure and focus.
> 
> #### MOST DEGRADED:
> - The entire image has been most degraded by the blur. There are no specific regions that stand out as more degraded than others, as the blurring effect affects the entire image uniformly.
> 
> In summary, the image is heavily blurred, and no specific structure or features can be clearly identified.

#### 🔧 Verification Tool Results

> • Blur accounts for 100.0% of all failures (778 images). Most commonly misclassified: garbage truck(114), tench(105), French horn(101). Most common wrong predictions: golf ball(710), cassette player(33), parachute(24). Avg distortion classifier confidence: 0.9020.
> • 96% of blur images already failed in the first epoch; 4% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: tench→golf ball (102 cases), church→golf ball (97 cases), French horn→golf ball (93 cases)
> • SUPPORTED: blur is a cause of these failures. the tagger found blur in 100.0% of all failures (778 of 778); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Blur degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical images (e.g., Image 1, Image 2, Image 3) and the outlier images (e.g., Image 4, Image 5, Image 6) all exhibit similar blur degradation, causing the model to misclassify the objects due to the lack of sharpness and detail.

**❌ What Misled the Model**

> The blurriness makes it difficult to distinguish the specific features of the objects, leading the model to misidentify them as other objects with similar color patterns or general shapes.

**📊 Confidence Assessment**

> The blurriness is evident and affects the entire image, which is why the tagger has a high confidence level. The distortion is not subtle but rather obvious at 32×32 resolution.

**🎯 Hypothesis (stated cause, not causally tested)**

> The lack of sharpness and detail in the blurred images causes the model to misinterpret the objects based on color patterns and general shapes, leading to incorrect predictions.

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
| **blur** | The lack of sharpness and detail in the blurred images causes the model to misinterpret the objects based on color patterns and general shapes, leading to incorrect predictions. |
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
| 🔴 HIGH | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (100.0% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🔴 HIGH | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (100.0% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |
| 🔴 HIGH | **Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stri** | Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs. Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample. | blur (100.0% of failures) | Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown. | `blurpool-antialias-simplecnn` |
| 🟢 LOW | **Focus on Specific Confusion Pairs** | Train on a subset of the most confusing pairs to improve model performance. | tench→golf ball: 102, church→golf ball: 97, French horn→golf ball: 93, garbage truck→golf ball: 89 | 20% | `-` |
| 🟢 LOW | **Expand Training Data** | Increase the size of the training dataset to include more examples of similar objects. | tench→golf ball: 102, church→golf ball: 97, French horn→golf ball: 93, garbage truck→golf ball: 89, gas pump→golf ball: 79, chain saw→golf ball: 75, English springer→golf ball: 69, cassette player→golf ball: 67, parachute→golf ball: 39 | 15% | `-` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### blur (778 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:03*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*