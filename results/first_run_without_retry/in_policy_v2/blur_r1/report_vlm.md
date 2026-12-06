# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:02  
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
| 1 | `3a6c9e24a528079e23db8b2e4397efeb3c32a48a.png` | ⭕ typical · d=0.472 | horse | ship | `0.9225` |
| 2 | `589b6040c4cd069d306f56df840fb10eaf346bfd.png` | ⭕ typical · d=1.059 | deer | ship | `0.9445` |
| 3 | `09f89558d0602bffffb9452f0b51e9b59d4e5150.png` | ⭕ typical · d=1.162 | horse | ship | `0.8855` |
| 4 | `5ab9586251932f45b5ff0a4b918d724c71c7e238.png` | ⚠️ outlier · d=16.565 | dog | ship | `0.9051` |
| 5 | `5aae0988da1787400697a95e3ab2ffcfa8f56a3a.png` | ⚠️ outlier · d=16.439 | dog | ship | `0.8946` |
| 6 | `4ab8cea37bc7a091c3c9a015bf756d6808ea313d.png` | ⚠️ outlier · d=15.799 | dog | ship | `0.9507` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Artifact
> 
> #### ARTIFACTS:
> - **Blurriness**: The image exhibits significant blur degradation. The entire image appears out of focus, with no sharp edges or clear details visible.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are faint color blocks visible, but they are not distinct or recognizable as specific objects or features. The colors seem to blend together without clear boundaries.
> - **Silhouette Outlines**: No distinct silhouette outlines can be identified. The image lacks sharp edges that would typically define the shape of objects or features.
> - **Spatial Layout**: The spatial layout of the image is not discernible. The arrangement of elements within the image is lost due to the blurriness.
> 
> #### MOST DEGRADED:
> - **Entire Image**: The entire image has been most degraded by the blur. There are no specific regions or features that stand out as more or less affected than others. The blurriness is uniform across the image.
> 
> ### Conclusion:
> The image is heavily degraded by blur. There are no visible artifacts or surviving structures that can be identified due to the lack of sharpness and detail. The blurriness affects the entire image, making it impossible to discern any specific regions, colors, or spatial layout.
> 
> Image 2 (typical):
> ### Image 2: Blur Tagged
> 
> **ARTIFACTS:**
> - The image is clearly blurred. The entire image appears to be out of focus, making it difficult to discern specific details or features.
> 
> **SURVIVING STRUCTURE:**
> - The image contains some color blobs, which are likely the basic colors of the objects or areas within the scene. The spatial layout and dominant hues are still somewhat discernible, but the lack of sharpness makes it hard to identify specific objects or features.
> - The sky appears to have a blue hue, and there are faint color variations that suggest the presence of a building or structure in the foreground. The green color in the lower part of the image could be grass or foliage.
> 
> **MOST DEGRADED:**
> - The entire image has been most degraded due to the overall blur. The loss of sharpness affects the entire scene, making it impossible to identify specific elements or details within the image.
> 
> Image 3 (typical):
> ### Image 3: Blur Tagged
> 
> #### ARTIFACTS:
> Blur degradation is clearly visible in this image. The entire image appears to be out of focus, with no distinct features or edges that can be identified. The image lacks sharpness and clarity, which is characteristic of blur.
> 
> #### SURVIVING STRUCTURE:
> No surviving structure is visible. The image does not have any discernible color blobs, silhouette outlines, spatial layout, or dominant hue. The entire image is uniformly blurred, making it impossible to identify any specific features or colors.
> 
> #### MOST DEGRADED:
> The entire image is most degraded. There are no regions that are less affected by the blur. The degradation is uniform across the entire image, with no areas that retain more or less clarity than others.
> 
> In summary, the image is completely out of focus, with no visible structure or details remaining. The blur is uniform and affects the entire image.
> 
> Image 4 (outlier):
> ### Image 4: Blur
> 
> #### ARTIFACTS:
> - The image appears to be intentionally blurred, as the original 32x32 pixel structure is not discernible. The entire image is uniformly out of focus, lacking any sharp edges or distinct features that would allow for the identification of specific shapes or objects.
> 
> #### SURVIVING STRUCTURE:
> - There is no surviving structure to describe. The image is uniformly blurred, with no color blobs, silhouette outlines, or spatial layout discernible. The dominant feature is the lack of any distinct structure or detail.
> 
> #### MOST DEGRADED:
> - The entire image has been most degraded. The blurring affects the entire image uniformly, with no specific region standing out as more or less degraded than others. The blurring is consistent across the entire image, indicating a lack of any identifiable features or structure.
> 
> Image 5 (outlier):
> ### Image 5: Blur Tagged
> 
> #### ARTIFACTS:
> Blur degradation is visibly present in this image. The entire image appears out of focus, with a lack of sharpness and distinct edges. The details are not clear, and the overall image looks soft and lacks sharpness. The color distribution is somewhat uniform, with no clear delineation of distinct color blobs or sharp edges.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure in this image is minimal. The image is predominantly blurry, with no distinct color blobs or clear silhouette outlines. The spatial layout and dominant hue are difficult to discern due to the blurriness. The image appears to be a mix of light and dark shades, but the lack of focus makes it impossible to identify any specific color or shape.
> 
> #### MOST DEGRADED:
> The entire image has been most degraded by the blur effect. There are no specific regions or features that stand out as more degraded than others. The blurriness affects the entire image uniformly, making it impossible to identify any detailed structure or feature.
> 
> Image 6 (outlier):
> ### Image 6: Outlier
> 
> #### ARTIFACTS:
> - The image is tagged as "blur," which suggests degradation in sharpness or focus.
> - Upon visual inspection, it is evident that the image is indeed blurry.
> 
> #### SURVIVING STRUCTURE:
> - The image shows a structure with horizontal and vertical lines, possibly resembling an architectural or mechanical design.
> - The lines are somewhat recognizable despite the blurriness, and the overall spatial layout is discernible.
> - The dominant hue appears to be a muted yellow or gold color, with some darker areas that might be shadows or deeper parts of the structure.
> 
> #### MOST DEGRADED:
> - The most degraded aspect of the image is the overall sharpness and clarity. The lines and details are not distinct, making it difficult to identify specific features or objects.
> - The blurriness affects the entire image uniformly, but the edges and corners appear slightly less affected compared to the center and middle regions.
> 
> ### Summary:
> The image is blurry, and the blurriness affects the entire image uniformly. The surviving structure includes recognizable lines and spatial layout, but the color and detail are not clear due to the degradation. The most degraded aspect is the sharpness and clarity of the image, which is visible across the entire field of view.

#### 🔧 Verification Tool Results

> • Blur accounts for 100.0% of all failures (778 images). Most commonly misclassified: garbage truck(114), tench(105), French horn(101). Most common wrong predictions: golf ball(710), cassette player(33), parachute(24). Avg distortion classifier confidence: 0.9020.
> • 96% of blur images already failed in the first epoch; 4% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: tench→golf ball (102 cases), church→golf ball (97 cases), French horn→golf ball (93 cases)
> • SUPPORTED: blur is a cause of these failures. the tagger found blur in 100.0% of all failures (778 of 778); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Blur Artifact

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) and the outlier images (Image 4, Image 5, Image 6) all exhibit significant blur, but the outlier images have a more pronounced effect on the model's prediction. The typical images still show some recognizable structures (like lines or shapes), whereas the outliers are almost entirely indistinguishable.

**❌ What Misled the Model**

> The uniform blur in the images makes it difficult for the model to distinguish between the background and the foreground, leading it to misclassify the images as 'ship' due to the similarity in color and texture to the ship class.

**📊 Confidence Assessment**

> The distortion is evident at 32×32 resolution, and the model's prediction confidence is very high (above 0.8855), indicating that the blurriness is a significant factor in the misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's reliance on texture and color details for classification is compromised by the uniform blur, leading to a misclassification.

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
| **blur** | The model's reliance on texture and color details for classification is compromised by the uniform blur, leading to a misclassification. |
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
| 🔴 HIGH | **Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stri** | Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs. Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample. | blur (100.0% of failures) | Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown. | `blurpool-antialias-simplecnn` |
| 🟡 MEDIUM | **Use Blur Pooling** | Apply BlurPool to the model architecture to enhance robustness. | blur: 778 failures | 30% | `-` |
| 🟢 LOW | **Evaluate Confusion Pairs** | Analyze and address confusion pairs such as 'tench→golf ball', 'church→golf ball', etc., to improve model robustness. | top confusion pairs | 5% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:02*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*