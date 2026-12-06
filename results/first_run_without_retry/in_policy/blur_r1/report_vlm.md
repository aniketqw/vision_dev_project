# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:37  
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
| 1 | `17a2edae75ab6c1bad58976f29e5b8a4ca789e3b.png` | ⭕ typical · d=0.535 | bird | ship | `0.8158` |
| 2 | `35630cbcaa1b73015fe5b0fb85778b7790bbc4f3.png` | ⭕ typical · d=1.136 | bird | ship | `0.7982` |
| 3 | `541768ca25dba091a6f43084f374431a8f2fe6f8.png` | ⭕ typical · d=1.153 | frog | bird | `0.9331` |
| 4 | `5ab9586251932f45b5ff0a4b918d724c71c7e238.png` | ⚠️ outlier · d=17.161 | dog | ship | `0.9051` |
| 5 | `4ab8cea37bc7a091c3c9a015bf756d6808ea313d.png` | ⚠️ outlier · d=16.772 | dog | ship | `0.9507` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> - The image is tagged as "blur," and upon visual inspection, there is a noticeable degradation in clarity. The entire image appears to be out of focus, with no distinct features or details visible.
> 
> #### SURVIVING STRUCTURE:
> - No clear color blobs or silhouette outlines can be discerned due to the significant blur. The image lacks spatial layout and dominant hues, as the entire scene is uniformly blurred.
> 
> #### MOST DEGRADED:
> - The entire image has been most degraded by the blur effect. There are no regions or features that have survived the blurring, as the blur affects the entire picture uniformly.
> 
> In summary, the image is entirely blurred, with no discernible details or structures remaining.
> 
> Image 2 (typical):
> ### Image 2: Blur Tagged Image
> 
> #### ARTIFACTS:
> - The image is visibly blurred, indicating that the tagger was correct in identifying it as blur. The blur is not uniform across the entire image but seems more pronounced in the central region.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: Some color information is still present, though it appears smeared due to the blur.
> - **Silhouette outlines**: The edges of the objects are still somewhat discernible, though they are not sharp.
> - **Spatial layout**: The spatial arrangement of the objects is still recognizable, even though the blur affects the clarity.
> - **Dominant hue**: The dominant hue seems to be a mix of neutral tones, possibly indicating a scene with muted lighting or a lack of strong color contrasts.
> 
> #### MOST DEGRADED:
> - **Central region**: The central part of the image is the most degraded by the blur. The details in this area are the least clear, with colors and shapes becoming difficult to distinguish.
> - **Edges and corners**: The edges and corners of the image also show some degradation, with less distinct features compared to the central area, but they are still somewhat more recognizable than the central part.
> 
> Overall, the blur is most noticeable in the center of the image, making it harder to discern fine details, but the general layout and some color information are still present.
> 
> Image 3 (typical):
> ### Image 3: Blur Tagged Image
> 
> #### ARTIFACTS:
> - **Blur Degradation**: The image shows significant blur degradation. The entire image appears to be out of focus, making it difficult to discern any specific details or features.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: Some color blobs are still visible, particularly in the center and right side of the image. The colors seem to be muted and lack sharpness.
> - **Silhouette Outlines**: No clear silhouette outlines can be identified. The edges of objects are not distinct, and the overall shape of objects is indistinct.
> - **Spatial Layout**: The spatial layout of the image is somewhat recognizable, but it is heavily distorted due to the blur. The relative positions of objects appear somewhat discernible, but the details are lost.
> - **Dominant Hue**: The dominant hue is not clearly defined due to the blur. The image appears to have a mixture of muted colors, but it is difficult to identify a single dominant hue.
> 
> #### MOST DEGRADED:
> - **Edges and Details**: The edges and fine details of the image are the most destroyed. The blur makes it impossible to distinguish any specific features or objects in the image.
> - **Overall Clarity**: The entire image is degraded, and the overall clarity is significantly reduced.
> 
> ### Summary:
> The image is heavily blurred, making it difficult to discern any specific details or features. The color blobs and spatial layout are somewhat recognizable, but the blur has significantly degraded the edges and fine details. No clear silhouette outlines or dominant hue can be identified due to the blur. The most destroyed region is the edges and fine details of the image.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (cluster dist = 17.161)
> 
> #### ARTIFACTS:
> - **Blurriness**: The image appears significantly blurred, which is the primary artifact. There is no clear distinction between the features that would typically be present in a sharp image of a CIFAR-10 image.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The image contains some distinguishable color blobs, though they are not sharp or well-defined.
> - **Silhouette outlines**: There are faint outlines visible, but they are not clear or distinct.
> - **Spatial layout**: The spatial layout of the image is somewhat discernible, as the blobs seem to be arranged in a pattern, suggesting a certain degree of structure.
> - **Dominant hue**: The dominant hue appears to be a mix of light and dark shades, possibly indicating the presence of different object parts or textures.
> 
> #### MOST DEGRADED:
> - **Most destroyed region**: The entire image has been degraded, with the blurriness affecting all areas, including the edges, center, and background. The blurriness makes it impossible to identify specific features or details that would typically be present in a sharp image.
> 
> ### Conclusion:
> The image is heavily blurred, and no specific region or feature can be clearly identified. The blurriness affects the entire image, making it impossible to discern any surviving structure or details. The image is an outlier due to its significant distance from the cluster centroid.
> 
> Image 5 (outlier):
> ### Artifacts:
> The image appears to be intentionally blurred. The entire image is affected by this degradation, with no specific region standing out more than others. The blur is uniform across the image, making it difficult to discern any fine details or textures.
> 
> ### Surviving Structure:
> The surviving structure in this image is minimal. The original color and spatial layout are almost completely lost due to the blurring effect. The dominant hue is still somewhat discernible, as there is a faint blue background, but the shapes and objects within the image are no longer recognizable.
> 
> ### Most Degraded:
> The entire image has been most degraded by the blurring effect. There are no specific areas that are more affected than others, as the blur is uniform across the image. The most significant feature that has been destroyed is the ability to identify any objects or patterns within the image, as the blur obscures all fine details.

#### 🔧 Verification Tool Results

> • Blur accounts for 100.0% of all failures (778 images). Most commonly misclassified: garbage truck(114), tench(105), French horn(101). Most common wrong predictions: golf ball(710), cassette player(33), parachute(24). Avg distortion classifier confidence: 0.9020.
> • 96% of blur images already failed in the first epoch; 4% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: tench→golf ball (102 cases), church→golf ball (97 cases), French horn→golf ball (93 cases)
> • SUPPORTED: blur is a cause of these failures. the tagger found blur in 100.0% of all failures (778 of 778); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Blur

**⭕↔⚠️  Typical vs Outlier**

> The typical images show a uniform blur affecting the entire image, while the outlier images show a more pronounced blur in certain areas, leading to a different misclassification. The typical images misclassify due to the lack of discernible features, while the outliers misclassify due to the focus on specific misclassified regions.

**❌ What Misled the Model**

> The blurring in the images makes it difficult for the model to distinguish between the features of the true class and the features of the predicted class, leading to misclassification.

**📊 Confidence Assessment**

> The blurring is noticeable at 32×32 resolution, and the tagger's confidence in identifying the blur as a distortion is high due to the lack of any discernible features in the images.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model is misled by the lack of distinct features in the blurred images, leading to the misclassification of the true class.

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
| **blur** | The model is misled by the lack of distinct features in the blurred images, leading to the misclassification of the true class. |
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

*Report generated by `visiondev diagnose` · 2026-12-06 05:37*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*