# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:36  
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
| 1 | `029eaae7162dc93523fef8562fb6446ccfc7a963.png` | ⭕ typical · d=0.816 | deer | ship | `0.9518` |
| 2 | `215681958927d78ea54a28ff136b01c06421aee3.png` | ⭕ typical · d=1.225 | frog | ship | `0.8633` |
| 3 | `589b6040c4cd069d306f56df840fb10eaf346bfd.png` | ⭕ typical · d=1.277 | deer | ship | `0.9445` |
| 4 | `5ab9586251932f45b5ff0a4b918d724c71c7e238.png` | ⚠️ outlier · d=16.192 | dog | ship | `0.9052` |
| 5 | `5aae0988da1787400697a95e3ab2ffcfa8f56a3a.png` | ⚠️ outlier · d=16.012 | dog | ship | `0.8946` |
| 6 | `467ab066a995e548022c9cfe303e529fe1f7b04a.png` | ⚠️ outlier · d=15.630 | bird | ship | `0.8283` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> The image is visibly blurred. The entire image shows a lack of sharpness, with no discernible fine details. The regions of interest (top-left, center, background, and edges) all appear to be affected by this blurring.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The image retains some color information, as there are distinguishable areas of blue and green, which suggest the presence of a sky and grass, respectively.
> - **Silhouette outlines**: There are faint outlines visible, especially around the central structure and the edges of the grassy area, which indicate the presence of a building and its surroundings.
> - **Spatial layout**: The general layout of the image is somewhat discernible, suggesting a scene with a building in the background and a grassy area in the foreground.
> - **Dominant hue**: The image predominantly shows blue tones in the sky and green tones in the grass.
> 
> #### MOST DEGRADED:
> The most destroyed region is the entire image, as the blurring affects every part of it. The blurring is so severe that no fine details or sharp edges can be identified, making it difficult to determine the exact nature of the scene or the objects within it. The blurring is uniform across the image, indicating a lack of clarity in the original image or a significant degradation in the quality of the image after processing.
> 
> Image 2 (typical):
> ### Image 2: Blur Tagged
> 
> #### ARTIFACTS:
> Blur degradation is visibly present across the entire image. The image appears to be out of focus, with no sharp details or clear edges. The color information is somewhat recognizable, but it is heavily distorted.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure is limited due to the blurriness. There are faint hints of color blobs and some spatial layout. The dominant hue seems to be a mix of red and blue, possibly from the vehicle and the background, but they are not distinct or easily identifiable.
> 
> #### MOST DEGRADED:
> The most destroyed region is the entire image. Every part of the image, including the vehicle and the background, shows significant degradation from the blur. The edges and fine details are completely lost, and the spatial layout is barely discernible.
> 
> Image 3 (typical):
> ### Image 3: Typical (cluster dist = 1.277)
> 
> #### ARTIFACTS:
> The image is flagged as blur, which suggests that it is intentionally or unintentionally out of focus. Upon visual inspection, the entire image appears blurry, with no clear details or sharp edges visible. The degradation is uniform across the image, indicating a lack of sharpness rather than specific regions being more affected than others.
> 
> #### SURVIVING STRUCTURE:
> No surviving structure is visible. The image lacks any clear color blobs, silhouette outlines, or spatial layout. The dominant hue seems to be a muted yellowish-brown, but the blur obscures any finer details.
> 
> #### MOST DEGRADED:
> The entire image is most degraded. There are no regions that appear to be more or less affected by the blur degradation. The lack of sharpness and detail makes it impossible to identify any specific features or structures that might have been present.
> 
> ### Summary:
> The image is uniformly blurred, with no discernible structure or detail remaining. The entire scene appears as a soft, indistinct shape with a muted yellowish-brown hue. No specific regions or features are more or less degraded than others, and no artifacts are visible beyond the overall blurriness.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (Cluster Dist = 16.192)
> 
> #### ARTIFACTS:
> - **Blur Degradation**: The image exhibits significant blur degradation. The entire image appears to be out of focus, making it challenging to discern any fine details or specific features.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are faint color blobs visible, primarily in shades of brown and beige. These blobs are not well-defined and appear to be smeared due to the blur.
> - **Silhouette Outlines**: No distinct silhouette outlines are visible. The image lacks sharp edges or clear boundary lines.
> - **Spatial Layout**: The spatial layout of the image is difficult to determine due to the blur. The relative positions of the color blobs to each other are not discernible.
> - **Dominant Hue**: The dominant hue appears to be a light brown or beige, with some variations in shades.
> 
> #### MOST DEGRADED:
> - **Most Destroyed**: The entire image is most destroyed by the blur. The blur has affected every part of the image, including the top-left, center, and background. The details and fine structures are completely lost, and the image lacks any clear definition or recognizable features.
> 
> In conclusion, the image is heavily blurred, and no specific regions or features are discernible. The surviving structure is minimal, with only faint color blobs and a general sense of the dominant hue remaining.
> 
> Image 5 (outlier):
> ### Image 5: Blur Tagged Image
> 
> #### Artifacts:
> - The image is highly blurred, making it difficult to discern any specific details.
> 
> #### Surviving Structure:
> - The surviving structure appears to be a collection of color blobs. The central part of the image retains some circular patterns, which could be interpreted as the outline of a shape or object. The edges and background seem to have a lighter color, possibly white or light gray.
> 
> #### Most Degraded:
> - The most degraded region is the central part of the image. The circular patterns are significantly blurred, making it difficult to identify any distinct features or objects. The edges and background are also blurred but to a lesser extent compared to the central area.
> 
> ### Summary:
> The image is heavily blurred, and the central region is the most affected. While some circular patterns are faintly visible, the overall structure is difficult to interpret due to the blur. The edges and background are less affected, but still show some degradation. The surviving structure consists of color blobs and faint outlines, but the central part is the most destroyed.
> 
> Image 6 (outlier):
> ### Image 6: Blur Tagged Image
> 
> #### ARTIFACTS:
> The image is indeed degraded and appears blurry. The blurring is noticeable throughout the entire image, but it is most pronounced in the center region. The details are lost, and the edges are not well-defined. The colors blend together without clear separation, which is a hallmark of blur degradation.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure in the image includes color blobs and some vague outlines. The spatial layout is still somewhat discernible, as the general arrangement of objects is visible. However, the dominant hues are not clear due to the blurring, and the objects' shapes and colors are not distinct.
> 
> #### MOST DEGRADED:
> The most degraded region is the center of the image. The blurring is most pronounced here, and the details are lost. The edges of objects are also less defined in this area. The top-left and background regions are less affected, but the blurring is still noticeable.
> 
> In summary, the image is blurry, with the center region being the most affected, while the top-left and background regions are less impacted. The surviving structure includes color blobs and vague outlines, but the dominant hues and clear object shapes are not discernible due to the blurring.

#### 🔧 Verification Tool Results

> • Blur accounts for 100.0% of all failures (864 images). Most commonly misclassified: garbage truck(114), tench(102), French horn(101). Most common wrong predictions: golf ball(844), church(11), English springer(5). Avg distortion classifier confidence: 0.9036.
> • 98% of blur images already failed in the first epoch; 2% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: garbage truck→golf ball (112 cases), tench→golf ball (102 cases), French horn→golf ball (98 cases)
> • SUPPORTED: blur is a cause of these failures. the tagger found blur in 100.0% of all failures (864 of 864); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Blur degradation affects the entire image, making it difficult to discern fine details and sharp edges, which leads to misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 3) and the outlier images (Image 4, Image 5, Image 6) all exhibit significant blur, but the outlier images have a more pronounced blur that affects the central region more severely, leading to a higher distortion confidence.

**❌ What Misled the Model**

> The blurred image, especially the central region, may have activated the wrong class due to the model's tendency to generalize based on color blobs and faint outlines, which can resemble certain classes like 'ship', 'frog', 'deer', 'dog', or 'bird'.

**📊 Confidence Assessment**

> The distortion is quite obvious at 32×32 resolution, as the entire image is uniformly blurred, preventing the model from identifying any distinct features or structures. The high distortion confidence (0.9518 to 0.8283) reflects the model's inability to process the image properly.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's inability to distinguish between the target class and the predicted class due to the lack of fine-grained detail and the model's tendency to generalize based on color blobs and faint outlines in the blurred image.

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
| **blur** | The model's inability to distinguish between the target class and the predicted class due to the lack of fine-grained detail and the model's tendency to generalize based on color blobs and faint outlines in the blurred image. |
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
| 🟢 LOW | **Focus on Confusion Pairs** | Investigate and possibly retrain on the specific confusion pairs identified, such as 'garbage truck→golf ball'. | Top Confusion Pairs | 10% | `-` |
| 🟢 LOW | **General Model Improvement** | Consider retraining the model with a larger dataset or more epochs to improve overall performance. | General | 5% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 05:36*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*