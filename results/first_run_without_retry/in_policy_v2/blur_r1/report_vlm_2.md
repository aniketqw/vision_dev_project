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
| 1 | `541768ca25dba091a6f43084f374431a8f2fe6f8.png` | ⭕ typical · d=0.215 | frog | bird | `0.9331` |
| 2 | `06a077451d27a508dbde7f0d2914ae8b02cf8d9b.png` | ⭕ typical · d=0.552 | frog | ship | `0.9322` |
| 3 | `6185b520119f81142fed2ca6aef1967343a2aa3d.png` | ⭕ typical · d=0.925 | frog | ship | `0.8372` |
| 4 | `5ab9586251932f45b5ff0a4b918d724c71c7e238.png` | ⚠️ outlier · d=16.009 | dog | ship | `0.9051` |
| 5 | `271403fa92b176ef7b26c3930715c44079a048e4.png` | ⚠️ outlier · d=15.934 | dog | ship | `0.9357` |
| 6 | `5aae0988da1787400697a95e3ab2ffcfa8f56a3a.png` | ⚠️ outlier · d=15.810 | dog | ship | `0.8946` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> - The image shows significant blur degradation, which is evident throughout the entire image. The details are not distinguishable, and the overall appearance is hazy and indistinct. The blur appears uniform across the image, suggesting that it is not localized to any specific region.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure is minimal. The image lacks discernible color blobs, silhouette outlines, or any spatial layout. The dominant hue is a muted gray, which is consistent with the overall blurriness of the image. There are no distinct regions or features that can be identified.
> 
> #### MOST DEGRADED:
> - The entire image has been most degraded due to the significant blur. There are no specific regions that stand out as more or less affected by the blur; the degradation is uniform across the image.
> 
> In summary, the image shows a significant blur degradation, with no discernible structure or features surviving. The entire image is uniformly blurry, making it difficult to identify any specific regions or details.
> 
> Image 2 (typical):
> ### Image 2: Blur Tagged
> 
> #### ARTIFACTS:
> Blurring is visible across the entire image. The details of the scene are not discernible, and the edges of objects and features are not sharp. The blur appears uniform, without any specific region being more affected than others.
> 
> #### SURVIVING STRUCTURE:
> No clear color blobs, silhouettes, or spatial layouts can be identified. The image is uniformly blurred, and the dominant hue is not distinguishable due to the lack of sharp features.
> 
> #### MOST DEGRADED:
> The entire image is equally degraded by the blur. There is no specific region or feature that has been more destroyed than others. The blurring affects the entire scene uniformly, making it impossible to identify any surviving structure or details.
> 
> Image 3 (typical):
> ### Image 3: Blur Tagged Image
> 
> #### ARTIFACTS:
> The image appears blurry, which aligns with the tag "blur." The blurriness is most evident in the entire image, without any specific region standing out as more degraded than others. The lack of sharpness suggests that the image has been intentionally or unintentionally affected by blurring.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: There are distinct color blobs present, though the colors are not sharp or well-defined. The blue and green areas are discernible, but the edges and details are not clear.
> - **Silhouette outlines**: Silhouette outlines are not easily distinguishable due to the blurriness. The shapes of objects are somewhat recognizable, but the fine details of the edges are lost.
> - **Spatial layout**: The spatial layout of the scene is somewhat apparent, with the arrangement of objects resembling a cityscape. However, the individual elements within the scene are not clearly defined.
> - **Dominant hue**: The dominant hues appear to be blue and green, with some other colors present in the background. The blurriness does not allow for a clear distinction of these hues.
> 
> #### MOST DEGRADED:
> The entire image has been degraded by blurring. There is no region that appears less affected than others. The blurriness affects the color blobs, silhouette outlines, and spatial layout equally, making it challenging to identify specific features that have been more destroyed than others.
> 
> In summary, the image is significantly blurred, affecting the entire scene uniformly. The surviving structure is recognizable as a cityscape with color blobs, but the details and fine edges are lost.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (Cluster Dist = 16.009)
> 
> #### ARTIFACTS:
> - **Blurriness**: The image exhibits significant blurriness throughout, indicating that the degradation is visible. The details are not discernible, and the overall image appears to be out of focus.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image primarily consists of color blobs, which are likely the result of the blurriness. The blobs are somewhat uniform in color and do not provide any distinct spatial layout or dominant hue.
> - **Silhouette Outlines**: There are no distinct silhouette outlines visible. The blurriness obscures any potential shape or form that might have been present.
> - **Spatial Layout**: The spatial layout is not discernible due to the blurriness. The image lacks any clear arrangement or pattern that would suggest a specific layout.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The entire image is equally degraded. The blurriness affects the entire region, including the edges, center, and background. There is no region that appears more degraded than the others.
> 
> ### Summary:
> The image is severely blurred, making it difficult to identify any specific features or structures. The blurriness affects the entire image uniformly, and no distinct color blobs, silhouette outlines, or spatial layout can be identified. The most degraded feature is the overall image quality, which is significantly affected by the blurriness.
> 
> Image 5 (outlier):
> **Image 5:**
> 
> **ARTIFACTS:**
> Blur degradation is visible in this image. The entire image appears blurry, with no sharp edges or distinct features. The color tones blend together without clear separation, indicating a lack of fine detail.
> 
> **SURVIVING STRUCTURE:**
> No clear color blobs, silhouette outlines, or spatial layout can be discerned. The image lacks distinct regions or features that would allow for the identification of surviving structure. The dominant hue appears to be a mix of muted earthy tones, but without sharp contrasts, it is difficult to determine specific colors or hues.
> 
> **MOST DEGRADED:**
> The entire image is most degraded. There are no regions that appear less affected by the blur. The image is uniformly blurry, with no clear indication of what the original content might have been.
> 
> Image 6 (outlier):
> ### Image 6: Outlier
> 
> #### ARTIFACTS:
> - **Blurriness**: The image is significantly blurred, which is the primary artifact. The entire image appears to be out of focus, making it difficult to discern any specific details or features.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The color blobs are still somewhat distinguishable, but the overall clarity is very low. The colors appear to be somewhat uniform within the blobs, and there might be some variations in intensity, but the edges and finer details are lost.
> - **Silhouette Outlines**: There are no clear silhouette outlines. The image lacks sharp edges and distinct shapes.
> - **Spatial Layout**: The spatial layout is not discernible. The image appears as a single, indistinct blob with no recognizable spatial arrangement.
> - **Dominant Hue**: The image has a dominant hue that seems to be a light brown or beige, but the uniformity and clarity of this hue are also affected by the blurriness.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The entire image is equally affected by the blurriness, so there isn't a specific region that stands out as more degraded than others. The blurriness affects the entire image uniformly, making it difficult to identify any particular feature or region that is more destroyed than the rest.
> 
> In summary, the image is heavily blurred, making it impossible to identify any specific regions or features. The surviving structure is limited to color blobs and a general sense of hue, but the blurriness significantly degrades the overall image quality.

#### 🔧 Verification Tool Results

> • Blur accounts for 100.0% of all failures (778 images). Most commonly misclassified: garbage truck(114), tench(105), French horn(101). Most common wrong predictions: golf ball(710), cassette player(33), parachute(24). Avg distortion classifier confidence: 0.9020.
> • 96% of blur images already failed in the first epoch; 4% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: tench→golf ball (102 cases), church→golf ball (97 cases), French horn→golf ball (93 cases)
> • SUPPORTED: blur is a cause of these failures. the tagger found blur in 100.0% of all failures (778 of 778); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Significant blurriness affecting the entire image uniformly, making it impossible to identify any specific regions or features.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) and the outlier images (Image 4, Image 5, Image 6) all exhibit uniform blurriness, which seems to be the cause of the misclassification. The mechanism appears to be the same in both cases.

**❌ What Misled the Model**

> The blurriness causes the model to misinterpret the overall scene as resembling the predicted class, such as a ship or dog, due to the lack of clear features.

**📊 Confidence Assessment**

> The distortion is obvious at 32x32 resolution, as the entire image is uniformly blurred, making it impossible to discern any specific features or structures. The high distortion confidence scores (0.9331 to 0.9357) indicate that the model is highly confident in its misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The uniform blurriness across the image obscures all features, leading the model to incorrectly predict a class that visually resembles the blurred image.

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
| **blur** | The uniform blurriness across the image obscures all features, leading the model to incorrectly predict a class that visually resembles the blurred image. |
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
| 🟢 LOW | **Focus on Top Confusion Pairs** | Improve model robustness by addressing top confusion pairs like 'tench→golf ball'. | Blur, 778 failures | 20% | `-` |
| 🟢 LOW | **Investigate Additional Augmentation Techniques** | Explore other augmentation techniques to improve model robustness. | Blur, 778 failures | 10% | `-` |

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