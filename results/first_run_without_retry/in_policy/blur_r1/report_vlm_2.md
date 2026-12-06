# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:38  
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
| 1 | `1d653d2ee7637c1d89324047bf90718063df5f1e.png` | ⭕ typical · d=0.741 | deer | ship | `0.9398` |
| 2 | `5cd93855065e2acd7a5aa34bca6c4c17b1e34e9a.png` | ⭕ typical · d=1.069 | cat | ship | `0.9097` |
| 3 | `09f89558d0602bffffb9452f0b51e9b59d4e5150.png` | ⭕ typical · d=1.170 | horse | ship | `0.8855` |
| 4 | `4572fa30e503486eb13fb815711fb1ae4a347967.png` | ⚠️ outlier · d=17.637 | cat | bird | `0.8972` |
| 5 | `2cbcea3a60df5452ef4f9c929d294710c563ec0a.png` | ⚠️ outlier · d=17.637 | cat | bird | `0.9103` |
| 6 | `104355b529acb445b357134c58c3235bb835bbe4.png` | ⚠️ outlier · d=17.414 | automobile | ship | `0.8955` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> - **Blurriness**: The image is visibly blurred, which is evident throughout the entire image. The details of the structure and the building are not discernible, and the edges and finer details are softened.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains color blobs that represent the general color distribution of the original scene. The dominant colors are blue (sky) and white (building), but due to the blurriness, these colors are not sharp or distinct.
> - **Silhouette Outlines**: The silhouette of the building is faintly visible, but it is not clear or defined. The edges of the building and the ground appear somewhat indistinct.
> - **Spatial Layout**: The spatial layout of the scene is not clearly defined. The relative positions of the building and the background (sky and ground) are somewhat recognizable, but the details are lost due to the blur.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The entire image is degraded due to the blurriness. The blurring affects the color blobs, silhouette outlines, and the spatial layout equally. The most significant degradation is in the loss of fine details and sharpness.
> 
> ### Summary:
> The image is heavily blurred, with no discernible fine details or sharp edges. The dominant hues (blue and white) are still recognizable, but the overall quality is poor. The silhouette of the building is faintly visible, but it lacks clarity. The blurriness affects the entire image equally, making it difficult to identify any specific region or feature that is more degraded than others.
> 
> Image 2 (typical):
> **Image 2:**
> 
> **ARTIFACTS:** The image is visibly blurred, which aligns with the tagger's flagging of it as "blur." The entire image appears out of focus, with no discernible sharp details.
> 
> **SURVIVING STRUCTURE:** The surviving structure in this image is minimal. The color blobs are indistinguishable, and there are no clear silhouette outlines or spatial layouts. The dominant hue is a mix of muted tones, but it is difficult to identify specific colors due to the blurriness.
> 
> **MOST DEGRADED:** The image is uniformly degraded across the entire region. There is no specific feature or area that has been more destroyed than others; the entire image is out of focus. The lack of sharpness affects the entire visual structure, making it impossible to discern any particular region or feature that has been more degraded than the rest.
> 
> Image 3 (typical):
> ### Image 3: Blur Tagged
> 
> #### ARTIFACTS:
> Blur degradation is visible in this image. The entire image appears to be out of focus, with a lack of sharp detail and clarity. The edges are not well-defined, and there is a general softness throughout the image.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: Some color distinctions are still apparent. There are patches of green, yellow, and brown, which might be indicative of the original objects or regions in the image.
> - **Silhouette Outlines**: The outlines of shapes are not clear, making it difficult to discern specific objects or features.
> - **Spatial Layout**: The spatial layout of the image is somewhat recognizable, as the arrangement of color blobs suggests a possible structure, but it is not sharp or distinct.
> - **Dominant Hue**: The image seems to have a mix of colors, but it is difficult to determine a dominant hue due to the lack of clarity.
> 
> #### MOST DEGRADED:
> The entire image is most degraded due to the overall blurriness. The lack of sharpness and detail affects all regions, making it challenging to identify specific features or objects within the image.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (Cluster Dist = 17.637)
> 
> #### ARTIFACTS:
> - **Blurriness**: The image exhibits significant blurriness throughout. The details are not discernible, and the overall image appears as a hazy representation of the original object.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are faint color blobs visible. The red and blue colors are distinguishable, but they are not clear or sharp.
> - **Silhouette Outlines**: The general shape of the object is still somewhat recognizable, though the edges are not well-defined due to the blurriness.
> - **Spatial Layout**: The spatial layout of the object is still apparent, even though the finer details are lost.
> - **Dominant Hue**: The dominant hues are red and blue, which are the most prominent colors in the image.
> 
> #### MOST DEGRADED:
> - **Entire Image**: The blurriness affects the entire image, making it impossible to discern specific features or details. The degradation is uniform across the image.
> 
> Image 5 (outlier):
> ### IMAGE 5: Blur Tagged Image
> 
> #### ARTIFACTS:
> - Blur degradation is visible throughout the image. The entire image appears to be out of focus, with no sharp details or clear edges.
> 
> #### SURVIVING STRUCTURE:
> - The image does not have any surviving structure beyond what appears to be faint color blobs. The outlines and spatial layout are not discernible. The dominant hue is a mix of gray tones, with some red and white accents, but these are not distinct enough to form any recognizable shapes or patterns.
> 
> #### MOST DEGRADED:
> - The entire image is most degraded. There are no specific regions that stand out as more affected than others. The blur affects the entire image uniformly, making it impossible to identify any surviving structure or details.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 17.414)
> 
> #### ARTIFACTS:
> The image is tagged as "blur," which suggests a degradation in sharpness and detail. Upon visual inspection, it is evident that the image is indeed blurry. The blurring affects the entire image uniformly, with no specific region standing out as more degraded than others. There are no distinct color blobs, silhouettes, or spatial layouts that can be clearly identified due to the blurriness. The dominant hue is a mix of earthy tones, but the lack of sharpness makes it difficult to discern any specific color.
> 
> #### SURVIVING STRUCTURE:
> The image lacks clear surviving structure. The blurriness has rendered any color blobs, silhouette outlines, or spatial layouts indiscernible. The overall impression is one of uniform softness, with no distinct features standing out.
> 
> #### MOST DEGRADED:
> The entire image has been most degraded by the blurriness. There are no specific regions that appear more or less affected than others. The blurring is uniform across the entire image, making it impossible to identify any surviving structure or detail.

#### 🔧 Verification Tool Results

> • Blur accounts for 100.0% of all failures (778 images). Most commonly misclassified: garbage truck(114), tench(105), French horn(101). Most common wrong predictions: golf ball(710), cassette player(33), parachute(24). Avg distortion classifier confidence: 0.9020.
> • 96% of blur images already failed in the first epoch; 4% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: tench→golf ball (102 cases), church→golf ball (97 cases), French horn→golf ball (93 cases)
> • SUPPORTED: blur is a cause of these failures. the tagger found blur in 100.0% of all failures (778 of 778); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Blurriness

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) show a uniform blurriness throughout the image, which is the main reason for the wrong prediction. The outlier images (Image 4, Image 5, Image 6) also exhibit blurriness, but the blurriness is more pronounced, affecting the entire image equally.

**❌ What Misled the Model**

> The blurriness makes it difficult to discern the fine details and sharp edges of the objects in the image. In the case of Image 1, the blurriness makes the structure of the building resembling a ship, leading the model to predict it as a ship. Similarly, in Image 4, the blurriness makes the object resembling a bird, leading the model to predict it as a bird.

**📊 Confidence Assessment**

> The distortion confidence values provided in the ground truth labels are high, indicating that the blurriness is significant and affects the entire image. The blurriness is obvious at 32×32 resolution, making it a clear visual artifact that could mislead the model.

**🎯 Hypothesis (stated cause, not causally tested)**

> The blurriness causes the model to misinterpret the visual features of the object, leading to a wrong prediction.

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
| **blur** | The blurriness causes the model to misinterpret the visual features of the object, leading to a wrong prediction. |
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

*Report generated by `visiondev diagnose` · 2026-12-06 05:38*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*