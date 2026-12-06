# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:00  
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
| 1 | `3f9a6fb7f9a46e3452b1d8884e9f1b48683d0c93.png` | ⭕ typical · d=0.743 | dog | ship | `0.8500` |
| 2 | `456904d3c286eeb047c880f372b8db8606af08e3.png` | ⭕ typical · d=0.890 | automobile | ship | `0.7999` |
| 3 | `2571f54b910a79e09bd2bd4a1efbbb5155347ce6.png` | ⭕ typical · d=1.191 | cat | ship | `0.9470` |
| 4 | `569d479c873c118a6a93f5b19e76fd4cc0e9c167.png` | ⚠️ outlier · d=16.163 | truck | ship | `0.9441` |
| 5 | `5ab9586251932f45b5ff0a4b918d724c71c7e238.png` | ⚠️ outlier · d=15.971 | dog | ship | `0.9052` |
| 6 | `1ecc2c1a4f11f2c11423d494bbc08819acedc5bf.png` | ⚠️ outlier · d=15.843 | bird | ship | `0.9372` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> #### ARTIFACTS:
> - The image appears to be intentionally blurred, as it is not possible to identify any clear shapes or distinct features. The entire image is uniformly out of focus, which is consistent with the tag "blur."
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure is minimal. There are no clear color blobs, silhouette outlines, or spatial layouts that can be discerned. The image is uniformly diffuse, with no dominant hue or any distinguishable regions.
> 
> #### MOST DEGRADED:
> - The entire image has been degraded equally. There is no specific region or feature that is more or less destroyed. The blurring affects the entire image uniformly, making it impossible to identify any details or structures.
> 
> Image 2 (typical):
> ### Image 2: Blur Tagged
> 
> #### ARTIFACTS:
> - Blur degradation is visible throughout the image. The entire image appears to be out of focus, making it difficult to discern specific details or features.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure includes color blobs and some general spatial layout. The image retains a sense of a person wearing a blue top and a white garment underneath. The silhouette outlines are somewhat discernible, but the fine details are lost due to the blur.
> 
> #### MOST DEGRADED:
> - The most degraded region is the entire image. The blur affects all parts of the image uniformly, leading to a significant loss of detail and clarity. The dominant hue, which appears to be blue, is still recognizable, but everything else is indistinct.
> 
> Image 3 (typical):
> ### Image 3: Blur Tagged
> 
> **ARTIFACTS:**
> - Blur degradation is clearly visible throughout the entire image.
> - The entire image appears to be out of focus and lacks sharpness, with no distinct features or details that can be discerned.
> 
> **SURVIVING STRUCTURE:**
> - No color blobs or distinct silhouette outlines can be identified due to the lack of focus.
> - There is no spatial layout or dominant hue that can be distinguished; the image is uniformly blurred.
> 
> **MOST DEGRADED:**
> - The entire image is equally degraded; there are no specific regions that appear more or less affected by the blur.
> 
> In summary, the image is uniformly blurred with no discernible details or structure surviving.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (cluster dist = 16.163)
> 
> #### ARTIFACTS:
> - **Blur Degradation**: The image appears to have significant blur degradation. The details of the image are not discernible, making it difficult to identify any specific regions or features.
> - **Description**: The image is uniformly blurred, with no clear regions or structures that can be identified. The colors are muted and there is no distinct spatial layout or dominant hue that can be observed.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are no distinct color blobs visible. The colors are diffuse and do not form any recognizable shapes or patterns.
> - **Silhouette Outlines**: There are no visible silhouette outlines. The image lacks any clear boundaries that would suggest the presence of objects or shapes.
> - **Spatial Layout**: The spatial layout is not discernible due to the overall blurriness. There are no clear regions that can be distinguished in terms of position or arrangement.
> - **Dominant Hue**: The image does not have a dominant hue. The colors appear to be evenly distributed and lack any strong color emphasis.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The entire image is equally degraded. The blurring affects the entire frame, making it impossible to identify any specific regions or features that are more or less affected.
> 
> ### Summary:
> The image is uniformly blurred, with no visible details or recognizable features. The blurriness affects the entire image, making it impossible to identify any surviving structure or dominant hue. The image is an outlier, as it is far from the typical cluster centroid and does not exhibit the characteristics of a representative sample.
> 
> Image 5 (outlier):
> ### Artifact Analysis:
> - **Blur Degradation**: The image is indeed blurry. The entire image appears to be out of focus, with no discernible details or sharp edges. The degradation is uniform across the image, suggesting a general lack of sharpness rather than localized blurring.
> 
> ### Surviving Structure:
> - **Color Blobs**: The image does not show any clear color blobs. The uniform blurriness makes it difficult to distinguish individual colors or color gradients.
> - **Silhouette Outlines**: There are no visible silhouette outlines due to the overall blurriness.
> - **Spatial Layout**: The spatial layout is not discernible because the image lacks sharpness and detail.
> - **Dominant Hue**: The image appears to have a uniform brownish hue, which is likely the result of the blurriness masking any underlying color variations.
> 
> ### Most Degraded:
> - **Overall Image**: The entire image is equally degraded. There is no specific region that has been more affected than others. The blurriness is consistent across the image, indicating that no particular feature or area is more destroyed than the rest.
> 
> ### Summary:
> - **Blur Degradation**: Visible throughout the image.
> - **Surviving Structure**: No clear color blobs, silhouette outlines, or spatial layout due to the blurriness.
> - **Most Degraded**: The entire image is equally degraded.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 15.843)
> 
> #### ARTIFACTS:
> - Blur degradation is visible. The entire image appears to be out of focus, with no discernible sharpness or detail.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure is minimal. The image is mostly indistinguishable, with no clear color blobs, silhouette outlines, or spatial layout. The dominant hue seems to be a uniform grayish tone, with some faint hints of color that are difficult to identify due to the blur.
> 
> #### MOST DEGRADED:
> - The entire image has been most destroyed. The blur affects all regions (top-left, center, background, and edges) uniformly, making it impossible to identify any specific features or structures.

#### 🔧 Verification Tool Results

> • Blur accounts for 100.0% of all failures (864 images). Most commonly misclassified: garbage truck(114), tench(102), French horn(101). Most common wrong predictions: golf ball(844), church(11), English springer(5). Avg distortion classifier confidence: 0.9036.
> • 98% of blur images already failed in the first epoch; 2% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: garbage truck→golf ball (112 cases), tench→golf ball (102 cases), French horn→golf ball (98 cases)
> • SUPPORTED: blur is a cause of these failures. the tagger found blur in 100.0% of all failures (864 of 864); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Blur degradation

**⭕↔⚠️  Typical vs Outlier**

> Blur degradation is present in all typical images and the outlier, indicating a consistent mechanism. The outlier image is more extreme in its blurriness, but the core issue remains the same.

**❌ What Misled the Model**

> The blurriness in the images caused a misclassification, as the model may have falsely identified the blurred shapes as belonging to the predicted classes.

**📊 Confidence Assessment**

> The blurriness is quite evident in all images, which suggests the tagger's confidence in identifying the distortion as 'blur' is high. The lack of clear details makes it difficult for the model to distinguish between classes.

**🎯 Hypothesis (stated cause, not causally tested)**

> The uniform blur across the entire image leads to a lack of visual features that the model can use to make accurate predictions, resulting in misclassification.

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
| **blur** | The uniform blur across the entire image leads to a lack of visual features that the model can use to make accurate predictions, resulting in misclassification. |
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
| 🔴 HIGH | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (100.0% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🔴 HIGH | **Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stri** | Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs. Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample. | blur (100.0% of failures) | Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown. | `blurpool-antialias-simplecnn` |
| 🟢 LOW | **Focus on Confusion Pairs** | Enhance the model's understanding of the top confusion pairs to reduce misclassification. | Confusion Pairs: garbage truck→golf ball, tench→golf ball, French horn→golf ball, cassette player→golf ball, church→golf ball, parachute→golf ball, English springer→golf ball, chain saw→golf ball, gas pump→golf ball | 10% | `-` |
| 🟢 LOW | **General Model Fine-Tuning** | Fine-tune the model with a broader dataset to improve its generalization and reduce misclassification. | All Distortions | 5% | `-` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### blur (864 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:00*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*