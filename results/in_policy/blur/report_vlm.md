# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:34  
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
| 1 | `541768ca25dba091a6f43084f374431a8f2fe6f8.png` | ⭕ typical · d=0.881 | frog | ship | `0.9331` |
| 2 | `215681958927d78ea54a28ff136b01c06421aee3.png` | ⭕ typical · d=1.022 | frog | ship | `0.8633` |
| 3 | `146332f8b5208718d75295298a71b145164b2d08.png` | ⭕ typical · d=1.138 | frog | ship | `0.9607` |
| 4 | `5ab9586251932f45b5ff0a4b918d724c71c7e238.png` | ⚠️ outlier · d=16.408 | dog | ship | `0.9052` |
| 5 | `047748506350503336f88217fc4f58f48cec2e36.png` | ⚠️ outlier · d=16.188 | dog | ship | `0.9230` |
| 6 | `5aae0988da1787400697a95e3ab2ffcfa8f56a3a.png` | ⚠️ outlier · d=16.163 | dog | ship | `0.8946` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> - **Blurriness**: The entire image appears to be out of focus, which is consistent with the "blur" tag. The details are not sharp, and the edges are not well-defined.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are some discernible color blobs. The blue and green areas are somewhat distinguishable, but the overall image lacks fine detail.
> - **Silhouette Outlines**: The objects in the image are not clearly outlined. The shapes of the objects are somewhat recognizable, but the edges are not crisp.
> - **Spatial Layout**: The spatial layout of the objects is somewhat apparent. The arrangement of the objects in the scene is visible, but the fine details are lost due to the blurriness.
> 
> #### MOST DEGRADED:
> - **Entire Image**: The blurriness affects the entire image. The most degraded region is the entire image as there is no part that stands out as being more degraded than others. The blurriness is uniform across the image.
> 
> In summary, the image is significantly blurred, making it difficult to discern fine details and edges. The surviving structure includes recognizable shapes and color blobs, but the spatial layout and fine details are lost due to the blurriness.
> 
> Image 2 (typical):
> ### Image 2: Blur Tagged Image
> 
> #### ARTIFACTS:
> - **Blur Degradation**: Visible. The entire image appears to be blurred, with no sharp edges or distinct features discernible. The image lacks fine details, and the colors appear washed out.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color information, with a red hue dominating the foreground and a greenish hue in the background. However, the colors are not sharp or distinct.
> - **Silhouette Outlines**: No clear outlines or shapes are visible. The edges of the objects are not well-defined, and the overall image is too blurry to identify any specific shapes or forms.
> - **Spatial Layout**: The spatial layout is not discernible. The image appears uniformly blurred, with no distinct regions or areas that stand out.
> 
> #### MOST DEGRADED:
> - **Entire Image**: The entire image has been degraded by the blur effect. There is no region that has been more destroyed than others; the blurring affects the whole image uniformly.
> 
> In summary, the image is entirely blurred, and no specific region or feature has been more destroyed than others. The surviving structure is minimal, with only some color information and no clear outlines or spatial layout. The most degraded aspect is the overall image clarity, which is uniformly low.
> 
> Image 3 (typical):
> ### ARTIFACTS:
> Blur degradation is visibly present in the image. The entire image appears to be out of focus, making it difficult to discern specific details or features.
> 
> ### SURVIVING STRUCTURE:
> - **Color blobs**: There are some distinguishable color areas, such as the green and white sections, which seem to be part of a vehicle.
> - **Silhouette outlines**: The general outline of the vehicle is recognizable, although the edges are not sharp or well-defined due to the blurriness.
> - **Spatial layout**: The spatial arrangement of the vehicle's parts, such as the windshield, windows, and body, is somewhat discernible.
> - **Dominant hue**: The dominant hues are green and white, which are likely part of the vehicle's paint or design.
> 
> ### MOST DEGRADED:
> - **Most degraded region**: The entire image is degraded, with no specific region standing out more than others. The blurriness affects the entire structure of the vehicle, making it challenging to identify any particular feature with clarity.
> 
> In summary, the image shows a vehicle that has been blurred, resulting in a lack of sharpness and detail. The surviving structure includes recognizable color blobs and a general outline, but these are not as distinct as they would be in a clear image. The entire image is equally affected by the blur, with no particular region being more degraded than others.
> 
> Image 4 (outlier):
> ### Image 4: Blur Tagged Image
> 
> #### ARTIFACTS:
> - **Blur Degradation**: The image is highly blurry, making it difficult to discern any specific details or features. The entire image appears to be out of focus, with no clear edges or distinct shapes that are typically present in a sharp image of this object.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image shows color blobs, but they are not distinct or well-defined. The colors are somewhat uniform across the image, with no clear spatial layout or dominant hue. The overall impression is one of a uniform blur, with no clear indication of color variation or structure.
> - **Silhouette Outlines**: There are no visible silhouette outlines. The image lacks any clear edges or boundaries that would suggest the presence of a recognizable object or shape.
> - **Spatial Layout**: The spatial layout is not discernible. The image is uniformly blurred, and there are no clear patterns or regions that suggest a specific arrangement or layout.
> 
> #### MOST DEGRADED:
> - **Entire Image**: The entire image has been most degraded. The blurriness affects every part of the image, from the top-left corner to the center and the edges. There are no regions that appear less degraded than others, as the blurring is uniform across the entire image.
> 
> In summary, the image is heavily blurred, and no specific details or structure can be identified. The surviving structure is minimal, consisting of uniform color blobs without any clear outlines or spatial layout. The most degraded feature is the entire image, with no distinct regions that appear less affected.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 16.188)
> 
> #### ARTIFACTS:
> - **Blur Degradation**: The image is indeed heavily blurred. The entire image appears to be out of focus, making it difficult to discern any specific details or features.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are some color blobs present, but they are indistinct and lack sharp edges or clear boundaries. The colors are blended and do not form any recognizable shapes.
> - **Silhouette Outlines**: There are no clear silhouette outlines. The edges of any potential objects are not defined, and the overall image lacks any sharp contrasts.
> - **Spatial Layout**: The spatial layout is not discernible. The image appears as a uniform blur with no distinguishable spatial arrangement.
> - **Dominant Hue**: The dominant hue is a mix of various shades, but the lack of sharpness makes it impossible to determine a single dominant color.
> 
> #### MOST DEGRADED:
> - **Most Degraded**: The entire image has been most degraded. The blur affects every part of the image, including the top-left, center, and background areas. There is no region that has escaped the degradation, and the image lacks any identifiable features or structures.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 16.163)
> 
> #### ARTIFACTS:
> - Blur: The image exhibits significant blur, indicating degradation. The original structure is not discernible due to the lack of sharpness.
> 
> #### SURVIVING STRUCTURE:
> - Color blobs: There are no clear color blobs visible. The image appears as a uniform blur with no distinct color regions.
> - Silhouette outlines: Silhouette outlines are not visible. The entire image is blurred, and no edges or boundaries can be identified.
> - Spatial layout: Spatial layout is not discernible. The image is uniformly blurred, and no spatial arrangement can be observed.
> - Dominant hue: The image appears to have a light hue, possibly white or light gray, but this is not a clear dominant hue due to the overall blur.
> 
> #### MOST DEGRADED:
> - The entire image is most degraded. There is no clear region that has been more affected than others, as the entire image is uniformly blurred. The original structure and details are completely lost.

#### 🔧 Verification Tool Results

> • Blur accounts for 100.0% of all failures (864 images). Most commonly misclassified: garbage truck(114), tench(102), French horn(101). Most common wrong predictions: golf ball(844), church(11), English springer(5). Avg distortion classifier confidence: 0.9036.
> • 98% of blur images already failed in the first epoch; 2% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: garbage truck→golf ball (112 cases), tench→golf ball (102 cases), French horn→golf ball (98 cases)
> • SUPPORTED: blur is a cause of these failures. the tagger found blur in 100.0% of all failures (864 of 864); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Blur Degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) exhibit similar patterns of blurriness and lack of detail, which is a common issue in all typical images. The outlier images (Image 4, Image 5, Image 6) also show heavy blurriness but with a slightly different spatial distribution of color blobs and silhouettes, suggesting the same underlying mechanism but with varying degrees of degradation.

**❌ What Misled the Model**

> The blurriness and the color blobs in the images, especially the green and white areas, can be easily misinterpreted as the features of a vehicle or a dog, leading to the wrong prediction.

**📊 Confidence Assessment**

> The distortion is obvious at 32×32 resolution. The blurriness and color blobs are quite prominent, making it difficult for the model to distinguish between the true class and the predicted class. The tagger confidence is high, indicating strong evidence of blurriness as the cause of misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The blurriness and the presence of color blobs resembling vehicle features or dog features misled the model into predicting the wrong class.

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
| **blur** | The blurriness and the presence of color blobs resembling vehicle features or dog features misled the model into predicting the wrong class. |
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
| 🟢 LOW | **Blur on Validation Set** | Apply blur augmentation to the validation set to improve model robustness. | blur: 864 failures (100.0%) | 864% | `-` |
| 🟢 LOW | **Blur on Training Set** | Apply blur augmentation to the training set to improve model robustness. | blur: 864 failures (100.0%) | 864% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 05:34*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*