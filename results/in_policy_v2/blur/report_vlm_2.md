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
| 1 | `146332f8b5208718d75295298a71b145164b2d08.png` | ⭕ typical · d=0.411 | frog | ship | `0.9607` |
| 2 | `3da25afd599d6536beb6a88b928ee89ed4c11983.png` | ⭕ typical · d=0.607 | frog | ship | `0.9232` |
| 3 | `1a059b9fff3d3e679143762ba442041ad6e1a6b6.png` | ⭕ typical · d=1.145 | horse | ship | `0.9070` |
| 4 | `5ab9586251932f45b5ff0a4b918d724c71c7e238.png` | ⚠️ outlier · d=17.199 | dog | ship | `0.9052` |
| 5 | `5aae0988da1787400697a95e3ab2ffcfa8f56a3a.png` | ⚠️ outlier · d=17.064 | dog | ship | `0.8946` |
| 6 | `569d479c873c118a6a93f5b19e76fd4cc0e9c167.png` | ⚠️ outlier · d=16.818 | truck | ship | `0.9441` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> - **Blur Degradation**: Visible. The entire image appears blurry, with no distinct features or edges that can be clearly identified. The details are lost, making it difficult to discern specific regions or structures within the image.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains large, diffuse color blobs. The green and white areas are distinguishable as blocks of color, but the finer details are not visible.
> - **Silhouette Outlines**: No clear silhouette outlines can be identified. The image lacks sharp edges or boundaries that would define shapes or objects.
> - **Spatial Layout**: The spatial layout of the image is not discernible due to the blurriness. It is challenging to determine the relative positions of different parts of the image.
> - **Dominant Hue**: The dominant hues are green and white, which appear as broad, undefined areas.
> 
> #### MOST DEGRADED:
> - **Overall Image**: The entire image has been most degraded. The blurriness affects every part of the image, making it impossible to identify specific regions or features.
> 
> In summary, the image is highly degraded, with no clear structures or details preserved. The blurriness is uniform across the entire image, obscuring the finer details and making it impossible to identify any specific regions or features.
> 
> Image 2 (typical):
> ### Image 2: Blur Tagged Image
> 
> **ARTIFACTS:**
> - Blurring is visibly present throughout the image, affecting the entire scene. The details are not distinguishable, and the image lacks sharpness.
> 
> **SURVIVING STRUCTURE:**
> - No discernible color blobs or silhouette outlines can be identified due to the severe blurring. The spatial layout and dominant hues are also lost, as the image appears uniformly blurred.
> 
> **MOST DEGRADED:**
> - The entire image is most degraded. There are no specific regions where the blurring is less pronounced than others. The blurring affects all parts of the image equally, making it impossible to identify any surviving structure or features.
> 
> Image 3 (typical):
> ### Image 3: Blur Tagged Image
> 
> #### ARTIFACTS:
> Blur degradation is visible in this image. The entire scene is out of focus, making it difficult to discern specific details or features. The image appears to be a photograph of an outdoor setting, possibly a beach or a park, with some structures and vegetation in the background. The blur affects the entire image uniformly, without any specific region standing out more than others.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure includes the general layout of the scene. The shapes and silhouettes of the vegetation and structures are still recognizable, even though the details are not sharp. The color blobs, such as the green of the trees and the blue of the sky, are still distinguishable. The spatial layout, including the arrangement of the trees and the distant structures, is somewhat preserved, though the clarity is significantly reduced.
> 
> #### MOST DEGRADED:
> The most degraded feature is the overall image clarity. The entire image is uniformly blurred, making it impossible to identify specific objects or details. The blur affects the color and texture of the image, reducing the visual information that can be extracted from it.
> 
> In summary, the image is heavily blurred, with no specific region standing out more than others. The surviving structure includes recognizable shapes and color blobs, but the details are lost due to the blurring.
> 
> Image 4 (outlier):
> ### Image 4: Blur
> 
> #### ARTIFACTS:
> - The image is visibly blurry, which is consistent with the tag "blur."
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure appears to be the color blobs, which are brownish in color.
> - The spatial layout is somewhat discernible, with a larger shape in the foreground and a smaller shape in the background.
> - There is a dominant hue that is brownish, which is present throughout the image.
> 
> #### MOST DEGRADED:
> - The most degraded region is the entire image, as the blurriness affects the entire area. The edges, center, and background are equally affected by the blur degradation.
> 
> In summary, the image is blurry, and the surviving structure includes color blobs and a spatial layout. The entire image is equally affected by the blur degradation.
> 
> Image 5 (outlier):
> ### Image 5: Blur
> 
> #### ARTIFACTS:
> Blur degradation is visible. The image appears to be out of focus, with no clear definition of the individual pixels or any specific patterns. The overall appearance is a soft, hazy effect without any sharp edges or distinct features.
> 
> #### SURVIVING STRUCTURE:
> No clear color blobs, silhouette outlines, or spatial layout can be discerned. The entire image is uniformly blurry, indicating that the original structure or content is not preserved.
> 
> #### MOST DEGRADED:
> The entire image has been most degraded due to the lack of any discernible features or structure. The blurriness affects every part of the image, including the top-left, center, and edges.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (cluster dist = 16.818)
> 
> #### ARTIFACTS:
> The image appears to be intentionally blurred. The blur degradation is evident across the entire image, affecting the clarity and detail of the visual content. The red and blue color blocks are less distinct, and the overall sharpness is reduced.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The red and blue color blocks are still distinguishable, although their edges are less sharp.
> - **Silhouette outlines**: The outlines of the color blocks are somewhat recognizable, but they are not as crisp as they would be in a non-blurred image.
> - **Spatial layout**: The arrangement of the red and blue color blocks is still apparent, although the spatial relationships are less defined due to the blurring.
> - **Dominant hue**: The dominant hues (red and blue) are still present, but the contrast and definition of the hues are diminished.
> 
> #### MOST DEGRADED:
> - **Most degraded region**: The entire image, as the blurring affects every part of it.
> - **Feature most destroyed**: The fine details and edges of the color blocks are the most destroyed. The blur makes it difficult to discern the specific shapes and boundaries of the color blocks.

#### 🔧 Verification Tool Results

> • Blur accounts for 100.0% of all failures (864 images). Most commonly misclassified: garbage truck(114), tench(102), French horn(101). Most common wrong predictions: golf ball(844), church(11), English springer(5). Avg distortion classifier confidence: 0.9036.
> • 98% of blur images already failed in the first epoch; 2% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: garbage truck→golf ball (112 cases), tench→golf ball (102 cases), French horn→golf ball (98 cases)
> • SUPPORTED: blur is a cause of these failures. the tagger found blur in 100.0% of all failures (864 of 864); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Blur

**⭕↔⚠️  Typical vs Outlier**

> The typical images show a consistent pattern of blurriness affecting the entire scene uniformly, while the outlier image shows more defined color blocks and a hint of spatial layout, but still suffers from blurriness.

**❌ What Misled the Model**

> The blurriness in all images makes it difficult to distinguish the finer details and structures, which are crucial for classifying the images. The surviving structure, such as color blobs and spatial layout, is not enough to correctly identify the true class.

**📊 Confidence Assessment**

> The blurriness is evident and affects the entire image uniformly, making it challenging to discern specific regions or features. The distortion confidence values provided (0.9607, 0.9232, 0.9070, 0.9052, 0.8946, 0.9441) suggest a high level of confidence in the misclassification due to the severity and uniformity of the blurriness.

**🎯 Hypothesis (stated cause, not causally tested)**

> The uniform blurriness across the entire image obscures the fine details and structures necessary for correct classification, leading to misclassification.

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
| **blur** | The uniform blurriness across the entire image obscures the fine details and structures necessary for correct classification, leading to misclassification. |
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
| 🟢 LOW | **Retrain on Blurred Data** | Train the model on a mix of original and blurred images to improve generalization. | blur: 864 failures (100.0%) | 864% | `-` |
| 🟢 LOW | **Add Blur Augmentation to Validation** | Apply blur augmentation to the validation set to ensure the model generalizes well. | blur: 864 failures (100.0%) | 864% | `-` |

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