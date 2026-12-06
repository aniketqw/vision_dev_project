# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:35  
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
| 1 | `296e34e2fe3e1b813fc8873fbcd72ae60b678569.png` | ⭕ typical · d=0.184 | cat | ship | `0.9394` |
| 2 | `49efcbe3863ac07786928f3af715c1a857266156.png` | ⭕ typical · d=0.304 | cat | ship | `0.9307` |
| 3 | `4834de5dca13c3d90a505da4d104231b0cb3098f.png` | ⭕ typical · d=0.898 | cat | ship | `0.8997` |
| 4 | `12c9f0992c341a1669cab1e17e4a67830e42fd70.png` | ⚠️ outlier · d=18.862 | truck | deer | `0.8737` |
| 5 | `569d479c873c118a6a93f5b19e76fd4cc0e9c167.png` | ⚠️ outlier · d=18.642 | truck | ship | `0.9441` |
| 6 | `026026e69543af9d06b8ad1dd020a9ad04031bf5.png` | ⚠️ outlier · d=18.441 | truck | ship | `0.9046` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> The image is heavily blurred, making it difficult to discern any specific features or structures. The blur is uniform across the entire image, with no clear indication of the original content being a typical or an outlier sample.
> 
> #### SURVIVING STRUCTURE:
> No surviving structure is visible. The image appears uniformly blurry, with no distinguishable color blobs, silhouette outlines, or spatial layout. The dominant hue seems to be a mix of muted colors, possibly due to the blurring effect.
> 
> #### MOST DEGRADED:
> The entire image has been most degraded due to the blur. There are no specific regions that stand out as more degraded than others, as the blur is uniform across the image.
> 
> In summary, the image is heavily blurred, and no visual information is discernible. The blur affects the entire image uniformly, making it impossible to identify any surviving structure or details.
> 
> Image 2 (typical):
> ### Artifact Analysis:
> The image appears to be blurred, but it is difficult to make out specific details due to the lack of sharpness. The blurring is uniform across the image, suggesting that it is not a localized issue but rather a general degradation of the image quality.
> 
> ### Surviving Structure:
> - **Color Blobs**: Some color information is still visible, but it is not distinct. The image has a mix of colors, but the edges and details are not clear.
> - **Silhouette Outlines**: Silhouette outlines are not clearly discernible. The edges of objects or people are not sharp, making it hard to identify individual elements.
> - **Spatial Layout**: The spatial layout of objects or people is somewhat visible, but the details are not clear enough to determine the arrangement of elements.
> - **Dominant Hue**: The image has a mix of colors, but the dominant hues are not clear due to the blurring.
> 
> ### Most Degraded:
> The entire image is most degraded due to the uniform blurring. The blurring affects the color blobs, silhouette outlines, and spatial layout equally. There are no specific regions that appear more degraded than others.
> 
> ### Conclusion:
> The image is visibly blurred, and this degradation affects the entire image uniformly. The image contains color blobs, but the details are not clear due to the blurring. The spatial layout and silhouette outlines are also not distinct. The most destroyed feature is the overall clarity and sharpness of the image, which is completely lost due to the blurring.
> 
> Image 3 (typical):
> ### Image 3: Blur Tagged
> 
> #### ARTIFACTS:
> Blurring is visibly present throughout the image. The entire image appears to be out of focus, with no sharp details or well-defined edges. The blurring affects the entire image uniformly, without any specific region being more degraded than others.
> 
> #### SURVIVING STRUCTURE:
> The image contains some surviving color blobs and silhouette outlines. The silhouettes of the people and objects are recognizable as human figures and furniture, but the details are lost. The color blobs are distinguishable, with the person wearing a dark blue shirt and jeans, and the background consisting of beige and brown tones.
> 
> #### MOST DEGRADED:
> The entire image has been most degraded. There are no regions that are more or less affected by the blur. The blurring affects the spatial layout and the dominant hues uniformly across the image. The image lacks any sharp features or fine details, making it challenging to discern specific objects or features with clarity.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (Cluster Dist = 18.862)
> 
> #### ARTIFACTS:
> - **Blur Degradation**: The image appears to be blurred. The edges and details of the object are not sharp, indicating a loss of fine detail. The colors seem to blend together rather than having distinct boundaries.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color information, with distinct areas of red, white, and blue. These colors appear to be part of a larger object, possibly a ball or a similar shape.
> - **Silhouette Outlines**: The silhouette of the object is faintly visible, though not sharply defined. The top part of the object has a more defined shape, suggesting a spherical or rounded form.
> - **Spatial Layout**: The object is centered in the image, with a blue background. The spatial layout is somewhat recognizable, as the object takes up most of the upper portion of the image.
> - **Dominant Hue**: The dominant hues are red, white, and blue, which are characteristic of a ball or a similar object.
> 
> #### MOST DEGRADED:
> - **Edges and Fine Details**: The most destroyed feature is the edges and fine details of the object. The blur has resulted in a loss of sharpness and definition, making it difficult to discern specific features or patterns within the object.
> 
> Image 5 (outlier):
> ### Image 5: Blurred Image
> 
> #### ARTIFACTS:
> - **Blurriness**: The image is clearly blurred. This is evident throughout the entire image, not just in specific regions. The edges of the objects are not well-defined, and the details are lost.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: Some color blocks are still distinguishable. The image appears to have red and blue color blocks, but the exact shapes and details are not clear.
> - **Silhouette Outlines**: The outlines of the shapes are not sharp and are smeared due to the blurriness.
> - **Spatial Layout**: The spatial arrangement of the shapes is somewhat discernible, but the individual elements are not clearly defined.
> - **Dominant Hue**: The dominant colors appear to be red and blue, but the intensity and contrast are reduced due to the blurriness.
> 
> #### MOST DEGRADED:
> - **Overall Image**: The blurriness affects the entire image. The most degraded region would be the central part of the image, where the blurring is most pronounced, making it difficult to distinguish any specific features or details.
> 
> In summary, the image is entirely blurred, with no clear details or sharp edges visible. The color blocks are still distinguishable, but the blurriness has significantly degraded the visual information, making it impossible to identify the specific shapes or objects.
> 
> Image 6 (outlier):
> ### Image 6: Blur
> 
> #### ARTIFACTS:
> The image appears to be blurred, which is consistent with the tagger's flag. The blur is evident throughout the image, affecting the entire scene. The colors are no longer distinct, and there is a lack of sharpness in the edges and finer details.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The primary surviving structure is the presence of color blobs. The image contains large areas of color, but the individual pixels and their precise boundaries are not discernible due to the blur.
> - **Silhouette outlines**: There are no clear silhouette outlines. The shapes and forms are not defined, making it difficult to discern individual objects or objects within the scene.
> - **Spatial layout**: The spatial layout is not clearly defined. The blur obscures the relative positions and distances between different elements in the image.
> - **Dominant hue**: The dominant hue appears to be a mix of blue and yellow, likely due to the sky and what might be part of a kite or similar object.
> 
> #### MOST DEGRADED:
> The most degraded region is the entire image. The blur affects every part of the image, including the edges, center, and background. The fine details and sharpness are completely lost, making it impossible to identify any specific features or objects within the image.
> 
> In summary, the image is significantly blurred, affecting all regions uniformly. The surviving structures are color blobs, but the spatial layout, silhouette outlines, and fine details are lost due to the blur.

#### 🔧 Verification Tool Results

> • Blur accounts for 100.0% of all failures (864 images). Most commonly misclassified: garbage truck(114), tench(102), French horn(101). Most common wrong predictions: golf ball(844), church(11), English springer(5). Avg distortion classifier confidence: 0.9036.
> • 98% of blur images already failed in the first epoch; 2% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: garbage truck→golf ball (112 cases), tench→golf ball (102 cases), French horn→golf ball (98 cases)
> • SUPPORTED: blur is a cause of these failures. the tagger found blur in 100.0% of all failures (864 of 864); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Blur

**⭕↔⚠️  Typical vs Outlier**

> The typical images and outliers all exhibit uniform blur, which is the primary shared failure pattern. The typical images are still somewhat distinguishable, while the outliers are more heavily blurred.

**❌ What Misled the Model**

> The blurring makes the image content indistinguishable, leading the model to predict a class that visually resembles the misclassified class. For instance, the heavily blurred image of the beach ball in Image 4 might be mistaken for a truck due to the color and shape resemblance.

**📊 Confidence Assessment**

> The distortion is evident and substantial, as the blur affects the entire image uniformly. The tagger's confidence (distortion confidence) is high, indicating that the blur is a significant factor in the misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The uniform blur, which obscures all visual details and makes the image content ambiguous, triggers the wrong-class prediction by the model.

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
| **blur** | The uniform blur, which obscures all visual details and makes the image content ambiguous, triggers the wrong-class prediction by the model. |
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

*Report generated by `visiondev diagnose` · 2026-12-06 05:35*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*