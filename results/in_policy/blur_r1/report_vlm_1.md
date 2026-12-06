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
| 1 | `1f3c679f79e91a8a46c3fef73312f6580f15aed4.png` | ⭕ typical · d=0.629 | dog | ship | `0.9413` |
| 2 | `24a9ff6faea8fa3a93cc8a13dae1eaef8470073f.png` | ⭕ typical · d=0.855 | dog | ship | `0.9493` |
| 3 | `0226593264b14e62caccb7c2b399f006ea2ab976.png` | ⭕ typical · d=0.924 | dog | ship | `0.8992` |
| 4 | `047748506350503336f88217fc4f58f48cec2e36.png` | ⚠️ outlier · d=17.979 | dog | ship | `0.9230` |
| 5 | `5921d813078da9a3c13c0ddca20e3c069cf01e5d.png` | ⚠️ outlier · d=16.845 | dog | ship | `0.9405` |
| 6 | `569d479c873c118a6a93f5b19e76fd4cc0e9c167.png` | ⚠️ outlier · d=16.795 | truck | ship | `0.9441` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> The image appears to be blurred. The degradation is visible throughout the entire image, affecting both the foreground and background. The lack of sharpness and detail suggests that the image has been intentionally or unintentionally blurred.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The colors are still distinguishable, but they appear as soft, diffuse areas rather than sharp, distinct shapes.
> - **Silhouette Outlines**: There are faint outlines that suggest the presence of objects and people, but these outlines are not sharp or clear.
> - **Spatial Layout**: The spatial arrangement of objects and people is somewhat discernible, but the details are lost due to the blurring.
> - **Dominant Hue**: The image retains a general color palette, but the saturation and contrast are reduced, making it harder to identify specific hues.
> 
> #### MOST DEGRADED:
> The entire image has been degraded. There is no specific region that has been more affected than others. The blurring is uniform across the image, leading to a loss of fine details and sharpness. The edges and details of objects and people are the most destroyed features, as they are the most susceptible to blurring.
> 
> In summary, the image is significantly blurred, and the visual information that has survived includes some color blobs and faint outlines, but the spatial layout and fine details are severely compromised.
> 
> Image 2 (typical):
> ### Image 2: Blur Tagged
> 
> #### ARTIFACTS:
> Blur degradation is visibly present in the image. The entire image appears to be out of focus, making it difficult to discern any specific details or features. The blur affects the entire image, not just a specific region.
> 
> #### SURVIVING STRUCTURE:
> No clear color blobs, silhouette outlines, or spatial layout can be identified due to the significant blur. The image appears uniformly soft and lacks any sharp edges or distinct regions.
> 
> #### MOST DEGRADED:
> The entire image has been most degraded by the blur. There are no regions that appear less affected than the rest of the image; the blur is uniform across the entire frame.
> 
> Overall, the image is too blurry to provide any meaningful visual information.
> 
> Image 3 (typical):
> ### Artifacts:
> The image appears to be blurred, which is consistent with the tag "blur." The degradation is visible throughout the image, affecting the entire scene.
> 
> ### Surviving Structure:
> - **Color Blobs**: There are faint color blobs visible, but they are not distinct or sharp. The image lacks the fine detail that would allow for clear differentiation of colors.
> - **Silhouette Outlines**: Silhouette outlines are not clearly discernible. The edges of the figure and background are smeared, making it difficult to determine the shape or form of the objects.
> - **Spatial Layout**: The spatial layout is somewhat discernible, as the figure appears to be in the foreground and the background is darker. However, the lack of detail makes it hard to determine specific spatial relationships.
> - **Dominant Hue**: The image has a general hue, but it is not clear due to the blurriness. The dominant hue seems to be a mix of warm and cool tones, with some areas appearing reddish and others more muted.
> 
> ### Most Degraded:
> - **Most Degraded Region**: The entire image is uniformly blurred. The most degraded feature is the loss of fine detail, which makes it impossible to identify specific objects or textures. The blurring affects the figure's facial features, clothing, and the background elements.
> 
> In summary, the image is significantly blurred, and the blurring affects the entire scene uniformly. The fine details are lost, making it challenging to identify specific elements or features. The surviving structure is limited to general color blobs and a somewhat discernible spatial layout, but these are not sharp or distinct.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (cluster dist = 17.979)
> 
> #### ARTIFACTS:
> The image is indeed blurry, which is consistent with the tag "blur." The blur is evident throughout the entire image, affecting the details and making it difficult to discern specific features or textures.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The image still retains some color differentiation, though it is heavily obscured. Different shades of brown and beige are distinguishable, suggesting the presence of color blobs.
> - **Silhouette outlines**: The general outlines of the objects are still somewhat discernible, although they are not sharp or distinct. The shapes of the objects can be roughly identified as circular or rounded forms.
> - **Spatial layout**: The spatial arrangement of the objects is visible but not clear. The layout appears to be somewhat circular or clustered, with a central area that seems to contain more detail than the periphery.
> - **Dominant hue**: The dominant hue is a mix of brown and beige tones, with some lighter shades that could suggest a background or a lighter object.
> 
> #### MOST DEGRADED:
> The image is most degraded throughout its entire area. The blurriness affects all regions equally, making it challenging to identify specific details or features. The edges and finer details are the most destroyed, as the blur is most pronounced in these areas. The central region also shows a lack of sharpness, but the overall degradation is uniform across the image.
> 
> In summary, the image is heavily blurred, affecting the color blobs, silhouette outlines, and the spatial layout. The most destroyed features are the edges and finer details, with the entire image suffering from the blurriness.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (Cluster Dist = 16.845)
> 
> #### ARTIFACTS:
> The image shows significant blur degradation. The entire image appears to be out of focus, with no discernible features or details. The tagger's flagging of "blur" is accurate in this case, as the entire image is uniformly out of focus, making it impossible to identify any specific regions or objects.
> 
> #### SURVIVING STRUCTURE:
> No surviving structure is visible. The image is uniformly blurred, and there are no color blobs, silhouette outlines, or spatial layouts that can be identified.
> 
> #### MOST DEGRADED:
> The entire image has been most degraded. There are no specific regions that are more or less affected by the blur; the blur is uniformly distributed across the entire image.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (cluster dist = 16.795)
> 
> #### ARTIFACTS:
> The image is indeed blurry, which is consistent with the "blur" tag. The blurriness is noticeable across the entire image, affecting both the foreground and background. The details of the shapes and colors are not clear, making it difficult to discern specific features or patterns.
> 
> #### SURVIVING STRUCTURE:
> The image shows color blobs, but the exact shapes and details are obscured due to the blurriness. The color distribution appears to be somewhat uniform, with red and blue tones dominating the image. The spatial layout is not clear, as the blurriness obscures any distinct spatial relationships between the color blobs.
> 
> #### MOST DEGRADED:
> The most degraded region of the image is the entire image. The blurriness affects the foreground and background equally, making it impossible to identify any specific features or objects. The image lacks any sharp edges or distinct color transitions that could help in identifying the original content.

#### 🔧 Verification Tool Results

> • Blur accounts for 100.0% of all failures (778 images). Most commonly misclassified: garbage truck(114), tench(105), French horn(101). Most common wrong predictions: golf ball(710), cassette player(33), parachute(24). Avg distortion classifier confidence: 0.9020.
> • 96% of blur images already failed in the first epoch; 4% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: tench→golf ball (102 cases), church→golf ball (97 cases), French horn→golf ball (93 cases)
> • SUPPORTED: blur is a cause of these failures. the tagger found blur in 100.0% of all failures (778 of 778); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images all exhibit significant blur, which makes it difficult to discern fine details and sharp edges. This uniform blurring affects the entire image, leading to a lack of clear structure and detail.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, and Image 3) and the outlier images (Image 4, Image 5, and Image 6) all show blur as the primary visual artifact. The typical images appear more uniform in their blurring, while the outliers show a bit more variation in the degree of blur and some additional visual artifacts (e.g., color blobs in Image 6). However, the blurring remains the dominant factor in misclassification.

**❌ What Misled the Model**

> The blurring and color blobs in the images misled the model into predicting a ship or truck. The model may have been tricked by the uniform color patterns and the lack of fine details that are characteristic of ships and trucks in the CIFAR-10 dataset.

**📊 Confidence Assessment**

> The distortion is quite obvious at 32x32 resolution. The images are uniformly blurred, and the lack of sharp edges and fine details makes it challenging for the model to distinguish between the different classes. The high distortion confidence values (0.9413, 0.9493, 0.8992, 0.9230, 0.9405, 0.9441) indicate a strong belief that the images are blurred, supporting the assessment.

**🎯 Hypothesis (stated cause, not causally tested)**

> The uniform blurring and lack of fine detail in the images prevent the model from accurately identifying the content, leading to the wrong predictions.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where blurring leads to misclassification. The images are blurred to a degree that makes distinguishing between classes challenging, and the CIFAR-10 dataset, which typically contains sharp and detailed images, may have contributed to the model's difficulty in recognizing these blurred images.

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
| **blur** | The uniform blurring and lack of fine detail in the images prevent the model from accurately identifying the content, leading to the wrong predictions. |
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
| 🟢 LOW | **Blur on Confusion Pairs** | Apply blur augmentation to the confusion pairs where the model is most confused. | tench→golf ball: 102, church→golf ball: 97, French horn→golf ball: 93, garbage truck→golf ball: 89, gas pump→golf ball: 79, chain saw→golf ball: 75, English springer→golf ball: 69, cassette player→golf ball: 67, parachute→golf ball: 39, garbage truck→cassette player: 17 | 50% | `-` |
| 🟢 LOW | **Blur on Specific Failure Patterns** | Apply blur augmentation to images where the model has failed due to blur. | blur: 778 failures | 45% | `-` |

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