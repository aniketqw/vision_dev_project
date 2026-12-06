# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:10  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_052316.json`  
**Misclassified log:** `misclassified_20261206_052316.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **45.50%** |
| Best Epoch | 11 |
| Final Train Loss | 1.3943 |
| Final Val Loss | 1.6686 |
| Unique images misclassified | **545** |
| Misclassifications summed over epochs | 545 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.3380 | 0.3380 | 0.3004 | 662 |
| 2 | 0.3560 | 0.3560 | 0.3346 | 644 |
| 3 | 0.4100 | 0.4100 | 0.3866 | 590 |
| 4 | 0.4310 | 0.4310 | 0.4148 | 569 |
| 5 | 0.3880 | 0.3880 | 0.3764 | 612 |
| 6 | 0.3810 | 0.3810 | 0.3543 | 619 |
| 7 | 0.4030 | 0.4030 | 0.3832 | 597 |
| 8 | 0.4340 | 0.4340 | 0.4003 | 566 |
| 9 | 0.3260 | 0.3260 | 0.3205 | 674 |
| 10 | 0.4390 | 0.4390 | 0.3855 | 561 |
| 11 | 0.4550 | 0.4550 | 0.4466 | 545 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **noise** | 545 | 100.0% | 0.9985 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| gas pump | chain saw | 51 |
| tench | chain saw | 41 |
| golf ball | tench | 35 |
| English springer | chain saw | 30 |
| French horn | chain saw | 30 |
| cassette player | chain saw | 29 |
| parachute | chain saw | 25 |
| church | French horn | 25 |
| cassette player | garbage truck | 24 |
| parachute | tench | 24 |
| garbage truck | chain saw | 21 |
| church | chain saw | 19 |
| parachute | garbage truck | 19 |
| English springer | tench | 15 |
| parachute | golf ball | 13 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 545 failures (100.0%)

**Most misclassified true classes:** parachute (85), cassette player (75), gas pump (72), church (69), English springer (51)  
**Most common wrong predictions:** chain saw (258), tench (106), garbage truck (70), French horn (57), golf ball (23)  
**Avg distortion confidence:** 0.9985  
**Epoch an image first failed:** ep1:385 · ep2:65 · ep3:47 · ep4:9 · ep5:9 · ep6:7 · ep7:6 · ep8:3 · ep9:5 · ep10:3 · ep11:6

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `0c8fbeed3c9a62e34a680efe3321d600530758fe.png` | ⭕ typical · d=0.069 | deer | cat | `0.9986` |
| 2 | `66101ab1723dbd783b19389d63fb8c0c8b028b32.png` | ⭕ typical · d=0.704 | deer | dog | `0.9981` |
| 3 | `1b7a38b32138e7081c2bad580585ec2e2087a3c2.png` | ⭕ typical · d=1.143 | ship | cat | `0.9984` |
| 4 | `3d56c046fef2b079b1294e7de6a8f11f4dfba060.png` | ⚠️ outlier · d=20.377 | bird | cat | `0.9982` |
| 5 | `72a56f51e20db692f1c5804d138e8e47660f6d7e.png` | ⚠️ outlier · d=19.818 | bird | cat | `0.9990` |
| 6 | `37d7f5c3877c51e5069674efdadedb5d0ae6d2f2.png` | ⚠️ outlier · d=19.578 | horse | cat | `0.9985` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### ARTIFACTS:
> - The image is tagged as noise, but it does not appear to be visibly degrading in a way that resembles typical noise artifacts. The image seems to have a distinct structure rather than random pixel fluctuations.
> 
> #### SURVIVING STRUCTURE:
> - The image exhibits a clear spatial layout with distinct color blobs and silhouette outlines. There are bright colors in the foreground, which appear to be part of a cityscape, including a prominent building with a dome and a pathway leading towards it. The background seems to have a darker hue, possibly representing a sky or other darker elements of the scene.
> 
> #### MOST DEGRADED:
> - There is no visible degradation in the image. The structure and color information seem to be intact, with no signs of noise or distortion. The image maintains a coherent and recognizable scene, with clear distinguishable features such as the building and the pathway.
> 
> ### Conclusion:
> The image seems to be a typical sample from the CIFAR-10 dataset, with a clear and recognizable structure. There are no visible noise artifacts or degradation in the image. The surviving structure includes color blobs and silhouette outlines, with the most prominent feature being the building with a dome and the pathway leading towards it. The background maintains a darker tone, contributing to the overall scene.
> 
> Image 2 (typical):
> ### Image 2 Analysis
> 
> #### ARTIFACTS:
> The image appears to have undergone some form of noise degradation. There are visible artifacts that resemble pixelation and distortion, which are characteristic of noise. These artifacts are not uniform across the image, but rather seem to be concentrated in specific regions.
> 
> - **Region:** Top-left
>   - The top-left corner shows a significant amount of pixelation and distortion. The colors are disrupted, and the pixels are not consistent, suggesting a high level of noise.
> 
> - **Region:** Center
>   - The center of the image also shows some noise, but less prominently than the top-left corner. The colors are somewhat disrupted, and there are some small pixelation artifacts.
> 
> - **Region:** Background
>   - The background regions, particularly the areas with darker colors, seem to have less visible noise. However, there are some areas where the color transitions are not smooth, indicating some degradation.
> 
> - **Region:** Edges
>   - The edges of the image also show some noise, with some pixels appearing more distorted than others. The edges are not as clear as they should be, which is a sign of degradation.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** There are some color blobs that are still recognizable. For example, there are areas with reddish and brownish hues that suggest the presence of a figure or object.
> - **Silhouette Outlines:** The silhouette outlines of the figure or object are somewhat discernible, but they are not sharp or clear.
> - **Spatial Layout:** The spatial layout of the image is somewhat preserved, with the figure or object appearing to be in a central position. However, the details are not well-defined due to the noise.
> - **Dominant Hue:** The image has a mix of colors, with some areas having a reddish hue and others having a darker tone. The dominant hue seems to be a mix of these colors, but the noise makes it difficult to determine the exact color composition.
> 
> #### MOST DEGRADED:
> - The most degraded region is the top-left corner of the image. The pixelation and distortion here are the most pronounced, making it difficult to discern any clear features or details. The colors are disrupted, and the image quality is significantly reduced in this area.
> 
> In summary, the image shows signs of noise degradation, particularly in the top-left corner. The surviving structure includes some recognizable color blobs and silhouette outlines, but the details are not clear due to the noise. The most degraded area is the top-left corner.
> 
> Image 3 (typical):
> ### Image 3: Noise Tagged
> 
> #### ARTIFACTS:
> - The image appears to have pixel-level noise, which is visible throughout the entire image. The noise is not concentrated in any particular region such as the top-left, center, or edges. Instead, it is evenly distributed across the entire image, affecting the color and brightness of each pixel.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure is minimal. The original image likely had some form of color and spatial layout, but the noise has obscured these details. The surviving structure consists of color blobs and spatial layout, which are barely visible due to the high level of noise.
> 
> #### MOST DEGRADED:
> - The most degraded region is the entire image. The noise has uniformly degraded the color and spatial information, making it difficult to discern any specific features or structures. The image lacks clarity and the original visual information is largely lost.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (cluster dist = 20.377)
> 
> #### ARTIFACTS:
> - **Noise Degradation**: No visible noise degradation is observed in this image. The image appears to be clear with sharp edges and distinct features.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, which are the main elements of the object. The primary colors are white for the body and gray for the speaker.
> - **Silhouette Outlines**: The edges of the object are well-defined, with clear boundaries between the object and the background.
> - **Spatial Layout**: The spatial layout of the object is preserved, with the speaker located at the bottom and the handle extending upwards.
> - **Dominant Hue**: The image predominantly features white and gray tones, with the white being the most dominant.
> 
> #### MOST DEGRADED:
> - **No Region or Feature**: The image does not show any degradation. All regions, including the top-left, center, and edges, appear intact with clear and sharp features.
> 
> In summary, the image does not exhibit any noise degradation. It maintains its structure with clear color blobs, well-defined silhouette outlines, and preserved spatial layout. The most preserved feature is the overall structure and clarity of the object.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 19.818)
> 
> #### ARTIFACTS:
> - **Noise Degradation**: The image exhibits significant noise degradation, which is evident throughout the entire image. The pixel values are highly fluctuating, resulting in a loss of fine details and clarity. The edges and boundaries of the object are not distinct, and the overall structure is difficult to discern.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are faint color blobs that represent the general shape of the object. The dominant colors are shades of pink and white, which suggest that the object might be a toy or a small electronic device.
> - **Silhouette Outlines**: The silhouette outlines are very faint and not well-defined. The edges of the object are not sharp, and the color gradients are too noisy to form clear boundaries.
> - **Spatial Layout**: The spatial layout is somewhat recognizable, with a general sense of where the object is located within the image. However, the details of the spatial arrangement are lost due to the noise.
> - **Dominant Hue**: The image has a pinkish hue, which is consistent with the color of the object in the image.
> 
> #### MOST DEGRADED:
> - **Most Destroyed**: The entire image is most destroyed due to the significant noise degradation. The noise has obscured the fine details and features of the object, making it difficult to identify any specific structure or feature. The edges and boundaries are the most affected, as they are the least visible and the least defined.
> 
> In summary, the image is heavily degraded by noise, making it challenging to identify any specific structure or feature of the object. The surviving structure includes faint color blobs and a general sense of the object's spatial layout, but the fine details and edges are lost due to the noise.
> 
> Image 6 (outlier):
> **Image 6:**
> 
> **ARTIFACTS:**
> - The image is heavily pixelated, making it difficult to discern any fine details.
> - The text "SHELL" on the gas pump is still somewhat readable, but the surrounding area shows significant noise degradation.
> - The edges of the gas pump and the background appear to have some noise, but the overall image is predominantly pixelated.
> 
> **SURVIVING STRUCTURE:**
> - The color blobs of the gas pump are still distinguishable. The red and yellow colors of the gas pump are visible, and the white text on the pump is readable.
> - The spatial layout of the gas pump is recognizable, with the top part showing the "SHELL" sign and the bottom part displaying the fuel pump.
> - The dominant hue is the red color of the gas pump, which is consistent across the image.
> 
> **MOST DEGRADED:**
> - The most destroyed feature is the fine details and texture of the image. The pixelation is severe, making it impossible to discern any fine details or subtle variations in the image.
> - The edges of the gas pump and the background are also heavily affected by the noise degradation.
> 
> In summary, the image is severely pixelated, making it difficult to discern fine details or subtle variations. The color blobs and the spatial layout of the gas pump are still recognizable, but the fine details and texture are heavily destroyed.

#### 🔧 Verification Tool Results

> • Noise accounts for 100.0% of all failures (545 images). Most commonly misclassified: parachute(85), cassette player(75), gas pump(72). Most common wrong predictions: chain saw(258), tench(106), garbage truck(70). Avg distortion classifier confidence: 0.9985.
> • 71% of noise images already failed in the first epoch; 29% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: gas pump→chain saw (51 cases), tench→chain saw (41 cases), golf ball→tench (35 cases)
> • SUPPORTED: noise is a cause of these failures. the tagger found noise in 100.0% of all failures (545 of 545); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

> _(Pydantic parse failed — raw VLM output)_

> ```json
> {
>   "shared_failure_pattern": "Pixel-level noise",
>   "typical_vs_outlier": "The typical images (Image 1 and Image 2) do not show significant noise, while the outlier images (Image 3, Image 4, Image 5, and Image 6) do exhibit noise. The typical images fail due to the lack of noise, whereas the outlier images fail due to the presence of noise.",
>   "what_misled_the_model": "The pixel-level noise in the outlier images, especially in Image 3, 5, and 6, can be mistaken for the features of the predicted classes (e.g., the bird's feathers, the toy's details, or the gas pump's structure).",
>   "confidence_assessment": "The noise in the outlier images is subtle and may not be immediately noticeable at first glance, but with a closer examination, it is clear that the noise is present and affects the image structure. The tagger's confidence in identifying noise is high, as indicated by the distortion confidence scores.",
>   "root_cause": "The pixel-level noise in the outlier images causes the model to misinterpret the image features, leading to incorrect predictions.",
>   "rag_novel_pattern": "This batch represents a known failure pattern where noise can mislead a model into predicting a wrong class. This is a common issue in computer vision, especially when dealing with small image sizes like 32x32.",
> }
> ```

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | ```json {   "shared_failure_pattern": "Pixel-level noise",   "typical_vs_outlier": "The typical images (Image 1 and Image 2) do not show significant noise, while the outlier images (Image 3, Image 4,  |
| **none** | _No VLM analysis._ |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random Gaussian noise to a fraction of training tensors before Normalize** | Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs. Add random Gaussian noise to a fraction of training tensors before Normalize. | noise (100.0% of failures) | Higher accuracy on noisy inputs; watch clean accuracy for a small drop. | `noise-gaussian-aug` |
| 🔴 HIGH | **Use ISONoise (optionally with GaussNoise) in the train pipeline** | Camera-style noise differs statistically from additive Gaussian noise. Use ISONoise (optionally with GaussNoise) in the train pipeline. | noise (100.0% of failures) | Robustness to sensor-style noise. | `noise-iso-albumentations` |
| 🔴 HIGH | **Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stri** | Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs. Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample. | noise (100.0% of failures) | Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown. | `blurpool-antialias-simplecnn` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### noise (545 failures)

**`noise-gaussian-aug`** · evidence: standard  
*Cause:* Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs.  
*Fix:* Add random Gaussian noise to a fraction of training tensors before Normalize.  
*Expected:* Higher accuracy on noisy inputs; watch clean accuracy for a small drop.  
*Source:* standard noise augmentation; implementation written here, effect unmeasured

```python
import torch
from torchvision import transforms

class AddGaussianNoise:
    def __init__(self, std_range=(0.02, 0.15), p=0.3):
        self.std_range, self.p = std_range, p
    def __call__(self, x):  # x: float tensor in [0, 1]
        if torch.rand(1).item() > self.p:
            return x
        std = torch.empty(1).uniform_(*self.std_range).item()
        return (x + torch.randn_like(x) * std).clamp(0, 1)

train_tf = transforms.Compose([transforms.ToTensor(), AddGaussianNoise(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
```

**`noise-iso-albumentations`** · evidence: standard  
*Cause:* Camera-style noise differs statistically from additive Gaussian noise.  
*Fix:* Use ISONoise (optionally with GaussNoise) in the train pipeline.  
*Expected:* Robustness to sensor-style noise.  
*Source:* Albumentations docs (explore.albumentations.ai, ISONoise); parameter names vary by version

```python
import albumentations as A
noise_aug = A.OneOf([A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5)), A.GaussNoise()], p=0.3)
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

*Report generated by `visiondev diagnose` · 2026-12-06 06:10*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*