# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:26  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_050848.json`  
**Misclassified log:** `misclassified_20261206_050848.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **43.60%** |
| Best Epoch | 8 |
| Final Train Loss | 0.5484 |
| Final Val Loss | 3.4486 |
| Unique images misclassified | **617** |
| Misclassifications summed over epochs | 617 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.3230 | 0.3230 | 0.2819 | 677 |
| 2 | 0.2790 | 0.2790 | 0.2341 | 721 |
| 3 | 0.2990 | 0.2990 | 0.2590 | 701 |
| 4 | 0.3610 | 0.3610 | 0.3036 | 639 |
| 5 | 0.3880 | 0.3880 | 0.3325 | 612 |
| 6 | 0.3840 | 0.3840 | 0.3164 | 616 |
| 7 | 0.3630 | 0.3630 | 0.3261 | 637 |
| 8 | 0.4360 | 0.4360 | 0.3892 | 564 |
| 9 | 0.4050 | 0.4050 | 0.3407 | 595 |
| 10 | 0.3600 | 0.3600 | 0.3187 | 640 |
| 11 | 0.3830 | 0.3830 | 0.3389 | 617 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **noise** | 617 | 100.0% | 0.9985 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| golf ball | tench | 59 |
| chain saw | tench | 49 |
| English springer | tench | 43 |
| garbage truck | tench | 39 |
| gas pump | church | 38 |
| parachute | tench | 36 |
| French horn | tench | 36 |
| cassette player | garbage truck | 34 |
| parachute | church | 31 |
| cassette player | tench | 29 |
| garbage truck | church | 26 |
| parachute | golf ball | 26 |
| French horn | church | 24 |
| golf ball | church | 15 |
| cassette player | chain saw | 13 |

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

### 4.4  Noise — 617 failures (100.0%)

**Most misclassified true classes:** parachute (101), cassette player (95), golf ball (78), French horn (75), garbage truck (71)  
**Most common wrong predictions:** tench (308), church (164), chain saw (47), garbage truck (44), golf ball (30)  
**Avg distortion confidence:** 0.9985  
**Epoch an image first failed:** ep1:487 · ep2:77 · ep3:24 · ep4:4 · ep5:6 · ep6:2 · ep7:8 · ep9:2 · ep10:2 · ep11:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `2c9d73fcef3bc17bb377795d7931cde9c4e103de.png` | ⭕ typical · d=0.619 | cat | airplane | `0.9989` |
| 2 | `6ef80a1d2bcbfcc8b8c85f56c2cc50ed8479c9dc.png` | ⭕ typical · d=1.323 | cat | deer | `0.9988` |
| 3 | `01d34f158838e39baf5d2830ba2408d592d46e5c.png` | ⭕ typical · d=1.554 | ship | deer | `0.9985` |
| 4 | `652dc0d40b9913e2507f056c1a9a2fb16d560b0c.png` | ⚠️ outlier · d=18.577 | dog | deer | `0.9986` |
| 5 | `2e19f79934e6a7a254c052d7b6af817ec149cffc.png` | ⚠️ outlier · d=18.469 | dog | airplane | `0.9988` |
| 6 | `291fa1cc01436865f51621301ce5be82d47302e6.png` | ⚠️ outlier · d=18.291 | dog | deer | `0.9988` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### ARTIFACTS:
> The image appears to have a significant amount of noise. The noise is visible throughout the image, particularly in the center and edges. The color patterns are disrupted, with no clear, coherent regions or structures. The noise seems to be random and does not follow any specific pattern.
> 
> #### SURVIVING STRUCTURE:
> No clear color blobs, silhouette outlines, or spatial layout are visible. The dominant hue is indistinct due to the high level of noise. The image lacks any discernible features that could be used to identify the original content.
> 
> #### MOST DEGRADED:
> The most degraded region is the entire image. The noise is present across all areas, including the center, edges, and background. The image does not have any surviving structure or coherent features. The noise has completely obscured any potential original content, making it impossible to determine what the image originally represented.
> 
> Image 2 (typical):
> ### Image 2 Analysis
> 
> #### ARTIFACTS:
> Noise degradation is visible in the image. The noise appears as random, white speckles scattered across the image, particularly noticeable in the background and edges. The speckles are more pronounced in the top-left and center regions of the image.
> 
> #### SURVIVING STRUCTURE:
> Despite the noise, some structural elements are still discernible. The silhouette outlines of the ladder and trees are partially visible, although the details are obscured by the noise. The spatial layout of the scene is recognizable, with the ladder positioned in the foreground and trees in the background. The dominant hues of green and brown are still apparent, but the noise makes it difficult to distinguish finer details.
> 
> #### MOST DEGRADED:
> The most degraded region is the background and edges. The edges of the ladder and the trees are particularly affected by the noise, making it hard to distinguish the fine details and textures. The top-left region is also heavily impacted by the noise, which obscures the finer details of the scene.
> 
> Image 3 (typical):
> ### Image 3 Analysis
> 
> #### ARTIFACTS:
> - **Noise Degradation:** Noise degradation is visible. The image shows distortions and artifacts, particularly in the center and edges. The pixel values appear inconsistent, with abrupt changes in brightness and color.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** There are some color blobs visible, but they are distorted and not easily identifiable as a specific object or scene. The green and white areas suggest the presence of grass and possibly a sign or object, but the noise makes it difficult to discern clear structures.
> - **Silhouette Outlines:** Silhouette outlines are not clearly defined due to the noise. The edges of the objects are not sharp, and the overall image lacks distinct shapes.
> - **Spatial Layout:** The spatial layout is somewhat discernible, with darker areas in the bottom right and lighter areas in the top left. However, the noise obscures the finer details of the layout.
> - **Dominant Hue:** The image has a mix of green and white hues, which could indicate a natural scene with grass and possibly a sign or object with white text.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region:** The center and edges of the image are the most degraded. The noise is most pronounced in these areas, causing significant distortion and loss of detail. The top-left and bottom-right corners also show signs of degradation but are less severe.
> 
> ### Summary:
> The image appears to have been flagged as noise due to the visible distortions and artifacts, particularly in the center and edges. The surviving structure includes some color blobs and a spatial layout, but these are heavily distorted. The most degraded regions are the center and edges, where the noise is most pronounced. The image lacks clear silhouette outlines and dominant hues, making it difficult to identify specific features or objects.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (Cluster Dist = 18.577)
> 
> #### Artifacts:
> - **Noise Degradation**: The image appears to have significant noise degradation. The pixel values are inconsistent and do not form coherent structures, which is characteristic of noise.
> 
> #### Surviving Structure:
> - **Color Blobs**: There are faint indications of color blobs, particularly in the center and bottom regions. These blobs are not uniform and appear as small, scattered patches of color.
> - **Silhouette Outlines**: Silhouette outlines are barely visible. The edges of the objects within the image are not distinct, and the overall structure lacks clear boundaries.
> - **Spatial Layout**: The spatial layout of the image is difficult to discern due to the noise. The arrangement of elements within the image is not clear, and there are no distinct regions that can be identified as foreground or background.
> - **Dominant Hue**: There is no dominant hue in the image. Instead, it is a mix of light and dark pixels, which is typical of noise.
> 
> #### Most Degraded:
> - **Entire Image**: The entire image is most destroyed by the noise. The noise is pervasive, affecting every pixel in the image. The structure and color information are severely compromised, making it impossible to identify any coherent features or objects.
> 
> Image 5 (outlier):
> ### Analysis of Image 5
> 
> #### ARTIFACTS:
> The image appears to be heavily pixelated, which is consistent with noise degradation. There is a significant loss of detail, making it difficult to discern any specific features or structures. The entire image looks like a collection of random, small, dark and light pixels, without any clear shapes or patterns.
> 
> #### SURVIVING STRUCTURE:
> No clear surviving structure or color blobs can be identified. The image is predominantly composed of small, randomly distributed pixels, with no apparent silhouette outlines or spatial layout. The dominant hue seems to be a mix of dark and light pixels, but no dominant color or pattern is discernible.
> 
> #### MOST DEGRADED:
> The entire image is most degraded. The pixelation is so severe that no specific regions can be identified as more affected than others. The image lacks any coherent structure or recognizable features, making it impossible to determine which parts are more or less destroyed.
> 
> ### Summary:
> The image is heavily pixelated, indicating significant noise degradation. No coherent structure or identifiable features survive. The entire image is uniformly affected by the pixelation, with no distinguishable regions or surviving structure.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 18.291)
> 
> #### Artifacts:
> - **Noise Degradation**: There is visible noise degradation in this image. The pixel values appear to be fluctuating significantly across the image, which is characteristic of noise. This noise is most noticeable in the darker regions, such as the corners and edges of the image.
> 
> #### Surviving Structure:
> - **Color Blobs**: There are distinct color blobs visible in the image. The image predominantly contains shades of blue and brown, which appear to form abstract shapes or structures.
> - **Silhouette Outlines**: Silhouette outlines are present, particularly in the darker regions where the noise is less pronounced. These outlines suggest the presence of shapes or objects, though their exact form is not clear due to the noise.
> - **Spatial Layout**: The spatial layout of the image is somewhat discernible, with darker regions forming distinct areas that could be interpreted as separate elements or parts of a larger structure.
> 
> #### Most Degraded:
> - **Edges and Corners**: The edges and corners of the image are the most degraded regions. The noise is particularly pronounced in these areas, making it difficult to distinguish any clear structure or shape. The fluctuations in pixel values are most noticeable here, obscuring any potential features or details.
> 
> ### Summary:
> The image is flagged as noise, and there is visible noise degradation, particularly in the darker regions, corners, and edges. The surviving structure includes color blobs and silhouette outlines, but the noise significantly degrades the clarity and definition of the image. The most destroyed region is the edges and corners, where the fluctuations in pixel values are most pronounced.

#### 🔧 Verification Tool Results

> • Noise accounts for 100.0% of all failures (617 images). Most commonly misclassified: parachute(101), cassette player(95), golf ball(78). Most common wrong predictions: tench(308), church(164), chain saw(47). Avg distortion classifier confidence: 0.9985.
> • 79% of noise images already failed in the first epoch; 21% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: golf ball→tench (59 cases), chain saw→tench (49 cases), English springer→tench (43 cases)
> • SUPPORTED: noise is a cause of these failures. the tagger found noise in 100.0% of all failures (617 of 617); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The image exhibits significant noise degradation, which causes the loss of coherent structures and color blobs, making it impossible to discern the original content.

**⭕↔⚠️  Typical vs Outlier**

> The typical images show noise degradation that obscures the original content, while the outlier images show more severe pixelation, which further degrades the image to the point where no coherent structures or color blobs can be identified.

**❌ What Misled the Model**

> The noise degradation in the images, particularly in the center and edges, creates a pattern that resembles the silhouettes or shapes of certain objects, misleading the model into predicting incorrect classes.

**📊 Confidence Assessment**

> The distortion is evident and obvious at 32×32 resolution. The images are heavily pixelated and noisy, making it clear that the original content is obscured, which aligns with the high distortion confidence scores.

**🎯 Hypothesis (stated cause, not causally tested)**

> The noise degradation in these images causes the model to misclassify by creating visual patterns that resemble the silhouettes or shapes of the predicted classes.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a NEW failure pattern not seen in retrieved historical cases, as the images exhibit a distinct type of noise degradation that leads to misclassification.

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The noise degradation in these images causes the model to misclassify by creating visual patterns that resemble the silhouettes or shapes of the predicted classes. |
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

### noise (617 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:26*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*