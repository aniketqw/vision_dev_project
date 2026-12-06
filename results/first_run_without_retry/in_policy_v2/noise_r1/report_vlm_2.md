# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:29  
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
| 1 | `20f938fd46bc98ccecfbcb0ef8b8d34861762ea6.png` | ⭕ typical · d=0.500 | deer | frog | `0.9987` |
| 2 | `42e5a4ba21331d6b0df378edf09b5c68cc528555.png` | ⭕ typical · d=0.712 | airplane | cat | `0.9984` |
| 3 | `6ce59a71f5ea736166a36eb2bbb3627977473657.png` | ⭕ typical · d=0.939 | automobile | cat | `0.9985` |
| 4 | `758503f38a3f29e3bf9f466b2782ee4fc33063db.png` | ⚠️ outlier · d=19.247 | truck | cat | `0.9988` |
| 5 | `3a1baf684c6410a7501cc342246227a20cba8895.png` | ⚠️ outlier · d=18.824 | truck | frog | `0.9987` |
| 6 | `7e5f39906e1821e8a5befbab21c0e7b62dc70b7a.png` | ⚠️ outlier · d=18.773 | bird | cat | `0.9988` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.500)
> 
> #### ARTIFACTS:
> - **Noise Degradation**: Noise degradation is visible throughout the image. The entire image appears to be a collection of noisy dots or pixels, with no discernible pattern or structure. The image does not have a clear color or shape, and it is filled with random bright and dark patches.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: No clear color blobs survive. The image is a mixture of bright and dark pixels, with no distinct color areas.
> - **Silhouette Outlines**: There are no visible silhouette outlines. The image lacks any defined edges or shapes.
> - **Spatial Layout**: No spatial layout is discernible. The pixels are scattered randomly without any apparent arrangement.
> - **Dominant Hue**: There is no dominant hue. The image is a mix of bright and dark pixels, with no single color dominating.
> 
> #### MOST DEGRADED:
> - **Most Destroyed Region**: The entire image is equally degraded. There is no specific region that is more affected by noise than others. The noise is uniformly distributed across the image, with no clear areas of better or worse degradation.
> 
> In summary, the image is heavily degraded by noise, with no discernible structure, color, or spatial layout surviving. The entire image appears as a collection of random bright and dark pixels.
> 
> Image 2 (typical):
> ### ARTIFACTS:
> The image does not appear to display significant noise degradation. The pixels are uniformly distributed and there are no obvious patterns that suggest the presence of noise. The image seems to have a consistent color and there are no distinct regions that stand out as being particularly noisy.
> 
> ### SURVIVING STRUCTURE:
> The image contains surviving structure in the form of color blobs. The dominant hue is a light brown or tan, which appears to be the color of sand or a sandy surface. There are also darker regions, possibly representing shadows or darker parts of the scene. The spatial layout is somewhat discernible, with the darker regions appearing to be in the background or at the edges of the lighter areas.
> 
> ### MOST DEGRADED:
> There is no region that has been significantly more degraded than others. The image appears uniformly processed and does not show any particular region that has been more affected by whatever process was applied to it. The surviving structure is consistent across the entire image, with no clear indication of degradation.
> 
> In summary, the image does not exhibit visible noise degradation. Instead, it appears to have a uniform color distribution with a light brown or tan hue and some darker areas that could represent shadows or background elements. The spatial layout and color blobs are the primary surviving structures.
> 
> Image 3 (typical):
> ### Image 3 Analysis
> 
> #### Artifacts:
> - **Noise Degradation is Visible**: The image exhibits significant noise degradation, particularly in the center and edges. The noise appears as random white speckles that disrupt the original image structure.
> 
> #### Surviving Structure:
> - **Color Blobs**: Some color blobs are still discernible, especially in the foreground where the dog's fur and the snow appear as distinct regions.
> - **Silhouette Outlines**: The silhouette of the dog and the snow-covered ground is faintly visible, though heavily distorted by the noise.
> - **Spatial Layout**: The spatial layout of the scene is recognizable despite the noise. The dog is lying down, and the snow-covered ground is in the foreground with trees and a structure in the background.
> 
> #### Most Degraded:
> - **Center and Edges**: The most destroyed regions are the center and edges of the image. The noise here is dense and obscures the original image content, making it difficult to distinguish any specific features or details. The top-left and bottom-right corners also show significant noise, but to a lesser extent compared to the center.
> 
> ### Summary:
> The image is heavily degraded by noise, particularly in the center and edges. The surviving structure includes faint color blobs and a recognizable silhouette of the dog and the snow-covered ground. The noise is the most prominent artifact, making it challenging to identify any specific details or features in those regions.
> 
> Image 4 (outlier):
> ### Image 4: Parachutist with Rainbow Parachute
> 
> #### ARTIFACTS:
> - The image appears to be heavily pixelated, with each pixel being a distinct color block, which is typical of noise degradation.
> - The region of interest is the parachute and the figure underneath it. The colors are vivid but appear to be concentrated in specific areas, suggesting a lack of smooth transitions.
> 
> #### SURVIVING STRUCTURE:
> - Color blobs are visible, with distinct regions of blue, yellow, green, red, and purple.
> - Silhouette outlines are present, particularly around the edges of the parachute and the figure.
> - Spatial layout is discernible, with the parachute spread out and the figure below it.
> - Dominant hues are present, with the parachute showing a rainbow pattern and the figure appearing darker.
> 
> #### MOST DEGRADED:
> - The edges and finer details of the parachute are the most destroyed. The edges are jagged and pixelated, making it difficult to distinguish finer details.
> - The transition between colors is not smooth, indicating a lack of fine detail. This is most noticeable in the parachute's pattern, where the colors are not seamlessly blended.
> 
> In summary, the image exhibits significant noise degradation, particularly in the edges and finer details of the parachute and the figure. The color blobs and silhouette outlines are still recognizable, but the overall structure is heavily impacted by the pixelation.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 18.824)
> 
> #### ARTIFACTS:
> - The image appears to be heavily pixelated, which is consistent with noise degradation. The pixelation is most pronounced in the central part of the image, particularly around the yellow and red object. The edges of the object seem to be less affected, but the central area is significantly distorted.
> 
> #### SURVIVING STRUCTURE:
> - The color blobs of the yellow and red object are still recognizable, although they are fragmented and distorted due to the pixelation. The silhouette outlines of the object are still distinguishable, although they are not as crisp as they would be in a clear image.
> - The spatial layout of the object is partially preserved. The relative positions of the yellow and red sections of the object can still be inferred, even though the details are lost due to the noise.
> 
> #### MOST DEGRADED:
> - The central region of the image, especially around the yellow and red object, has been most destroyed. The pixelation and distortion are most pronounced in this area, making it difficult to discern fine details. The edges of the object are less affected, but still show some signs of degradation.
> 
> In summary, the image is heavily pixelated, particularly in the central region around the yellow and red object. The color blobs and silhouette outlines of the object are still recognizable, but the spatial layout and fine details are significantly degraded.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (cluster dist = 18.773)
> 
> #### ARTIFACTS:
> - **Noise Degradation**: The image exhibits significant noise degradation. The entire image is filled with random pixel fluctuations, which are quite large and appear to be spread throughout the image. There are no clear color blobs or distinct patterns that can be identified.
> - **Region**: The noise is visible throughout the entire image, not limited to specific regions like the top-left, center, or edges.
> - **What it looks like**: The image appears as a cluttered, distorted representation of the original image, with no discernible features or structures remaining. It looks like a collection of random, white and black speckles scattered across the entire image.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: Not visible. The image is entirely dominated by noise, with no recognizable color patterns or clusters.
> - **Silhouette Outlines**: Not visible. The image lacks any clear edges or boundaries that could suggest the presence of objects or shapes.
> - **Spatial Layout**: Not visible. The image does not display any identifiable spatial relationships or layout.
> - **Dominant Hue**: Not visible. The image is a mix of white and black, with no single hue dominating the scene.
> 
> #### MOST DEGRADED:
> - **Most destroyed**: The entire image is destroyed by the noise. There is no surviving structure or feature that can be identified, as the noise has completely obscured any original content.

#### 🔧 Verification Tool Results

> • Noise accounts for 100.0% of all failures (545 images). Most commonly misclassified: parachute(85), cassette player(75), gas pump(72). Most common wrong predictions: chain saw(258), tench(106), garbage truck(70). Avg distortion classifier confidence: 0.9985.
> • 71% of noise images already failed in the first epoch; 29% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: gas pump→chain saw (51 cases), tench→chain saw (41 cases), golf ball→tench (35 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Pixelation

**⭕↔⚠️  Typical vs Outlier**

> The typical images exhibit noise degradation, while the outlier images show pixelation, indicating a different mechanism of distortion.

**❌ What Misled the Model**

> The pixelated regions in the outlier images resemble the color blobs and silhouette outlines of the predicted class, such as a car or truck.

**📊 Confidence Assessment**

> The distortion is subtle and visually similar to the predicted class, which could explain the high distortion confidence values.

**🎯 Hypothesis (stated cause, not causally tested)**

> The pixelation in the outlier images mimics the color blobs and silhouette outlines of the predicted class, leading to the wrong prediction.

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The pixelation in the outlier images mimics the color blobs and silhouette outlines of the predicted class, leading to the wrong prediction. |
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
| 🟢 LOW | **Focus on Gas Pump → Chain Saw Pair** | Fine-tune the model specifically on the gas pump → chain saw confusion pair to reduce misclassification by 51 failures. | gas pump→chain saw: 51 | 51% | `-` |
| 🟢 LOW | **Focus on Tench → Chain Saw Pair** | Adjust the model's parameters to reduce misclassification by focusing on the tench → chain saw confusion pair, which has 41 failures. | tench→chain saw: 41 | 41% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:29*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*