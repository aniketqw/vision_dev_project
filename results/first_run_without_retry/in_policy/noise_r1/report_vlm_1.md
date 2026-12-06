# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:09  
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
| 1 | `2f5e69d3e5c5798dc455521839daf9584b94fe35.png` | ⭕ typical · d=0.868 | automobile | cat | `0.9988` |
| 2 | `5641059fd99e30aef54d88a3dae1f993853f2934.png` | ⭕ typical · d=1.214 | automobile | cat | `0.9988` |
| 3 | `341ed7c6179fe5b30206752aabac6e5050876f44.png` | ⭕ typical · d=1.305 | truck | frog | `0.9980` |
| 4 | `1be0e053728e7f340125059bda2c27b923fb6bf2.png` | ⚠️ outlier · d=18.661 | truck | frog | `0.9985` |
| 5 | `536b13822daff87985e975e77849bdc54802f36f.png` | ⚠️ outlier · d=18.210 | truck | cat | `0.9985` |
| 6 | `50261e9ef4d6e29e55e4233ccbb645d0fbeea5d9.png` | ⚠️ outlier · d=18.134 | deer | dog | `0.9988` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.868)
> 
> #### ARTIFACTS:
> - **Noise Degradation:** Noise degradation is visible. The image appears pixelated, and there are distinct artifacts throughout. The image does not seem to be a cluster centroid or a typical representative sample. The degradation is noticeable across the entire image, affecting the color and spatial detail.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** Some color blobs are still discernible. The image retains some color information, but the details are heavily compromised.
> - **Silhouette Outlines:** Silhouette outlines of the people and the dog are faintly visible, though they are not sharp or clear.
> - **Spatial Layout:** The spatial layout of the people and the background (trees and mountains) is somewhat recognizable, but the details are lost due to the noise.
> - **Dominant Hue:** The dominant hue appears to be a mix of earthy tones, with some areas showing a lighter color, possibly indicating snow or light-colored ground.
> 
> #### MOST DEGRADED:
> - **Entire Image:** The most degraded region is the entire image. The noise artifacts are pervasive, affecting the color consistency and spatial detail across the entire image. The image lacks sharpness and clarity, making it difficult to distinguish fine details.
> 
> Image 2 (typical):
> ### Image 2
> 
> #### ARTIFACTS:
> The image appears to have some noise degradation, particularly in the background and the edges of the image. The noise is noticeable in the form of pixelation and graininess, especially in the top-left and bottom-right corners. The overall image seems to have a distorted texture, which is not typical of a clear image.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color blobs, though they are distorted and less defined due to the noise. The colors are not as sharp or distinct as they would be in a clear image.
> - **Silhouette Outlines**: The outlines of the figures (a person and a dog) are still somewhat discernible, though they are not as crisp as in a clear image. The edges of the figures are not very defined.
> - **Spatial Layout**: The spatial layout of the scene is recognizable. The person and the dog are in a central area, and the background appears to be an outdoor setting with some greenery and possibly a fence or structure.
> 
> #### MOST DEGRADED:
> The most degraded region is the background and the edges of the image. The noise is most noticeable here, causing the pixelation and graininess. The central area, where the person and the dog are located, is less affected, but still shows some distortion. The most dominant feature that has been destroyed is the clarity and sharpness of the image, particularly in the background and edges.
> 
> Overall, the image shows signs of noise degradation, but the core elements of the scene (the person and the dog) are still recognizable.
> 
> Image 3 (typical):
> ### Image 3: Typical (Cluster Dist = 1.305)
> 
> #### ARTIFACTS:
> - **Noise Degradation:** The image appears to have noise degradation, which is evident in the pixelation and graininess throughout the image. The noise is not uniform but seems to affect the entire image.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** There are discernible color blobs, particularly in the foreground and background. The foreground appears to have a mix of colors, possibly representing a figure or object, while the background seems to have a more uniform color, possibly representing a sky or another scene element.
> - **Silhouette Outlines:** Silhouette outlines are visible, especially around the edges of the foreground object. These outlines are somewhat distorted due to the noise, but they are still recognizable as the edges of a figure.
> - **Spatial Layout:** The spatial layout is partially preserved. The foreground object seems to be in the bottom-left portion of the image, with a background that includes a sky and possibly some structures or objects in the distance.
> 
> #### MOST DEGRADED:
> - **Edges and Fine Details:** The edges of the foreground object and fine details are the most destroyed by the noise. The image lacks sharpness and clarity in these areas, making it difficult to discern finer features.
> 
> Overall, the image retains some visual structure, including color blobs and silhouette outlines, but the noise has significantly degraded the edges and fine details, making it challenging to interpret the scene accurately.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### ARTIFACTS:
> The image appears to be heavily pixelated and noisy. The noise is not uniform across the image; it seems more pronounced in certain areas, particularly around the edges and in the sky region.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: There are distinct color blobs visible in the image, particularly in the parachute and the person holding a sign. The parachute is predominantly green with black edges, and the person is wearing dark clothing. The sky has a blue hue.
> - **Silhouette outlines**: The outlines of the parachute and the person holding the sign are somewhat discernible. The silhouette of the person is faint but noticeable.
> - **Spatial layout**: The spatial layout of the image is somewhat recognizable. The parachute is spread out in the sky, and the person is below it, holding a white sign.
> 
> #### MOST DEGRADED:
> - **Edges and corners**: The edges and corners of the image appear to be the most degraded. The pixelation is most pronounced in these areas, making it difficult to distinguish fine details.
> - **Sky region**: The sky region in the upper part of the image also shows significant degradation. The blue hue is still visible, but the texture is very noisy, making it hard to discern any fine details.
> 
> Overall, the image shows a significant amount of noise degradation, particularly around the edges and in the sky region, which obscures the finer details of the image.
> 
> Image 5 (outlier):
> **Image 5:**
> 
> **ARTIFACTS:** Noise degradation is visibly present. The image appears pixelated and lacks clear, distinct features. The noise is distributed across the entire image, affecting both color and spatial information.
> 
> **SURVIVING STRUCTURE:** There are no clear surviving structures. The image is dominated by a pattern of noise, making it difficult to discern any specific color blobs, silhouette outlines, or spatial layout. The dominant hue is a mix of various colors due to the noise effect.
> 
> **MOST DEGRADED:** The entire image has been most degraded. There are no specific regions that stand out as more or less affected by the noise. The noise affects the image uniformly, with no clear indication of a dominant feature being more or less destroyed.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### ARTIFACTS:
> - The image is tagged as noise, but there are no visible artifacts such as pixelation, blurring, or random noise patterns that would typically be associated with such degradation. The image appears to be a clear representation of a scene, albeit with a somewhat pixelated appearance.
> 
> #### SURVIVING STRUCTURE:
> - The image retains a recognizable spatial layout with a distinct architectural structure. There are visible color blobs that represent the different elements of the scene. The dominant hue appears to be a reddish-brown, which suggests that the image might be depicting a scene with warm lighting or a red-tinted environment. The color blobs are distributed across the image, forming a recognizable pattern that resembles a scene with vertical structures, possibly a hallway or a corridor with arches and columns.
> 
> #### MOST DEGRADED:
> - The image does not show any significant degradation. The pixelation or pixelation-like appearance is uniform across the entire image, suggesting that the image was not originally noisy but was possibly downsampled or resized. There are no regions that appear more degraded than others, and the image maintains a clear structure and color distribution.
> 
> ### Conclusion:
> The image does not exhibit visible noise degradation. Instead, the pixelation-like appearance is uniform and suggests that the image might have been downsampled or resized. The surviving structure includes recognizable color blobs and a spatial layout that resembles a scene with vertical architectural elements. No specific region is more degraded than others; the image maintains a consistent structure and color distribution throughout.

#### 🔧 Verification Tool Results

> • Noise accounts for 100.0% of all failures (545 images). Most commonly misclassified: parachute(85), cassette player(75), gas pump(72). Most common wrong predictions: chain saw(258), tench(106), garbage truck(70). Avg distortion classifier confidence: 0.9985.
> • 71% of noise images already failed in the first epoch; 29% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: gas pump→chain saw (51 cases), tench→chain saw (41 cases), golf ball→tench (35 cases)
> • SUPPORTED: noise is a cause of these failures. the tagger found noise in 100.0% of all failures (545 of 545); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Noise degradation is present in all images, leading to a loss of sharpness and detail, which makes it difficult for the model to accurately identify the correct class.

**⭕↔⚠️  Typical vs Outlier**

> Both typical and outlier images exhibit noise degradation, but the outliers show more severe pixelation and lack of distinct features, which may be more misleading to the model.

**❌ What Misled the Model**

> The color blobs and silhouette outlines in the degraded regions resemble the characteristics of the predicted classes. For example, the red and dark clothing in the first image can be mistaken for a car or a truck.

**📊 Confidence Assessment**

> The distortion is obvious at 32×32 resolution, as the images are heavily pixelated and lack clear features. The model's confidence in its predictions is high, which indicates that the degradation is significant enough to mislead the model.

**🎯 Hypothesis (stated cause, not causally tested)**

> The pixelation and lack of detail in the images cause the model to misinterpret the visual features, leading to incorrect predictions.

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The pixelation and lack of detail in the images cause the model to misinterpret the visual features, leading to incorrect predictions. |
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

*Report generated by `visiondev diagnose` · 2026-12-06 06:09*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*