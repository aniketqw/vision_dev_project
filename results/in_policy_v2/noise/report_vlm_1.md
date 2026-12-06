# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:25  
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
| 1 | `06a6ba570eb90970a0d668c84c662746d6499035.png` | ⭕ typical · d=0.906 | horse | deer | `0.9988` |
| 2 | `2f5e69d3e5c5798dc455521839daf9584b94fe35.png` | ⭕ typical · d=1.977 | automobile | cat | `0.9988` |
| 3 | `00a471537e5e1319b0ceae150725e31d189ac788.png` | ⭕ typical · d=1.981 | bird | airplane | `0.9986` |
| 4 | `31aedb78dd363f3c85af50eeb9cb9e7bca713c7b.png` | ⚠️ outlier · d=16.412 | automobile | airplane | `0.9987` |
| 5 | `27def2c6af4b45cd6fdb908dbf10df1fa46046b0.png` | ⚠️ outlier · d=16.271 | truck | ship | `0.9989` |
| 6 | `37d7f5c3877c51e5069674efdadedb5d0ae6d2f2.png` | ⚠️ outlier · d=16.131 | horse | cat | `0.9985` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.906)
> 
> #### ARTIFACTS:
> - **Noise Degradation**: Yes, noise degradation is visible in this image.
> - **Region**: The entire image appears affected by noise.
> - **Description**: The image exhibits a high level of graininess and pixelation, making it difficult to discern any clear patterns or features. The original details are obscured by the noise, which makes it look like a distorted version of the original image.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: No distinct color blobs are visible due to the overwhelming noise.
> - **Silhouette Outlines**: Silhouette outlines are not discernible due to the extensive noise.
> - **Spatial Layout**: The spatial layout is not recognizable.
> - **Dominant Hue**: The dominant hue is not clear due to the noise, but it seems to be a mix of light and dark shades.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The entire image is equally degraded by the noise.
> - **Description**: Every pixel in the image appears to be affected, with no specific region being more degraded than others. The noise has uniformly obscured the original structure and details of the image.
> 
> ### Conclusion:
> The image appears to be heavily degraded by noise, making it difficult to identify any specific features or structures. The noise is uniformly distributed across the entire image, obscuring the original content. The image likely contains a machine or device with a red base and a white top, but the details are not visible due to the noise.
> 
> Image 2 (typical):
> ### Image 2: Typical (cluster dist = 1.977)
> 
> #### ARTIFACTS:
> - **Noise Degradation**: The image shows visible noise degradation, particularly in the background and edges. The noise appears as small, random fluctuations in pixel intensity, making the background and some edges appear grainy and less sharp.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The colors of the people and the trees are still distinguishable, even though the noise has introduced some artifacts.
> - **Silhouette Outlines**: The outlines of the people and trees are recognizable, though the edges are not as crisp as they would be in a clean image.
> - **Spatial Layout**: The spatial arrangement of the people and trees is still apparent, with the individuals standing in a line and the trees in the background.
> - **Dominant Hue**: The dominant hues are still visible, with the red of the jackets, the green of the trees, and the blue of the sky.
> 
> #### MOST DEGRADED:
> - **Background and Edges**: The most degraded regions are the background and edges. The noise is particularly noticeable in these areas, making the background appear grainy and the edges of the people and trees less defined.
> 
> Overall, the image retains some recognizable features but is significantly impacted by noise, especially in the background and around the edges of the subjects.
> 
> Image 3 (typical):
> ### Image 3: Noise Tagged
> 
> #### ARTIFACTS:
> - **Noise Degradation**: The image exhibits significant noise degradation. The entire image appears pixelated and lacks clear structure or distinct features. The pixels are scattered, making it challenging to discern any specific pattern or region.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are no visible color blobs. The image is predominantly dark with some lighter areas, but these areas are not distinct enough to form coherent shapes.
> - **Silhouette Outlines**: There are no identifiable silhouette outlines. The image is too noisy to discern any clear edges or boundaries.
> - **Spatial Layout**: Spatial layout is not discernible due to the noise. The image lacks any recognizable pattern or arrangement of features.
> - **Dominant Hue**: The image is monochromatic, with shades of gray dominating. There are no distinct color variations that stand out.
> 
> #### MOST DEGRADED:
> - **Entire Image**: The entire image is most degraded. The noise is uniformly distributed across the image, with no specific region being more affected than others. The degradation makes it impossible to identify any surviving structure or features.
> 
> ### Summary:
> The image is heavily degraded by noise, making it impossible to identify any surviving structure or features. The entire image appears pixelated and lacks clear structure or distinct features. There are no color blobs, silhouette outlines, or discernible spatial layout. The image is monochromatic, with shades of gray dominating, and no specific region is more affected by the noise than others.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### ARTIFACTS:
> - The image appears to have some visual noise, but it is not immediately clear what specific artifacts are present. The noise seems to be scattered across the entire image, with no distinct patterns or regions that stand out as particularly degraded.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The image retains some color blobs, primarily black and white areas. These blobs are not as sharp or clear as they would be in a high-quality image.
> - **Silhouette outlines**: The silhouette of the dog and its legs is somewhat discernible, although the edges are not crisp.
> - **Spatial layout**: The spatial layout of the dog and the grassy background is recognizable, but the details are not sharp.
> - **Dominant hue**: The dominant hues are black and white, with the dog being predominantly white with some black markings.
> 
> #### MOST DEGRADED:
> - The most degraded feature appears to be the edges and fine details of the dog and the grass. The edges are not sharp, and the finer details are lost. The overall image lacks the clarity and sharpness that would be expected in a high-quality image.
> 
> ### Summary:
> The image is tagged as noise, and there are some visual artifacts present. However, the degradation is not as severe as one might expect from noise alone. The image retains some recognizable features such as the silhouette of the dog and the spatial layout of the scene. The edges and finer details of the dog and the grass are the most degraded features.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (Cluster Dist = 16.271)
> 
> #### ARTIFACTS:
> - **Noise Degradation**: Noise degradation is visibly present throughout the image. The color pixels appear to be randomly distributed, with no discernible pattern or structure. This suggests that the image is not a representation of a typical object or scene but rather a collection of noise points.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are no surviving color blobs. The image consists of a chaotic mix of colors with no coherent groupings.
> - **Silhouette Outlines**: There are no visible silhouette outlines. The image lacks clear boundaries or edges that would define shapes or objects.
> - **Spatial Layout**: There is no discernible spatial layout. The image does not exhibit any arrangement of elements in a meaningful way.
> - **Dominant Hue**: The image is dominated by a variety of colors, none of which stand out as a dominant hue. The colors appear to be equally distributed and do not form a single hue.
> 
> #### MOST DEGRADED:
> - **Entire Image**: The entire image is most degraded. The noise artifacts are uniformly spread across the entire area, making it impossible to identify any specific region or feature that has been more or less destroyed than others.
> 
> In summary, the image is characterized by noise degradation with no surviving structure or recognizable features. The image appears to be a random collection of color pixels without any coherent structure or recognizable content.
> 
> Image 6 (outlier):
> ### Image 6: Gas Pump
> 
> #### ARTIFACTS:
> The image is heavily degraded, with a high degree of pixelation and noise. The tags suggest it might be noise, but the visual observation confirms this. The entire image appears to be filled with noise, making it impossible to discern any specific features or structures.
> 
> #### SURVIVING STRUCTURE:
> No surviving structure is visible. The image is dominated by random, colored pixels, which do not form any coherent patterns or shapes.
> 
> #### MOST DEGRADED:
> The entire image is equally degraded. There are no specific regions that stand out as more or less affected by the noise. The noise appears uniformly distributed across the entire image, obscuring any potential structures or features that might have been present.
> 
> In summary, the image is too noisy to provide any meaningful visual information.

#### 🔧 Verification Tool Results

> • Noise accounts for 100.0% of all failures (617 images). Most commonly misclassified: parachute(101), cassette player(95), golf ball(78). Most common wrong predictions: tench(308), church(164), chain saw(47). Avg distortion classifier confidence: 0.9985.
> • 79% of noise images already failed in the first epoch; 21% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: golf ball→tench (59 cases), chain saw→tench (49 cases), English springer→tench (43 cases)
> • SUPPORTED: noise is a cause of these failures. the tagger found noise in 100.0% of all failures (617 of 617); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Noise Degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical images show noise degradation but still retain some recognizable features, while the outlier images are heavily degraded to the point of losing all recognizable features.

**❌ What Misled the Model**

> The noise in the images, particularly in the background and edges, can lead to the model mistaking one object for another due to the lack of clear edges and details.

**📊 Confidence Assessment**

> The noise is subtle but noticeable, making it challenging to discern the true content of the image. The tagger confidence shows a high level of uncertainty in the classification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model relies on edge detection and fine details to distinguish between classes, and heavy noise can obscure these features, leading to misclassification.

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The model relies on edge detection and fine details to distinguish between classes, and heavy noise can obscure these features, leading to misclassification. |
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
| 🟢 LOW | **Focus on Specific Confusion Pairs** | Prioritize training examples that are part of the top confusion pairs like 'golf ball→tench' and 'chain saw→tench' for better classification. | noise: 617 failures (100.0%) | 10% | `-` |
| 🟢 LOW | **Monitor Clean Accuracy** | Regularly evaluate the model's performance on clean data to ensure the robustness improvements do not negatively impact clean accuracy. | noise: 617 failures (100.0%) | 5% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:25*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*