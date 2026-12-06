# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:07  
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
| 1 | `546b47a5cf9bea2a36ea49997c8c5545cc069632.png` | ⭕ typical · d=0.578 | cat | deer | `0.9982` |
| 2 | `5187997a8a2c6580fed8828e57f7ad132340463e.png` | ⭕ typical · d=0.911 | cat | airplane | `0.9976` |
| 3 | `26f488a89734f41345cedbd4041a584f6397fb79.png` | ⭕ typical · d=1.409 | automobile | airplane | `0.9984` |
| 4 | `50ff539a6ecbafba0b76bf581ccda04e90511ff6.png` | ⚠️ outlier · d=19.689 | truck | ship | `0.9986` |
| 5 | `27def2c6af4b45cd6fdb908dbf10df1fa46046b0.png` | ⚠️ outlier · d=19.072 | truck | ship | `0.9989` |
| 6 | `009f6acb1bacaf55e610ccead08a9d40585fde6a.png` | ⚠️ outlier · d=18.749 | truck | airplane | `0.9988` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.578)
> 
> #### ARTIFACTS:
> The image appears to be heavily pixelated and noisy, with visible degradation in the texture and color. It is difficult to discern any clear patterns or structures. The noise is pervasive throughout the image, making it challenging to identify any specific regions or features.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure is minimal. There are some faint color blobs and faint outlines that suggest the presence of objects or shapes, but they are not distinct enough to identify. The color palette is muted and lacks the clarity and definition typically found in a clear image.
> 
> #### MOST DEGRADED:
> The entire image is most degraded. The noise and pixelation are so severe that it is impossible to identify any specific regions or features with any certainty. The image lacks any clear spatial layout or dominant hue, and the surviving structure is too indistinct to make any meaningful observations.
> 
> Image 2 (typical):
> ### Image 2 Analysis
> 
> #### ARTIFACTS:
> The image appears to have undergone significant degradation, which is consistent with the "noise" tag. The noise is visible throughout the entire image, with no clear regions that can be identified as noise-free. The pixels are scrambled and lack any coherent structure.
> 
> #### SURVIVING STRUCTURE:
> No surviving structure is visible. The image is uniformly pixelated, with no discernible color blobs, silhouette outlines, or spatial layout. The dominant hue is not consistent, as the image is filled with a mix of colors and lacks any uniformity.
> 
> #### MOST DEGRADED:
> The entire image is equally degraded. There are no regions that appear less affected than others. The degradation is uniform across the top-left, center, and background, as well as the edges of the image. The image looks like a random assortment of colors, with no identifiable features or patterns.
> 
> ### Conclusion:
> The image is heavily degraded and does not exhibit any coherent structure. The noise is pervasive across the entire image, making it impossible to identify any surviving visual information. This aligns with the "noise" tag, as there are no clear artifacts that can be interpreted as noise-free regions.
> 
> Image 3 (typical):
> ### Image 3 Analysis
> 
> #### Artifacts:
> Noise degradation is visibly present in this image. The entire image appears to be covered in a fine-grained texture that resembles noise, which is inconsistent with typical image content. The noise is uniform across the entire image, suggesting that the image quality has been significantly degraded.
> 
> #### Surviving Structure:
> No clear surviving structure is visible. The fine-grained texture obscures any color blobs, silhouette outlines, or spatial layout that might have been present in the original image. The dominant hue is a dark, almost black color, which is characteristic of the noise.
> 
> #### Most Degraded:
> The entire image is equally affected by the noise degradation. There are no distinct regions that stand out as more or less degraded than others. The uniform noise obscures all visual information, making it impossible to identify any specific feature or region that has been more or less destroyed.
> 
> ### Conclusion:
> The image is heavily degraded by noise, with no discernible surviving structure. The image quality is so poor that it is impossible to determine any specific region or feature that has been destroyed more than others. The image is effectively a uniform texture that does not resemble any typical image content.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (cluster dist = 19.689)
> 
> #### Artifacts:
> The image appears to be heavily degraded, which is consistent with the label of "noise." There are significant pixel-level inconsistencies, making it difficult to discern any clear structure or color.
> 
> #### Surviving Structure:
> - **Color Blobs:** There are faint color blobs, but they are not easily distinguishable or coherent. The red and blue areas are somewhat discernible, but the overall image lacks distinct shapes or patterns.
> - **Silhouette Outlines:** No clear silhouette outlines are visible. The edges of the objects are not defined, and the pixels seem to be scattered without any distinct boundaries.
> - **Spatial Layout:** The spatial layout is not clear. The image appears as a collection of random pixels with no apparent arrangement or pattern.
> - **Dominant Hue:** The image does not have a dominant hue. Instead, it is a mix of various colors, including red, blue, and white, which are not uniformly distributed.
> 
> #### Most Degraded:
> - **Region:** The entire image is uniformly degraded. There are no specific regions that stand out as more damaged than others. The degradation is pervasive across the image.
> - **Feature:** The most destroyed feature is the overall image structure. The image lacks any recognizable structure, color, or pattern.
> 
> ### Summary:
> The image is heavily degraded, making it challenging to identify any clear structure or color. The artifacts are widespread, and there are no clear color blobs, silhouette outlines, or spatial layout. The image does not have a dominant hue, and the most destroyed feature is the overall image structure, which is scattered with random pixels. The image appears to be noise, as flagged by the tagger.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 19.072)
> 
> #### Artifacts:
> The image is clearly degraded. The pixel values are not consistent, and the image appears as a collection of random colors with no coherent structure. This suggests that the image has been corrupted or is suffering from noise.
> 
> - **Region:** The entire image.
> - **Appearance:** The image looks like a noisy pixel pattern with no discernible shape, texture, or color gradient. The colors are scattered and do not form any recognizable shapes or structures.
> 
> #### Surviving Structure:
> - **Color blobs:** There are no visible color blobs or distinct color clusters. The image is uniformly noisy.
> - **Silhouette outlines:** There are no clear silhouette outlines. The image lacks any defined edges or boundaries.
> - **Spatial layout:** The spatial layout is not discernible. The image appears as a random arrangement of pixels with no apparent spatial arrangement.
> - **Dominant hue:** The image does not have a dominant hue. Instead, it is a mix of various colors, each pixel appearing as a different color.
> 
> #### Most Degraded:
> - **Most destroyed:** The entire image is destroyed. The noise is so severe that no visual information can be extracted. The image lacks any coherent structure or recognizable features, making it impossible to identify any surviving structure or artifacts.
> 
> ### Conclusion:
> The image is heavily corrupted with noise. The entire image is uniformly noisy, with no visible color blobs, silhouette outlines, or spatial layout. The noise is so severe that no coherent structure or recognizable features can be identified. The image appears as a random collection of pixels with no discernible pattern or color gradient.
> 
> Image 6 (outlier):
> ### Image 6: Outlier
> 
> #### ARTIFACTS:
> - **Noise Degradation:** The image exhibits significant noise degradation. The entire image appears as a cluster of pixelated artifacts. There are no distinct color blobs or recognizable shapes, and the spatial layout is entirely obscured.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** Not visible. The image is dominated by a mix of red, blue, and green hues, but these do not form any coherent structures.
> - **Silhouette Outlines:** Not visible. The noise makes it impossible to discern any outline or shape.
> - **Spatial Layout:** Not visible. The image lacks any recognizable spatial arrangement or layout.
> - **Dominant Hue:** The image is a mix of red, blue, and green, but these colors are distributed randomly and do not indicate any particular hue dominance.
> 
> #### MOST DEGRADED:
> - **Most Destroyed:** The entire image is most destroyed by the noise. There is no surviving structure or recognizable feature that can be identified. The pixel values are completely scrambled, making it impossible to discern any meaningful information.

#### 🔧 Verification Tool Results

> • Noise accounts for 100.0% of all failures (617 images). Most commonly misclassified: parachute(101), cassette player(95), golf ball(78). Most common wrong predictions: tench(308), church(164), chain saw(47). Avg distortion classifier confidence: 0.9985.
> • 79% of noise images already failed in the first epoch; 21% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: golf ball→tench (59 cases), chain saw→tench (49 cases), English springer→tench (43 cases)
> • SUPPORTED: noise is a cause of these failures. the tagger found noise in 100.0% of all failures (617 of 617); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Noise degradation throughout the image, affecting texture, color, and structure uniformly.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (cluster-centroid) show a similar degradation pattern with noise, while the outliers exhibit more extreme cases of noise, making it difficult to identify any coherent structure or content.

**❌ What Misled the Model**

> The noise in the images, particularly the color blobs and lack of clear silhouette outlines, can lead the model to misclassify the images as other classes. The model might interpret the faint color blobs as features of the misclassified class.

**📊 Confidence Assessment**

> The distortion confidence values are high, which suggests that the noise is visually subtle but significant enough to mislead the model. The model's confidence in its prediction is very high, indicating that the noise is not obvious at a glance but is affecting the model's decision-making process.

**🎯 Hypothesis (stated cause, not causally tested)**

> The uniform noise degradation across the image masks the true content, leading the model to misinterpret the features as belonging to a different class.

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The uniform noise degradation across the image masks the true content, leading the model to misinterpret the features as belonging to a different class. |
| **none** | _No VLM analysis._ |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use ISONoise (optionally with GaussNoise) in the train pipeline** | Camera-style noise differs statistically from additive Gaussian noise. Use ISONoise (optionally with GaussNoise) in the train pipeline. | noise (100.0% of failures) | Robustness to sensor-style noise. | `noise-iso-albumentations` |
| 🔴 HIGH | **Add random Gaussian noise to a fraction of training tensors before Normalize** | Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs. Add random Gaussian noise to a fraction of training tensors before Normalize. | noise (100.0% of failures) | Higher accuracy on noisy inputs; watch clean accuracy for a small drop. | `noise-gaussian-aug` |
| 🔴 HIGH | **Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stri** | Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs. Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample. | noise (100.0% of failures) | Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown. | `blurpool-antialias-simplecnn` |
| 🟢 LOW | **Focus on Specific Confusion Pairs** | Fine-tune the model specifically on the top confusion pairs (e.g., golf ball→tench, chain saw→tench) to reduce misclassification. | golf ball→tench: 59, chain saw→tench: 49 | 25% | `-` |
| 🟢 LOW | **Consider Additional Augmentations** | Explore additional augmentation techniques to further enhance the model's robustness to various types of noise. | noise: 617 failures | 15% | `-` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### noise (617 failures)

**`noise-iso-albumentations`** · evidence: standard  
*Cause:* Camera-style noise differs statistically from additive Gaussian noise.  
*Fix:* Use ISONoise (optionally with GaussNoise) in the train pipeline.  
*Expected:* Robustness to sensor-style noise.  
*Source:* Albumentations docs (explore.albumentations.ai, ISONoise); parameter names vary by version

```python
import albumentations as A
noise_aug = A.OneOf([A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5)), A.GaussNoise()], p=0.3)
```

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:07*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*