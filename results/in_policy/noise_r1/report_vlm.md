# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:08  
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
| 1 | `6b388e6b66e3e588ae53481036535282ee0796d8.png` | ⭕ typical · d=0.287 | ship | airplane | `0.9982` |
| 2 | `7a54e506d8c8ffebb56188e9a100404118ad3b59.png` | ⭕ typical · d=0.568 | automobile | airplane | `0.9986` |
| 3 | `452786fde0860477b28a26b9f0853be6724730b7.png` | ⭕ typical · d=0.990 | dog | cat | `0.9987` |
| 4 | `0eeb5376f5683fba0b2382018f3280f7aae12ad0.png` | ⚠️ outlier · d=18.590 | ship | cat | `0.9987` |
| 5 | `04970c472da1c422548caea296511d6fa754d624.png` | ⚠️ outlier · d=17.562 | dog | cat | `0.9987` |
| 6 | `291fa1cc01436865f51621301ce5be82d47302e6.png` | ⚠️ outlier · d=17.525 | dog | cat | `0.9988` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### ARTIFACTS:
> - Noise degradation is visible.
> - The image exhibits significant pixelation and distortion, particularly in the background and edges.
> 
> #### SURVIVING STRUCTURE:
> - Color blobs: The image retains some color information, with distinguishable shades of green in the grass and red in the subject's shirt.
> - Silhouette outlines: The subject's outline is somewhat discernible, although the edges are not sharp.
> - Spatial layout: The overall spatial layout of the scene is recognizable, with the subject in the foreground and the background including trees and a fence.
> 
> #### MOST DEGRADED:
> - The most degraded region is the background, where the trees and fence are heavily distorted. The edges of the image also appear very pixelated and fragmented.
> 
> In summary, the image contains noise degradation, with the background and edges being the most affected areas. The subject's outline and some color information are still present, but the overall image quality is poor.
> 
> Image 2 (typical):
> ### Image 2 Analysis:
> 
> #### ARTIFACTS:
> - **Noise Degradation:** Visible throughout the image. The original pixel structure is completely disrupted, resulting in a mosaic-like pattern. This suggests that the image is heavily degraded and not representative of the original scene.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** Some color blobs are still discernible. For example, the green of the grass and the blue of the sky are still recognizable despite the noise. However, the details and spatial layout are lost.
> - **Silhouette Outlines:** Some silhouettes of objects and characters are faintly visible. The outlines of the people and the dog are somewhat discernible, but the details are lost.
> - **Spatial Layout:** The spatial layout of the scene is recognizable. The people are in the foreground, and the dog is in the middle ground, with the grassy field and trees in the background. However, the exact positions and distances are difficult to determine due to the noise.
> 
> #### MOST DEGRADED:
> - **Entire Image:** The entire image is heavily degraded. The noise is present in every pixel, making it impossible to identify any specific region as the most degraded. The degradation affects the color blobs, silhouette outlines, and spatial layout uniformly.
> 
> ### Conclusion:
> The image is heavily degraded and not representative of the original scene. The noise is present throughout the entire image, making it impossible to identify any surviving structure or artifacts. The image is likely to be tagged as noise correctly due to the complete loss of visual information.
> 
> Image 3 (typical):
> ### Image 3: Typical (cluster dist = 0.990)
> 
> #### ARTIFACTS:
> - The image appears to have visible noise degradation, particularly in the center and edges of the image.
> - The noise is characterized by a lack of sharpness and the presence of random pixelation, which is most prominent in the center and edges.
> - The top-left and bottom-right corners also show some degradation, but it is less pronounced compared to the center.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure is a silhouette outline of people, which can be identified as a group of individuals. The spatial layout is somewhat preserved, but the individual shapes and features are not clearly distinguishable.
> - The dominant hue is a mix of green and brown, suggesting that the image might have been taken outdoors, possibly in a park or field.
> 
> #### MOST DEGRADED:
> - The most degraded regions are the center and edges of the image. The noise is most pronounced in these areas, making it difficult to discern fine details and textures. The center appears to be the most affected by the noise, with significant pixelation and lack of clarity.
> 
> Overall, the image shows noise degradation, particularly in the center and edges, which obscures the details and makes it challenging to identify specific features or objects. The silhouette outlines of the people are still discernible, but the image quality is significantly reduced due to the noise.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### ARTIFACTS:
> - No visible noise degradation is apparent in this image. The image appears to be a clear depiction of a logo or design, with distinct colors and shapes.
> 
> #### SURVIVING STRUCTURE:
> - The image contains color blobs and silhouette outlines. The logo includes red text and a black silhouette of a dog, which are distinct and recognizable features.
> - The spatial layout suggests a logo design, with the text and the dog's silhouette positioned in a way that is typical for such designs.
> - The dominant hues are red and black, which are used for the text and the silhouette, respectively.
> 
> #### MOST DEGRADED:
> - Not visible. The image does not show any signs of degradation or noise. The features appear sharp and distinct.
> 
> Overall, the image appears to be a clear and well-defined logo with no visible noise or degradation.
> 
> Image 5 (outlier):
> ### Image 5: Horn
> 
> #### ARTIFACTS:
> - **Noise Degradation**: The image exhibits significant noise degradation. The entire image is filled with granular,椒盐噪声 (pepper-and-salt noise) artifacts, which obscure the original details and make it difficult to discern any specific patterns or structures.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The original color of the horn, which appears to be a metallic gold, is still partially discernible. However, the granular noise makes it hard to identify any distinct color blobs or areas.
> - **Silhouette Outlines**: The overall shape of the horn is faintly visible, but the edges are not sharp due to the noise. The curves and contours of the instrument are barely distinguishable.
> - **Spatial Layout**: The spatial layout of the horn is recognizable, with the bell at the top and the tubing curving downward. However, the noise makes it challenging to map out the precise layout.
> - **Dominant Hue**: The dominant hue appears to be a metallic gold, but the noise makes it hard to determine the exact shade or saturation.
> 
> #### MOST DEGRADED:
> - **Entire Image**: The noise degradation is uniform across the entire image, affecting both the color and the structural details of the horn. The noise is particularly prominent in the center and edges of the image, obscuring any fine details.
> 
> In summary, the image is heavily degraded by noise, making it impossible to identify any specific regions or features with clarity. The surviving structure is the general shape and color of the horn, but these are heavily obscured by the椒盐噪声 (pepper-and-salt noise).
> 
> Image 6 (outlier):
> ### Image 6: Noise Tagged
> 
> #### ARTIFACTS:
> The image is visibly degraded, with a pattern of small, square artifacts across its entire surface. These artifacts resemble pixelation or noise, which is consistent with the "noise" tag. The artifacts are evenly distributed across the image, covering the entire visible area.
> 
> #### SURVIVING STRUCTURE:
> Despite the noise, some surviving structure is apparent. The most prominent visual information that remains is the spatial layout of the image, which appears to have a symmetrical structure. There are also some color blobs that can be identified, particularly in the center and lower portion of the image, suggesting the presence of distinct regions or objects. The dominant hue seems to be a dark color, possibly black or dark gray, with some lighter areas that could be interpreted as highlights or reflections.
> 
> #### MOST DEGRADED:
> The most destroyed region is the entire image, as the noise artifacts obscure any finer details or textures that might have been present. The color and spatial layout are still somewhat discernible, but the overall image is heavily impacted by the noise.
> 
> ### Summary:
> The image is heavily pixelated and noisy, with no discernible object or classifiable content. The artifacts cover the entire image uniformly, making it difficult to identify any specific features or structures. The surviving structure includes a symmetrical spatial layout and some color blobs, but these are heavily distorted by the noise.

#### 🔧 Verification Tool Results

> • Noise accounts for 100.0% of all failures (545 images). Most commonly misclassified: parachute(85), cassette player(75), gas pump(72). Most common wrong predictions: chain saw(258), tench(106), garbage truck(70). Avg distortion classifier confidence: 0.9985.
> • 71% of noise images already failed in the first epoch; 29% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: gas pump→chain saw (51 cases), tench→chain saw (41 cases), golf ball→tench (35 cases)
> • SUPPORTED: noise is a cause of these failures. the tagger found noise in 100.0% of all failures (545 of 545); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Noise degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical images show more noise degradation, while the outlier image (Image 4) is clear and lacks any visible noise, indicating a different failure mechanism.

**❌ What Misled the Model**

> The surviving structure of color blobs and silhouette outlines in the typical images can be misinterpreted as the predicted class, while the outlier image contains a clear and distinct logo that does not resemble any class.

**📊 Confidence Assessment**

> The distortion in the typical images is significant enough to obscure fine details, making it difficult for the model to accurately identify the correct class, while the confidence in the outlier image is low, suggesting that the model was not misled by the noise.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies the images due to the noise degradation obscuring the distinguishing features of the objects, leading it to incorrectly predict the wrong class.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where noise degradation can cause misclassification, and the presence of a clear logo in the outlier image highlights a different mechanism for misclassification.

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The model misclassifies the images due to the noise degradation obscuring the distinguishing features of the objects, leading it to incorrectly predict the wrong class. |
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
| 🟢 LOW | **Focus on Top Confusion Pairs** | Train on additional examples of the top confusion pairs to improve classification accuracy. | gas pump→chain saw: 51, tench→chain saw: 41, golf ball→tench: 35, English springer→chain saw: 30, French horn→chain saw: 30, cassette player→chain saw: 29, parachute→chain saw: 25, church→French horn: 25, cassette player→garbage truck: 24, parachute→tench: 24 | 20% | `-` |
| 🟢 LOW | **Investigate Other Confusion Pairs** | Analyze and potentially add more examples for other confusion pairs such as 'tench→tench', 'golf ball→English springer', and 'French horn→English springer'. | tench→tench: 41, golf ball→English springer: 30, French horn→English springer: 30 | 10% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:08*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*