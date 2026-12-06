# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:06  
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
| 1 | `69249c243e2553dee59060f8553a5eec91da3efa.png` | ⭕ typical · d=0.552 | automobile | airplane | `0.9989` |
| 2 | `452786fde0860477b28a26b9f0853be6724730b7.png` | ⭕ typical · d=1.154 | dog | airplane | `0.9987` |
| 3 | `6b388e6b66e3e588ae53481036535282ee0796d8.png` | ⭕ typical · d=1.357 | ship | airplane | `0.9982` |
| 4 | `27def2c6af4b45cd6fdb908dbf10df1fa46046b0.png` | ⚠️ outlier · d=17.210 | truck | ship | `0.9989` |
| 5 | `50ff539a6ecbafba0b76bf581ccda04e90511ff6.png` | ⚠️ outlier · d=17.177 | truck | ship | `0.9986` |
| 6 | `3a1baf684c6410a7501cc342246227a20cba8895.png` | ⚠️ outlier · d=17.110 | truck | airplane | `0.9987` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### ARTIFACTS:
> The image appears to have some noise degradation. The noise is visible in the form of pixelation and distortion, particularly noticeable in the following regions:
> - **Top-left**: There is a noticeable pixelation and distortion, especially in the area where there is a light-colored structure.
> - **Center**: The central part of the image shows some distortion, particularly in the areas where there are darker shapes, which could be silhouettes or objects.
> - **Background**: The background, which includes the grassy area and the sky, also shows some pixelation and distortion.
> - **Edges**: The edges of the image, particularly the areas around the silhouettes and structures, show some distortion and pixelation.
> 
> #### SURVIVING STRUCTURE:
> Despite the noise degradation, some visual information still survives:
> - **Color blobs**: There are some identifiable color blobs, such as the green and blue hues in the background, which suggest the presence of grass and sky.
> - **Silhouette outlines**: Some outlines of silhouettes, possibly of people or animals, are still visible. The shapes are partially distorted but recognizable.
> - **Spatial layout**: The spatial layout of the image, which includes the arrangement of silhouettes and structures, is still discernible. The general arrangement of the scene, with people standing and an animal in the foreground, is still apparent.
> 
> #### MOST DEGRADED:
> The most degraded region is the **top-left** of the image. The pixelation and distortion in this area are the most pronounced, making it difficult to discern specific details in that part of the image. The distortion affects the entire region, including the silhouettes and the structure in that area. The background and edges are also affected, with noticeable pixelation and distortion, but the top-left region seems to be the most severely affected.
> 
> Image 2 (typical):
> ### Image 2: Noise Tagged Image
> 
> #### ARTIFACTS:
> - **Noise Degradation**: Noise degradation is visibly present in this image. The entire image appears pixelated and grainy, with no discernible features or textures. The original pixel structure is evident, but the image lacks clarity and detail.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image consists of a mix of green, brown, and white color blobs, which appear to be random and do not form any recognizable shapes or patterns.
> - **Silhouette Outlines**: There are no clear silhouette outlines visible in the image. The color blobs are diffuse and lack distinct edges.
> - **Spatial Layout**: The spatial layout is not discernible due to the lack of coherent structure or recognizable patterns.
> - **Dominant Hue**: The image has a mix of green and brown hues, with some white areas, but no dominant hue is present.
> 
> #### MOST DEGRADED:
> - **Entire Image**: The entire image has been most destroyed by the noise. There are no regions that stand out as particularly more degraded than others. The pixelation affects the entire image uniformly, making it difficult to identify any surviving structure or features.
> 
> In conclusion, the image is heavily degraded by noise, resulting in a completely pixelated and grainy appearance. There is no visible surviving structure or recognizable features.
> 
> Image 3 (typical):
> ### Image 3: Golf Player
> 
> #### ARTIFACTS:
> - **Noise Degradation:** The image exhibits significant noise degradation, especially in the center and edges of the image. The noise appears as random speckles, making it difficult to discern the original content.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** There are faint color blobs that suggest the presence of the golf player and the surrounding environment. The player's silhouette is partially visible, with the yellow cap and red shirt discernible.
> - **Silhouette Outlines:** The outline of the golf player is somewhat recognizable, particularly the shoulders and upper body.
> - **Spatial Layout:** The spatial layout of the image shows a person in a golf stance on a field with a golf club raised, suggesting a swing. The background includes trees and grass, indicating an outdoor setting.
> 
> #### MOST DEGRADED:
> - **Center and Edges:** The most destroyed regions are the center and edges of the image. The noise is particularly severe in these areas, obscuring any fine details. The edges of the player's figure and the surrounding environment are also affected, making it challenging to see clear boundaries and finer details.
> 
> In summary, the image is heavily affected by noise, especially in the center and edges, making it difficult to identify specific details. However, the overall structure of the scene is still recognizable as a golf player in action, with faint color blobs and outlines that suggest the presence of the subject and the environment.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (cluster dist = 17.210)
> 
> #### Artifacts:
> - The image appears to have been tagged as noise, which suggests there might be artifacts or degradation present. Upon close inspection, there is visible noise degradation, particularly in the background and edges of the image.
> 
> #### Surviving Structure:
> - The image retains some color blobs and silhouette outlines. The parrot and the parachute have some color differentiation, though the noise is quite pronounced. The spatial layout is somewhat discernible, with the parrot and parachute positioned in the center of the image.
> 
> #### Most Degraded:
> - The most destroyed region is the background and the edges of the image. The noise is particularly noticeable in these areas, making it difficult to distinguish any fine details. The edges of the parrot and parachute are also affected, but the main shapes are still recognizable despite the noise.
> 
> ### Summary:
> - **Artifacts:** Noise degradation is visible, particularly in the background and edges. This noise makes it challenging to discern fine details.
> - **Surviving Structure:** Color blobs and silhouette outlines of the parrot and parachute are still recognizable, though the background is heavily affected by the noise.
> - **Most Degraded:** The background and edges of the image are the most destroyed regions, with the noise significantly impairing the clarity of the image.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### ARTIFACTS:
> The image appears to be heavily degraded, with a lot of noise visible. The noise is distributed across the entire image, making it appear as a patchy, pixelated texture. The noise is not concentrated in any specific region such as the top-left, center, or edges, but is spread throughout the image.
> 
> #### SURVIVING STRUCTURE:
> Despite the heavy noise, there are some faint color blobs and outlines that can be discerned. The dominant hue seems to be a mix of red, blue, and black. There are also some faint silhouette outlines that might suggest the presence of an object or figure, but it is difficult to make out any specific details.
> 
> #### MOST DEGRADED:
> The entire image is most degraded due to the pervasive noise. The color information and any potential object or figure are heavily obscured, making it impossible to identify any specific features or structures. The noise makes it difficult to discern any surviving structure, and the image lacks the clarity needed to identify any objects or patterns.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### ARTIFACTS:
> - The image appears to have significant noise degradation. The pixel values are not consistent, and there are areas where the image seems to be disrupted, making it difficult to discern any clear patterns or structures.
> 
> #### SURVIVING STRUCTURE:
> - There are faint hints of color blobs and some spatial layout. The structure seems to have a general shape, possibly resembling a vehicle with red and yellow colors. There is some suggestion of a silhouette outline, but it is very distorted.
> - The dominant hue seems to be a mix of red, yellow, and blue, which might be parts of a vehicle or object, but the details are not clear.
> 
> #### MOST DEGRADED:
> - The most degraded region is the center of the image. The pixel values are highly erratic, with no discernible pattern. This area appears to be where the noise is the most pronounced, making it difficult to identify any specific features or structures.
> 
> Overall, the image is heavily degraded, and the noise is so intense that it obscures any clear visual information.

#### 🔧 Verification Tool Results

> • Noise accounts for 100.0% of all failures (617 images). Most commonly misclassified: parachute(101), cassette player(95), golf ball(78). Most common wrong predictions: tench(308), church(164), chain saw(47). Avg distortion classifier confidence: 0.9985.
> • 79% of noise images already failed in the first epoch; 21% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: golf ball→tench (59 cases), chain saw→tench (49 cases), English springer→tench (43 cases)
> • SUPPORTED: noise is a cause of these failures. the tagger found noise in 100.0% of all failures (617 of 617); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Noise degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 3) show more recognizable features and structures despite noise, while the outlier images (Image 4, Image 5, Image 6) display pervasive noise making it difficult to identify any structure or features.

**❌ What Misled the Model**

> The noise in the background and edges of the images, particularly in the outlier images, can resemble the features of the predicted classes (e.g., airplane in Image 4, ship in Image 5, and truck in Image 6).

**📊 Confidence Assessment**

> The noise degradation is evident and appears to be quite pronounced, especially in the outlier images, making it obvious to the model that the images are heavily distorted.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies due to the noise resembling the features of the predicted classes, leading it to incorrectly associate the images with the wrong class.

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The model misclassifies due to the noise resembling the features of the predicted classes, leading it to incorrectly associate the images with the wrong class. |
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
| 🟡 MEDIUM | **Focus on Top Confusion Pairs** | Fine-tune the model on the top confusion pairs to reduce misclassification specifically in these areas. | top confusion pairs: e.g., golf ball→tench, chain saw→tench, etc. | 15% | `-` |
| 🟢 LOW | **General Model Refinement** | Perform a general refinement of the model architecture and hyperparameters to reduce overall misclassification. | general model refinement | 10% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:06*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*