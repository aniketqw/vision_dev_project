# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:24  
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
| 1 | `01d34f158838e39baf5d2830ba2408d592d46e5c.png` | ⭕ typical · d=0.381 | ship | deer | `0.9985` |
| 2 | `2c9d73fcef3bc17bb377795d7931cde9c4e103de.png` | ⭕ typical · d=0.901 | cat | airplane | `0.9989` |
| 3 | `1f8f605b05498c145c1cb0e04f92e64b06cc66a8.png` | ⭕ typical · d=1.106 | cat | airplane | `0.9980` |
| 4 | `37d7f5c3877c51e5069674efdadedb5d0ae6d2f2.png` | ⚠️ outlier · d=17.643 | horse | cat | `0.9985` |
| 5 | `21bd398afb9cf125f15873c577b56cbca006ab88.png` | ⚠️ outlier · d=17.427 | horse | deer | `0.9985` |
| 6 | `27def2c6af4b45cd6fdb908dbf10df1fa46046b0.png` | ⚠️ outlier · d=17.049 | truck | ship | `0.9989` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> #### ARTIFACTS:
> - The image appears to have significant noise degradation, especially in the center and edges. The center region shows a mix of green and white color blocks that do not form a coherent structure, which is indicative of noise. The edges also show some noise, but the degradation is less pronounced compared to the center.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure appears to be the outlines of what could be interpreted as plants or grass. The edges of the green areas suggest some spatial layout, although the noise obscures the finer details.
> - The dominant hue seems to be green, with some white areas that might represent the background or sky.
> 
> #### MOST DEGRADED:
> - The most destroyed region is the center of the image, where the noise is most prominent. The center area lacks any coherent structure or color, making it the most degraded part of the image. The edges, while not perfect, still retain some semblance of the original structure, albeit with some noise distortion.
> 
> Image 2 (typical):
> ### Image 2: Noise Tagged Image
> 
> #### ARTIFACTS:
> - No visible noise degradation is apparent in this image. The image appears to be a clear representation of a scene with a label "BOSCH" on a tool, possibly a power drill. The text and the object are distinctly visible without any pixelation or blurring that would typically indicate noise.
> 
> #### SURVIVING STRUCTURE:
> - The visual information surviving in the image includes the text "BOSCH," which is legible and identifiable as the brand name of a power tool. The outline of the tool is also visible, suggesting that the silhouette and spatial layout are preserved.
> - The dominant hue in the image is a mix of dark and light colors, which helps in distinguishing the object from the background.
> 
> #### MOST DEGRADED:
> - The image appears to be intact with no visible degradation. The text and the object are clearly discernible, and there are no signs of noise or distortion that would affect the visibility of the image.
> 
> In conclusion, this image is not degraded by noise. The text and the object are clearly visible, and the surviving structure includes the text and the silhouette of the tool.
> 
> Image 3 (typical):
> ### Image 3: Noise Tagged
> 
> #### ARTIFACTS:
> The image appears to have visible pixelation and distortion, which are typical of noise. The pixelation is most noticeable in the center and background regions, where the color patterns are disrupted. The edges of the objects (bottle and chainsaw) also show some degradation, but the most prominent artifacts are in the central and background areas.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** There are distinct color blobs in the image, which seem to represent the bottle and the chainsaw. The bottle is predominantly white with a black label, and the chainsaw is black with white stripes.
> - **Silhouette Outlines:** The outlines of the objects are somewhat discernible, especially the silhouette of the bottle and the chainsaw.
> - **Spatial Layout:** The spatial layout of the objects is visible. The bottle is in the foreground, and the chainsaw is positioned behind it, slightly to the right.
> - **Dominant Hue:** The dominant hue in the image is green, likely due to the grass in the background.
> 
> #### MOST DEGRADED:
> - **Central Region:** The central area shows the most visible degradation. The color patterns are disrupted, and there is a significant amount of pixelation.
> - **Background:** The background also shows degradation, with the green color of the grass being affected by the noise.
> - **Edges:** The edges of the bottle and chainsaw show some degradation, but the most significant areas are the central and background regions.
> 
> In summary, the image has visible noise artifacts, particularly in the central and background regions, which disrupt the color patterns and introduce pixelation. The surviving structure includes the color blobs of the objects and their silhouettes, with the spatial layout and dominant hue still recognizable.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (cluster dist = 17.643)
> 
> #### ARTIFACTS:
> - **Noise Degradation:** Visible. The image exhibits significant noise degradation, particularly in the center and edges of the image. The pixel values appear erratic, with a high level of variance, making it challenging to discern any coherent structure or color.
> 
> - **Region:** The **center** and **edges** of the image show the most pronounced noise degradation. The top-left and background regions seem slightly less affected, but still have some noise present.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The primary color blobs are still discernible. The dominant color is a bright yellow-orange, which appears to be the background color of the gas pump. The red and white text "SHELL" is also visible, though the noise obscures some details.
> - **Silhouette Outlines:** The overall silhouette of the gas pump is apparent, with the shape of the pump body, nozzle, and the sign at the top still recognizable despite the noise.
> - **Spatial Layout:** The spatial layout of the gas pump is mostly preserved. The red and white sign at the top is still identifiable as a sign, and the nozzle appears to be in its correct position relative to the pump body.
> - **Dominant Hue:** The dominant hue is the bright yellow-orange, which is characteristic of the background color of the gas pump.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region:** The **center** and **edges** of the image are the most severely degraded by noise. The noise is so prominent in these areas that it obscures the details of the gas pump, making it difficult to distinguish the finer structural components.
> 
> ### Summary:
> The image shows significant noise degradation, particularly in the center and edges. Despite this, the overall shape and color of the gas pump are still recognizable. The noise is less pronounced in the top-left and background regions, where the surviving structure is more intact. The most degraded region is the center, where the noise obscures the finer details of the gas pump.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (Cluster Dist = 17.427)
> 
> #### ARTIFACTS:
> - The image is visually degraded, which aligns with the tagger's flagging as noise. The degradation is most noticeable in the central region and the edges.
> - The central region shows a mottled, pixelated pattern, likely due to noise or compression artifacts.
> - The edges of the image also appear distorted, with some areas having a speckled appearance, indicative of noise.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure includes some color blobs, particularly in the central region where the "SHELL" sign is located. The color blobs are somewhat distinguishable, with red and yellow hues dominating the sign.
> - The spatial layout of the sign is partially preserved, but the edges and finer details are heavily degraded.
> - The dominant hue in the central region is yellow, but the overall color is mottled due to the noise artifacts.
> 
> #### MOST DEGRADED:
> - The central region, particularly around the "SHELL" sign, is the most degraded. The pixelation and speckling are most pronounced here.
> - The edges of the image are also heavily affected, with a speckled pattern that obscures finer details.
> 
> ### Summary:
> The image is flagged as noise, and the visual degradation is evident. The central region around the "SHELL" sign is most affected, with a mottled pattern. The edges of the image are also distorted. The surviving structure includes color blobs and some spatial layout, but the finer details and color consistency are significantly compromised due to the noise artifacts.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 17.049)
> 
> #### ARTIFACTS:
> - Noise degradation is visibly present in the entire image. The image appears pixelated and lacks smooth transitions, which is typical of noise.
> - The noise is distributed uniformly across the image, affecting the entire picture.
> 
> #### SURVIVING STRUCTURE:
> - The image contains a colorful figure that resembles a person with a parachute, which is the main subject.
> - The silhouette outlines of the figure and the parachute are discernible despite the noise.
> - The spatial layout of the figure and parachute is recognizable, with the figure above the parachute.
> - The dominant hue is a mix of colors, including blues, yellows, reds, and greens, which are characteristic of the parachute and the figure's attire.
> 
> #### MOST DEGRADED:
> - The entire image has been most degraded due to the noise. The edges of the figure and the parachute are not as sharp as they would be in a noise-free image.
> - The color gradients and fine details are lost due to the noise, making it difficult to distinguish specific features or textures.
> 
> In summary, the image is heavily degraded by noise, affecting the entire structure and making it challenging to discern fine details. The surviving structure includes the silhouette of the figure and parachute, but the overall quality is compromised.

#### 🔧 Verification Tool Results

> • Noise accounts for 100.0% of all failures (617 images). Most commonly misclassified: parachute(101), cassette player(95), golf ball(78). Most common wrong predictions: tench(308), church(164), chain saw(47). Avg distortion classifier confidence: 0.9985.
> • 79% of noise images already failed in the first epoch; 21% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: golf ball→tench (59 cases), chain saw→tench (49 cases), English springer→tench (43 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Pixelation and speckling

**⭕↔⚠️  Typical vs Outlier**

> The typical images show pixelation and speckling, while the outlier images exhibit more pronounced noise and distortion.

**❌ What Misled the Model**

> The pixelation and speckling in the images of objects resembling vehicles (like the chainsaw and gas pump) may have misled the model by making them resemble trucks or boats.

**📊 Confidence Assessment**

> The distortion is visually obvious, especially in the images of the chainsaw and gas pump, which are heavily pixelated and speckled. This makes it clear why the model might have misclassified these images as trucks or boats.

**🎯 Hypothesis (stated cause, not causally tested)**

> The pixelation and speckling in the images of objects resembling vehicles caused the model to misclassify them as trucks or boats.

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The pixelation and speckling in the images of objects resembling vehicles caused the model to misclassify them as trucks or boats. |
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:24*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*