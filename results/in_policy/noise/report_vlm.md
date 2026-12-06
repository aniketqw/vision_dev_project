# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:05  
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
| 1 | `0a783da058653b24afa2dbed1e54ebc20b0f5dbf.png` | ⭕ typical · d=0.354 | cat | deer | `0.9987` |
| 2 | `369df6fe4f681fd0a42d60f825e338d55e0b92c3.png` | ⭕ typical · d=1.201 | frog | cat | `0.9988` |
| 3 | `0b5d0b7b8da4679d716db7ae933369e11ba6bd0d.png` | ⭕ typical · d=1.479 | cat | airplane | `0.9984` |
| 4 | `31fb23d09fc13dc4a70238b78b27476acd7c7136.png` | ⚠️ outlier · d=18.658 | cat | airplane | `0.9985` |
| 5 | `66e20ea176ada8ec037ba1fd85513e643947c9e8.png` | ⚠️ outlier · d=18.376 | bird | frog | `0.9985` |
| 6 | `639e679cf86000039489d6ef20503058986a568e.png` | ⚠️ outlier · d=18.340 | bird | frog | `0.9986` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Noise
> 
> **ARTIFACTS:**
> - The image appears to have significant visual noise. The noise is distributed throughout the entire image, affecting both the foreground and background.
> 
> **SURVIVING STRUCTURE:**
> - The image still retains some visual structure. The silhouette of a person is faintly visible, as well as the outline of a table and some objects on it. The color blobs are discernible, even though they are distorted by the noise.
> 
> **MOST DEGRADED:**
> - The entire image has been significantly degraded by the noise. The most destroyed feature is the fine details and textures that would normally be present in a clear image, such as facial features of the person, the surface of the table, and the objects on it. The noise obscures these details, making it difficult to discern any specific features.
> 
> Image 2 (typical):
> ### Artifact Check:
> The image appears to be heavily degraded. The presence of noise is evident, as the image is not clear and lacks distinct features. The image shows a person sweeping, but the details are not discernible. The noise is widespread across the entire image, affecting the clarity and visibility of the subject and background.
> 
> ### Surviving Structure:
> - **Color Blobs**: Some color blobs are visible, particularly yellow and darker tones that seem to represent the person's clothing and the background elements.
> - **Silhouette Outlines**: There are faint outlines that suggest the shape of the person and the objects they are interacting with, but these are very indistinct due to the noise.
> - **Spatial Layout**: The general layout of the scene is somewhat discernible. The person appears to be in the foreground, with a vehicle and trees in the background. However, the spatial relationships are not clear due to the noise.
> - **Dominant Hue**: The image has a mix of colors, but the dominant hues are not clear due to the noise. The image is predominantly light with some darker areas.
> 
> ### Most Degraded:
> - **Entire Image**: The noise is uniformly distributed across the entire image, affecting both the foreground and the background equally. The most destroyed region is the entire image, as the noise obscures all details.
> 
> ### Conclusion:
> The image is heavily degraded by noise, and the visual information is not clear. The noise affects the entire image, making it difficult to discern any specific details or features. The surviving structure includes faint color blobs and vague outlines, but these are not sufficient to provide a clear understanding of the image content.
> 
> Image 3 (typical):
> ### Image 3 Analysis
> 
> #### Artifacts:
> - **Noise Degradation**: Noise degradation is visibly present in this image. The pattern of the image is disrupted with high-frequency noise, making it difficult to discern any clear structure or color.
> 
> #### Surviving Structure:
> - **Color Blobs**: There are some color blobs that are distinguishable, but they are fragmented and distorted due to the noise.
> - **Silhouette Outlines**: Silhouette outlines are not clearly visible. The noise makes it hard to identify distinct edges or shapes.
> - **Spatial Layout**: The spatial layout is not preserved. The image appears to be a collection of random pixels with no coherent arrangement.
> - **Dominant Hue**: The image lacks a dominant hue. Instead, it is a mix of various colors, with no clear dominance.
> 
> #### Most Degraded:
> - **Entire Image**: The entire image has been most destroyed by the noise. There are no clear regions that stand out as more degraded than others. The noise affects the entire image uniformly, making it impossible to identify any coherent features.
> 
> ### Summary:
> The image is heavily affected by noise, making it impossible to identify any clear structure or color. The noise is uniformly distributed across the entire image, with no clear areas that stand out as more degraded than others. The image lacks any coherent color blobs, silhouette outlines, or spatial layout.
> 
> Image 4 (outlier):
> ### Image 4 Analysis
> 
> #### ARTIFACTS:
> - The image appears to have a significant amount of noise degradation, which is visible throughout the entire image. The noise is not confined to any specific region but rather affects the entire image uniformly. The image is pixelated, and the details are difficult to discern. The original structure is almost completely lost, and the image looks like a collection of random dots with varying intensities.
> 
> #### SURVIVING STRUCTURE:
> - There are no visible color blobs, silhouette outlines, or spatial layout that can be discerned. The dominant hue is lost, and the image is predominantly white with some black and gray dots scattered throughout. The original spatial layout and any dominant hues from the original image are not visible.
> 
> #### MOST DEGRADED:
> - The entire image has been most degraded. The noise is pervasive, and there are no clear regions where the degradation is less severe. The image is uniformly affected by the noise, making it impossible to identify any surviving structure or details from the original image.
> 
> ### Conclusion:
> The image is heavily degraded by noise, with no discernible structure or details remaining. The noise is uniform across the entire image, making it impossible to identify any surviving structure or class.
> 
> Image 5 (outlier):
> ### Image 5 Analysis
> 
> #### ARTIFACTS:
> - **Noise Degradation**: No visible noise degradation is apparent in this image. The image appears to be a clear and well-defined representation of a car interior, with distinct features such as dashboard, steering wheel, and a person's hand.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains vibrant color blobs, particularly in the dashboard area where various colors are distinct and well-defined. The steering wheel and the person's hand also show distinct color regions.
> - **Silhouette Outlines**: Silhouette outlines are well-preserved. The edges of the dashboard, steering wheel, and the person's hand are clearly defined.
> - **Spatial Layout**: The spatial layout is intact. The dashboard, steering wheel, and the person's hand are positioned in their expected locations, maintaining the overall structure of the car interior.
> - **Dominant Hue**: The dominant hues are consistent throughout the image. The dashboard features a mix of colors, including red, black, and beige, which are accurately represented.
> 
> #### MOST DEGRADED:
> - **Most Destroyed Feature**: There are no features that appear to be significantly destroyed. The image is clear and the various elements within it are well-defined and recognizable.
> 
> ### Conclusion:
> The image appears to be a clean representation of a car interior, with no visible noise degradation. The color blobs, silhouette outlines, and spatial layout are all well-preserved. The most destroyed feature is not present; the image is intact and retains all essential visual information.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### ARTIFACTS:
> - **Noise Degradation:** The image appears to have noise degradation. The pixels are not uniformly distributed, and there are areas where the intensity seems to fluctuate sharply.
> 
> - **Region Affected:** The noise is most visible in the center and edges of the image. The noise creates a mottled or speckled appearance, which is indicative of random pixel fluctuations.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The color blobs (specific shades of gray) are still distinguishable. The overall structure of the image retains some semblance of the original object, despite the noise.
> - **Silhouette Outlines:** The silhouette outlines of the object are partially visible, although they are distorted by the noise. The edges of the object are still discernible, even though they are not as sharp as they should be.
> - **Spatial Layout:** The spatial layout of the object is recognizable. The relative positions of the different parts of the object (e.g., the top handle, the body, and the display screen) can still be identified.
> - **Dominant Hue:** The dominant hue is a grayscale tone, and the noise does not significantly alter this overall appearance. The image maintains a consistent grayscale tone, with variations in intensity.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region:** The most degraded region is the center of the image, where the noise is most pronounced. The fluctuations in intensity are the most noticeable here, making it difficult to discern fine details.
> 
> In summary, the image exhibits significant noise degradation, particularly in the center and edges. Despite this, the overall structure and silhouette of the object are still recognizable. The color blobs and spatial layout are still apparent, though the noise has distorted the finer details and reduced the clarity of the image.

#### 🔧 Verification Tool Results

> • Noise accounts for 100.0% of all failures (617 images). Most commonly misclassified: parachute(101), cassette player(95), golf ball(78). Most common wrong predictions: tench(308), church(164), chain saw(47). Avg distortion classifier confidence: 0.9985.
> • 79% of noise images already failed in the first epoch; 21% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: golf ball→tench (59 cases), chain saw→tench (49 cases), English springer→tench (43 cases)
> • SUPPORTED: noise is a cause of these failures. the tagger found noise in 100.0% of all failures (617 of 617); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Noise

**⭕↔⚠️  Typical vs Outlier**

> The typical images show a high level of noise affecting the entire image, while the outlier image shows localized noise affecting a specific region. Both images are heavily degraded, but the typical images are uniformly affected, whereas the outlier image has a more localized issue.

**❌ What Misled the Model**

> The presence of color blobs and silhouette outlines in the typical images misled the model, as these features resemble those of the predicted classes (e.g., deer, frog). The noise in the outlier image, however, was not as prominent and did not sufficiently mislead the model into predicting a wrong class.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, but the noise is sufficient to obscure the original image content. The tagger confidence is high due to the significant visual degradation that affects the entire image.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies due to the presence of color blobs and silhouette outlines in the noisy images, which are similar to the features of the predicted classes.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where noise degrades the image to the point where the model misclassifies due to the similarity of the remaining features to the predicted class. No new failure pattern is introduced here.

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The model misclassifies due to the presence of color blobs and silhouette outlines in the noisy images, which are similar to the features of the predicted classes. |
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
| 🟢 LOW | **Improve Classifier Confidence** | Consider implementing a confidence threshold or ensemble methods to handle misclassifications. | noise: 617 failures | 617% | `-` |
| 🟢 LOW | **Feature Engineering for Distinctiveness** | Enhance feature representation to better distinguish between similar classes. | noise: 617 failures | 617% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:05*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*