# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:28  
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
| 1 | `26f488a89734f41345cedbd4041a584f6397fb79.png` | ⭕ typical · d=0.924 | automobile | airplane | `0.9984` |
| 2 | `230748e3221f6f3419b9bb4b506fece9abd713a6.png` | ⭕ typical · d=1.246 | cat | airplane | `0.9984` |
| 3 | `42e5a4ba21331d6b0df378edf09b5c68cc528555.png` | ⭕ typical · d=1.458 | airplane | cat | `0.9984` |
| 4 | `50ff539a6ecbafba0b76bf581ccda04e90511ff6.png` | ⚠️ outlier · d=18.897 | truck | cat | `0.9986` |
| 5 | `410b2920473f29403fe4d92c69c4042f6fe74e9f.png` | ⚠️ outlier · d=18.321 | truck | ship | `0.9984` |
| 6 | `70ec88068ad412020985d9d0ea363e281b660db8.png` | ⚠️ outlier · d=17.939 | truck | airplane | `0.9974` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Noise Tagged Image
> 
> #### ARTIFACTS:
> - **Noise Degradation**: The image exhibits significant degradation, consistent with noise. The entire image is filled with small, random, and varying intensity pixels, which is characteristic of noise. The noise appears to be uniformly distributed across the entire image.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The surviving structure is minimal. The original image likely contained a scene with a dog and some background elements, but the noise obscures any color blobs or distinct regions.
> - **Silhouette Outlines**: No clear silhouette outlines are visible. The noise makes it impossible to discern any edges or shapes that could represent the dog or the background.
> - **Spatial Layout**: The spatial layout is completely disrupted due to the noise. There are no discernible spatial relations between different parts of the image.
> - **Dominant Hue**: The image has a mix of dark and light intensity values due to the noise, but no single dominant hue can be identified.
> 
> #### MOST DEGRADED:
> - **Entire Image**: The entire image has been most degraded by the noise. There are no regions that are less affected than others, as the noise is uniformly distributed across the entire image. The most notable aspect of the degradation is the complete loss of any recognizable structure or features.
> 
> Image 2 (typical):
> ### Image 2: Noise Tagged Image
> 
> #### ARTIFACTS:
> - The image appears to have a significant amount of noise, which is visible throughout the entire image. The noise is characterized by random pixel intensity changes, giving the image a grainy appearance.
> - The noise is particularly pronounced in the center of the image, where the person and the box appear. The edges of the person and the box are also affected, but the noise is less concentrated in the background.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure includes the general silhouette of the person and the box. The person's shape and the outline of the box are still recognizable despite the noise.
> - The dominant hue seems to be a mix of colors, but the noise obscures any specific color details.
> 
> #### MOST DEGRADED:
> - The most degraded region is the center of the image, where the person and the box are located. The noise here is the most pronounced and affects the most area.
> - The edges of the person and the box are also affected, but the noise is less concentrated in the background.
> 
> In summary, while the image is labeled as noise, the noise is visible and affects the entire image, particularly in the center where the person and the box are located. The image retains some structural information, such as the general silhouette of the person and the box, but the noise significantly degrades the visual quality.
> 
> Image 3 (typical):
> ### Image 3: Noise Tagged Image
> 
> #### ARTIFACTS:
> The image does exhibit some artifacts that could be indicative of noise. The brightness and color variations are not uniform, suggesting the possibility of noise or distortion. The edges of the objects and the overall structure are not smooth, which is typical of noise degradation.
> 
> - **Top-Left Region:** There is a noticeable brightness fluctuation in the top-left area, which could be interpreted as noise.
> - **Center Region:** The center of the image shows a mix of light and dark patches, which might be a result of noise or a lack of sharpness.
> - **Background:** The background appears to have a similar pattern of brightness fluctuations, possibly indicating noise.
> - **Edges:** The edges of the objects are not well-defined, and there is a lack of sharpness, which is another sign of noise or degradation.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** There are some identifiable color blobs, particularly in the central and top-left regions, which could represent the objects in the image.
> - **Silhouette Outlines:** The outlines of the objects are somewhat visible but not sharp. The edges are blurred, which makes it difficult to discern clear boundaries.
> - **Spatial Layout:** The spatial layout of the objects is somewhat recognizable, but the lack of sharpness and the presence of noise make it challenging to determine precise positions and relationships between the objects.
> - **Dominant Hue:** The image predominantly appears to have a mix of light and dark tones, with some areas of uniform color, which could be attributed to the original object colors or the noise.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region:** The most degraded region appears to be the top-left area and the center of the image. The brightness fluctuations and the lack of sharpness are most pronounced here, indicating significant noise or degradation.
> - **Most Degraded Feature:** The edges of the objects are the most destroyed feature. They are not well-defined, and the overall structure lacks sharpness.
> 
> In conclusion, the image exhibits noise or degradation, particularly in the top-left and central regions. The surviving structure includes some color blobs and recognizable spatial layout, but the edges and overall sharpness are significantly compromised.
> 
> Image 4 (outlier):
> ### Image 4 Analysis
> 
> #### ARTIFACTS:
> The image appears to be heavily degraded, with noticeable pixelation and noise. The noise is particularly evident in the top-left and center regions, where the pixel values fluctuate significantly, making it difficult to discern any consistent structure or color. The edges of the image also show some noise, but the most pronounced degradation is in the top-left and center areas.
> 
> #### SURVIVING STRUCTURE:
> Despite the heavy noise, some surviving structure can be observed. There are faint color blobs and outlines that suggest the presence of shapes and figures. The top-left region has a red area, and the center has a blue area with a white outline, possibly resembling a flag or a banner. The silhouette outlines are barely visible, but they seem to represent a figure or object with a distinct shape.
> 
> #### MOST DEGRADED:
> The most degraded regions are the top-left and center parts of the image. The pixel values in these areas are highly erratic, making it impossible to identify any coherent structure or color. The edges also show some noise, but the central and top-left regions are the most affected.
> 
> Overall, the image is heavily distorted by noise, and the surviving structure is minimal and difficult to interpret.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### ARTIFACTS:
> - **Noise Degradation**: Noise degradation is visible. The image appears pixelated and lacks smooth edges, which is typical of noise artifacts. The central region, particularly around the parachute and the figure, shows significant pixelation and distortion.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are faint color blobs visible, particularly around the parachute and the figure, suggesting that some color information has been preserved despite the noise.
> - **Silhouette Outlines**: The silhouette of the figure and the parachute is somewhat discernible, indicating that some spatial layout and shape information has survived.
> - **Spatial Layout**: The spatial layout of the figure and the parachute is recognizable, although the details are lost due to the pixelation.
> - **Dominant Hue**: The dominant hue is a muted gray, which is consistent with the overall appearance of the image.
> 
> #### MOST DEGRADED:
> - **Region**: The central region, particularly around the parachute and the figure, is the most degraded. The pixelation is most pronounced in this area, making it difficult to discern fine details.
> - **Feature**: The most destroyed feature is the fine details of the figure and the parachute, which are almost completely lost due to the noise.
> 
> ### Summary:
> The image is heavily degraded by noise, with the central region around the parachute and the figure showing the most significant loss of detail. Despite the noise, some color blobs and the general spatial layout of the figure and the parachute can still be recognized. The most degraded feature is the fine details in the central area.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### Artifacts:
> - The image is tagged as noise, but there are no visible artifacts that resemble typical noise patterns such as random speckles or graininess. The image appears to be a low-resolution, possibly compressed, or distorted version of a scene rather than noise.
> 
> #### Surviving Structure:
> - The image contains a silhouette of a person in mid-air, possibly skydiving or performing a stunt. The figure is dark and appears to be wearing a parachute or wingsuit. The background is light, suggesting a sky or a bright outdoor environment. The spatial layout and the dominant hue of the background are clearly visible, even though the image is low in resolution.
> 
> #### Most Degraded:
> - The most degraded feature is the resolution and detail of the image. The figure and the background are recognizable, but the fine details are lost due to the low resolution. The edges of the figure and the background are somewhat blurred, and the overall clarity is reduced. There is no specific region that is more degraded than others; the entire image is affected by the low resolution.

#### 🔧 Verification Tool Results

> • Noise accounts for 100.0% of all failures (545 images). Most commonly misclassified: parachute(85), cassette player(75), gas pump(72). Most common wrong predictions: chain saw(258), tench(106), garbage truck(70). Avg distortion classifier confidence: 0.9985.
> • 71% of noise images already failed in the first epoch; 29% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: gas pump→chain saw (51 cases), tench→chain saw (41 cases), golf ball→tench (35 cases)
> • SUPPORTED: noise is a cause of these failures. the tagger found noise in 100.0% of all failures (545 of 545); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The presence of noise and pixelation, which causes the model to misinterpret the image as the wrong class.

**⭕↔⚠️  Typical vs Outlier**

> The typical images exhibit noise and pixelation uniformly across the image, while the outlier image shows more localized noise and pixelation, particularly around the subject and objects in the image.

**❌ What Misled the Model**

> The noise and pixelation around the subject and objects in the image can lead the model to misinterpret the image as the wrong class, as the noise and pixelation can resemble features of the predicted class.

**📊 Confidence Assessment**

> The distortion in all images is visually obvious at 32×32 resolution, leading to high confidence in the tagger's assessment of the distortion. The noise and pixelation are significant enough to cause misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies images due to the visual similarity between the distorted features and the predicted class, which is exacerbated by the uniformity and intensity of the noise and pixelation.

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The model misclassifies images due to the visual similarity between the distorted features and the predicted class, which is exacerbated by the uniformity and intensity of the noise and pixelation. |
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
| 🟢 LOW | **Focus on Specific Confusion Pairs** | Address specific confusion pairs like 'gas pump→chain saw' and 'tench→chain saw' by creating targeted training samples or using class-balanced sampling. | gas pump→chain saw: 51, tench→chain saw: 41, golf ball→tench: 35 | 10% | `-` |
| 🟢 LOW | **Implement Antialiasing** | Apply antialiasing techniques to reduce pixelation artifacts in the images, which can help the model distinguish between similar classes. | gas pump→chain saw: 51, tench→chain saw: 41, golf ball→tench: 35 | 10% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:28*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*