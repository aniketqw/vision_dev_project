# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:27  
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
| 1 | `42e5a4ba21331d6b0df378edf09b5c68cc528555.png` | ⭕ typical · d=0.174 | airplane | cat | `0.9984` |
| 2 | `7654c9248e27b36c671ddb5ff452d7a820dab6ce.png` | ⭕ typical · d=1.042 | cat | frog | `0.9987` |
| 3 | `6ce59a71f5ea736166a36eb2bbb3627977473657.png` | ⭕ typical · d=1.382 | automobile | cat | `0.9985` |
| 4 | `3d219cd52de1658a41896416352470c1aa84e711.png` | ⚠️ outlier · d=18.326 | airplane | frog | `0.9988` |
| 5 | `4b3d55016618ce9411509ea3be29950f7add809d.png` | ⚠️ outlier · d=18.130 | airplane | cat | `0.9983` |
| 6 | `7c76f19a3b6757cb01bca36e645932c631ddc308.png` | ⚠️ outlier · d=17.507 | automobile | cat | `0.9988` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### ARTIFACTS:
> The image appears to have some degradation, but it is not clear if this is due to noise or an intentional effect. The image is pixelated, which could be an artifact of low resolution or compression. There are no distinct color blobs or clear silhouette outlines that would typically be associated with noise. Instead, the image looks like it might be intentionally stylized or filtered, possibly to achieve an artistic effect.
> 
> #### SURVIVING STRUCTURE:
> If we assume that the image was originally more detailed, the surviving structure might include some spatial layout and dominant hues. The image seems to have a mix of light and dark areas, suggesting that there might have been some texture or pattern in the original image. However, the pixelation obscures any clear details.
> 
> #### MOST DEGRADED:
> The most degraded region appears to be the overall image quality. The pixelation is quite pronounced, making it difficult to discern any specific features or structures. The degradation seems to be uniform across the image, rather than localized to specific regions.
> 
> In summary, the image is pixelated and lacks clear details, making it challenging to identify any specific surviving structure or artifacts. It is not possible to confidently determine if this is due to noise or another form of degradation.
> 
> Image 2 (typical):
> ### Image 2: Typical (cluster dist = 1.042)
> 
> #### ARTIFACTS:
> - **Noise Degradation**: The image shows visible noise degradation. The entire image appears pixelated and lacks clear structure or distinct regions. The pixel values seem to fluctuate randomly, which is typical of noise.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are no discernible color blobs. The image is dominated by a mix of dark and light gray tones, which appear evenly distributed.
> - **Silhouette Outlines**: No clear silhouette outlines are visible. The image lacks any strong contrast that would suggest the presence of distinct objects or shapes.
> - **Spatial Layout**: The spatial layout is not clear. The image does not exhibit any recognizable spatial arrangement or pattern.
> - **Dominant Hue**: The dominant hue is a mix of dark and light gray, with no single hue standing out as dominant.
> 
> #### MOST DEGRADED:
> - **Entire Image**: The entire image is most degraded. The noise is uniformly distributed across the image, making it difficult to identify any coherent features or structures. The pixel values seem to fluctuate randomly, and there are no clear regions that stand out as more or less degraded.
> 
> ### Summary:
> The image is heavily degraded by noise, with the entire image showing random fluctuations in pixel values. There are no clear color blobs, silhouette outlines, or spatial layouts. The noise is uniformly distributed, making it challenging to discern any coherent structure or feature.
> 
> Image 3 (typical):
> ### Image 3: Artifacts and Surviving Structure
> 
> **ARTIFACTS:**
> - The image exhibits significant pixelation and a lack of fine detail, which are indicative of noise degradation. The edges and finer details of the objects in the image are not clearly discernible, and the overall image appears blocky and blurry.
> 
> **SURVIVING STRUCTURE:**
> - Despite the heavy pixelation, the general spatial layout and the presence of distinct shapes can still be observed. The image appears to contain a scene with a dog lying down and a person standing or sitting in the background. However, the finer details and textures, such as fur patterns on the dog and facial features of the person, are not visible.
> 
> **MOST DEGRADED:**
> - The image is most degraded in the center and edges. The blocky, pixelated appearance is most pronounced in these areas, making it difficult to discern specific features or details. The center of the image, which likely includes the dog, shows the most significant loss of detail.
> 
> In summary, the image has been heavily degraded by noise, making it challenging to identify specific features or details. The general spatial layout and the presence of shapes can still be recognized, but finer details are lost.
> 
> Image 4 (outlier):
> ### ARTIFACTS:
> The image appears to be heavily degraded, with visible noise. The noise is not uniform across the image but seems to be concentrated in certain areas, particularly around the edges and in the background. The noise is characterized by small, white, pixelated spots scattered throughout the image, which obscure the finer details of the scene.
> 
> ### SURVIVING STRUCTURE:
> - **Color blobs**: The image retains some color information, although the colors are distorted due to the noise. The man's skin tone and the colors of the fish and the background vegetation are still recognizable, though they are mottled and less distinct.
> - **Silhouette outlines**: The outlines of the man's face and the fish are still somewhat discernible, although they are not as sharp as they would be in a clear image.
> - **Spatial layout**: The spatial layout of the scene is recognizable. The man is holding the fish, and the background includes vegetation and possibly a body of water.
> 
> ### MOST DEGRADED:
> The most degraded region is the background and the edges of the image. The noise is more pronounced in these areas, making it difficult to discern specific details. The edges of the man and the fish are also heavily impacted, with the noise obscuring finer details that would help in identifying the objects more clearly.
> 
> In summary, the image is heavily degraded with visible noise, particularly around the edges and in the background. The surviving structure includes recognizable color blobs, silhouette outlines, and the spatial layout of the scene, but the noise significantly hinders the clarity and detail of the image.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 18.130)
> 
> #### ARTIFACTS:
> - **Noise Degradation:** Yes, noise degradation is visible in this image. The artifacts appear as random, small, and pixelated distortions scattered throughout the image. These artifacts are not uniform across the image but are more concentrated in certain areas, particularly around the edges and in the background regions.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The main subject, a person holding a fish, is still recognizable despite the noise. The colors of the person's clothing and the fish are distinguishable, although the edges and finer details are lost.
> - **Silhouette Outlines:** The general outline of the person and the fish is discernible. The edges of the person's body and the fish are somewhat recognizable.
> - **Spatial Layout:** The spatial layout of the scene is still apparent. The person is holding the fish, and the background with trees is distinguishable.
> 
> #### MOST DEGRADED:
> - **Edges and Background:** The edges of the person and the fish are the most degraded regions. The fine details and textures are lost, making it difficult to distinguish the edges sharply. The background, particularly in the top-left and top-right areas, also shows significant noise, making it harder to identify any specific details.
> 
> Image 6 (outlier):
> ### Image 6 Analysis
> 
> #### ARTIFACTS:
> - The image is clearly not noise. The degradation is visible but not due to noise. The image appears to have been heavily processed or altered, resulting in a pixelated and distorted appearance.
> 
> #### SURVIVING STRUCTURE:
> - The image retains a recognizable silhouette of a dog. The color blobs, such as the black and white fur, are still distinguishable. The spatial layout of the dog's features, like the head, body, and tail, can be inferred. The dominant hues (black, white, and shades of brown) are preserved, though they appear fragmented due to the processing.
> 
> #### MOST DEGRADED:
> - The most degraded region is the edges and finer details of the dog's fur. The edges are blurred and the finer details are lost, making it challenging to discern specific features like the eyes, nose, and mouth. The background, which appears to be a plain surface, is also less distinct, but the overall structure is still recognizable as a dog.

#### 🔧 Verification Tool Results

> • Noise accounts for 100.0% of all failures (545 images). Most commonly misclassified: parachute(85), cassette player(75), gas pump(72). Most common wrong predictions: chain saw(258), tench(106), garbage truck(70). Avg distortion classifier confidence: 0.9985.
> • 71% of noise images already failed in the first epoch; 29% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: gas pump→chain saw (51 cases), tench→chain saw (41 cases), golf ball→tench (35 cases)
> • SUPPORTED: noise is a cause of these failures. the tagger found noise in 100.0% of all failures (545 of 545); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Pixelation and noise degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical images are heavily degraded by pixelation and noise, which makes it challenging to identify the original content. The outlier images, while still heavily degraded, have additional processing or altered features that make the misclassification more apparent.

**❌ What Misled the Model**

> The surviving structure in the images, such as the silhouette outlines of the dog and the person holding the fish, resemble the features of the predicted classes (e.g., a dog for Image 6 and a fish for Image 4).

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, but the tagger's confidence is high due to the presence of recognizable features that align with the predicted class.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model is misled by the surviving structure of the images, which resemble the features of the predicted class, despite the heavy degradation.

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The model is misled by the surviving structure of the images, which resemble the features of the predicted class, despite the heavy degradation. |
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:27*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*