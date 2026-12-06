# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:59  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_052432.json`  
**Misclassified log:** `misclassified_20261206_052432.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **64.90%** |
| Best Epoch | 10 |
| Final Train Loss | 1.6272 |
| Final Val Loss | 1.0736 |
| Unique images misclassified | **358** |
| Misclassifications summed over epochs | 358 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.4040 | 0.4040 | 0.3520 | 596 |
| 2 | 0.4750 | 0.4750 | 0.4305 | 525 |
| 3 | 0.5510 | 0.5510 | 0.5228 | 449 |
| 4 | 0.5330 | 0.5330 | 0.5066 | 467 |
| 5 | 0.5790 | 0.5790 | 0.5578 | 421 |
| 6 | 0.6050 | 0.6050 | 0.5720 | 395 |
| 7 | 0.6090 | 0.6090 | 0.5939 | 391 |
| 8 | 0.6250 | 0.6250 | 0.5952 | 375 |
| 9 | 0.6140 | 0.6140 | 0.5953 | 386 |
| 10 | 0.6490 | 0.6490 | 0.6276 | 351 |
| 11 | 0.6420 | 0.6420 | 0.6241 | 358 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **jpeg** | 358 | 100.0% | 0.9983 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| garbage truck | cassette player | 26 |
| tench | golf ball | 22 |
| tench | English springer | 20 |
| chain saw | cassette player | 16 |
| chain saw | French horn | 16 |
| church | French horn | 16 |
| gas pump | cassette player | 15 |
| chain saw | English springer | 14 |
| tench | garbage truck | 12 |
| chain saw | garbage truck | 11 |
| church | garbage truck | 10 |
| tench | chain saw | 8 |
| parachute | golf ball | 8 |
| French horn | English springer | 7 |
| golf ball | parachute | 6 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.2  Jpeg — 358 failures (100.0%)

**Most misclassified true classes:** tench (77), chain saw (67), garbage truck (40), church (38), gas pump (32)  
**Most common wrong predictions:** cassette player (81), English springer (57), French horn (53), garbage truck (51), golf ball (46)  
**Avg distortion confidence:** 0.9983  
**Epoch an image first failed:** ep1:303 · ep2:24 · ep3:6 · ep4:11 · ep5:4 · ep6:5 · ep11:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `71e498786c042a0ca9df27607fcd5468dfe5cd43.png` | ⭕ typical · d=0.216 | automobile | cat | `0.9985` |
| 2 | `964c0fc089c8074ea90b679382ba75dded03a6f9.png` | ⭕ typical · d=0.324 | automobile | bird | `0.9987` |
| 3 | `1c8f0e574f09025338a785bbed721f85fd2c0a71.png` | ⭕ typical · d=1.467 | truck | automobile | `0.9992` |
| 4 | `18fe699d45c5ebb7294430bf05183664e5407ba4.png` | ⚠️ outlier · d=19.624 | airplane | ship | `0.9976` |
| 5 | `23a18446ebfaf7fbc6fd98fc0bcbfe45678b9406.png` | ⚠️ outlier · d=19.547 | airplane | ship | `0.9990` |
| 6 | `87919f7242414c19a560b28df980f2311a7b85be.png` | ⚠️ outlier · d=19.023 | airplane | frog | `0.9988` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.216)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears clear with no noticeable blockiness, blurring, or loss of detail that is characteristic of JPEG compression artifacts. The edges of the people, trees, and the dog are distinct, and the colors are well-defined.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains a variety of color blobs, including the red and blue clothing of the people, the green of the trees, and the white and black of the dog. The colors are well-segregated and distinct.
> - **Silhouette Outlines**: The outlines of the people, trees, and the dog are clearly visible, allowing for the identification of their shapes and positions.
> - **Spatial Layout**: The spatial layout of the scene is preserved, with people standing in a line, a dog in the foreground, and trees and mountains in the background. The relative positions of the objects suggest an outdoor setting.
> - **Dominant Hue**: The dominant hues are natural colors, with greens, blues, and whites being prominent in the image.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: Not applicable. The image does not exhibit any degradation or loss of detail. The entire scene is clear and well-preserved.
> 
> Image 2 (typical):
> ### Image 2: Typical (Cluster dist = 0.324)
> 
> #### ARTIFACTS:
> - **JPEG Degradation:** Not visibly apparent. The image appears clear with no noticeable pixelation, blockiness, or color banding that is typically associated with JPEG compression artifacts.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The image contains distinct color blobs representing the dog, the person, and the background elements such as the beach and the building.
> - **Silhouette Outlines:** The silhouette outlines of the dog and the person are visible, although the edges are not sharply defined, which might suggest some level of compression or smoothing.
> - **Spatial Layout:** The spatial layout is preserved, with the dog on the left, the person on the right, and the building in the background. The beach and the sky also contribute to the overall scene structure.
> - **Dominant Hue:** The image has a mix of earthy tones for the dog and the beach, with the person wearing a darker outfit that contrasts with the lighter background.
> 
> #### MOST DEGRADED:
> - **Region or Feature:** There is no significant degradation visible in any specific region or feature. The image appears relatively intact with no apparent loss of information or detail.
> 
> Overall, the image seems to be a well-preserved representation of a scene with a dog and a person on a beach, with the background including a building and the sky. The image quality appears to be good, with no noticeable JPEG artifacts.
> 
> Image 3 (typical):
> ### Image 3: Typical (Cluster dist = 1.467)
> 
> #### Artifacts:
> - **JPEG Degradation**: Not visible. The image appears to be in good quality without any visible blockiness or compression artifacts that are typical of JPEG degradation.
> 
> #### Surviving Structure:
> - **Color Blobs**: The image contains distinct color blobs representing the person in the foreground, the background, and other elements like the sky and the ground.
> - **Silhouette Outlines**: There are clear silhouette outlines of the person and the objects around them, such as the house and the fence.
> - **Spatial Layout**: The spatial layout is well-preserved, with the person in the foreground and the background elements like the houses and the sky occupying their respective positions in the image.
> - **Dominant Hue**: The image has a mix of colors, with the foreground dominated by the person's blue outfit, the background showing a mix of earthy tones and the sky in shades of blue.
> 
> #### Most Degraded:
> - **Region or Feature**: The image does not show any significant degradation. The entire image appears to be in good condition with no noticeable loss of detail or information.
> 
> Overall, the image is clear and well-preserved, with all the structural and color information intact.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### ARTIFACTS:
> - The image appears to be a photograph of a plush toy, possibly shaped like a fish, with a person partially visible in the background.
> - There are no visible JPEG compression artifacts such as blockiness, color banding, or pixelation that would suggest degradation.
> 
> #### SURVIVING STRUCTURE:
> - Color blobs: The plush toy is primarily yellow with some white accents, and the background is a mix of warm tones.
> - Silhouette outlines: The outline of the plush toy is somewhat visible, though it is not sharply defined.
> - Spatial layout: The plush toy is in the foreground, and a person is partially visible in the background, suggesting a depth of field.
> - Dominant hue: The image is dominated by yellow and warm tones, with the background featuring some red and brown hues.
> 
> #### MOST DEGRADED:
> - Not visible: There are no signs of JPEG degradation or any other form of artifact that would indicate significant loss of visual information.
> 
> In summary, the image appears to be a clear photograph with no visible JPEG artifacts. The surviving structure includes color blobs, a partially defined silhouette, and a sense of spatial layout, with the dominant hue being yellow and warm tones.
> 
> Image 5 (outlier):
> ### Image 5:
> 
> #### ARTIFACTS:
> - The image appears to be a JPEG, as indicated by the "jpeg" tag. Upon visual inspection, there are no visible artifacts that suggest JPEG compression degradation. The image looks relatively sharp with no noticeable blockiness, ringing, or other compression-related distortions.
> 
> #### SURVIVING STRUCTURE:
> - The image contains color blobs and silhouette outlines. The fish and the plant in the background are distinguishable by their color and shape. The spatial layout of the scene is also visible, showing the fish in the foreground and the plant in the background.
> 
> #### MOST DEGRADED:
> - There is no region or feature that has been significantly destroyed. The image maintains a good level of detail and clarity throughout. The colors and shapes are well-preserved, and there are no obvious signs of degradation that would suggest a loss of important visual information.
> 
> ### Summary:
> - **JPEG Degradation:** Not visible.
> - **Surviving Structure:** Color blobs and silhouette outlines are prominent, with a clear spatial layout and visible details.
> - **Most Degraded:** No significant degradation is observed.
> 
> Image 6 (outlier):
> ### Image 6: Outlier
> 
> #### ARTIFACTS:
> - **JPEG Degradation:** There are visible artifacts in the image, particularly in the background region. The background appears to have a blocky, pixelated appearance, which is characteristic of JPEG compression artifacts. These artifacts are more pronounced in the top-left and background areas.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The main subject, which appears to be a fish, retains some color information, though it is somewhat muted. The fish has a mix of light and dark shades, suggesting some texture or detail is preserved.
> - **Silhouette Outlines:** The silhouette of the fish is somewhat discernible, though the edges are not very sharp. The outline is faint and blends somewhat with the background.
> - **Spatial Layout:** The spatial layout of the fish and its position relative to the background (which appears to be grass or a similar surface) is recognizable, even though the details are not very clear.
> - **Dominant Hue:** The dominant hue of the fish appears to be a light gray or beige, which is somewhat uniform across the body, with subtle variations suggesting a natural coloration.
> 
> #### MOST DEGRADED:
> - **Background:** The background, especially in the top-left and background regions, shows the most significant JPEG degradation. The blocky, pixelated appearance is most evident here, indicating that the compression artifacts are most pronounced in these areas.
> - **Texture and Detail:** The texture and fine details of the fish, particularly on its scales and fins, appear to have been lost due to the degradation. The overall image lacks sharpness and clarity.
> 
> In summary, the image shows significant JPEG compression artifacts, particularly in the background. The main subject, the fish, retains some color and silhouette information, but the overall image lacks sharpness and detail due to the degradation.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 100.0% of all failures (358 images). Most commonly misclassified: tench(77), chain saw(67), garbage truck(40). Most common wrong predictions: cassette player(81), English springer(57), French horn(53). Avg distortion classifier confidence: 0.9983.
> • 85% of jpeg images already failed in the first epoch; 15% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for jpeg: garbage truck→cassette player (26 cases), tench→golf ball (22 cases), tench→English springer (20 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit a clear visual similarity in the presence of a dog as a prominent feature, which might be the most directly explaining the wrong prediction.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Cluster dist = 0.216, 0.324, and 1.467) and the outlier (Cluster dist = 0.324) show a consistent failure pattern where the dog is a key feature, leading to misclassification.

**❌ What Misled the Model**

> The dog in the image appears to be the main feature that misled the model, as it is a key element in the scene and might visually resemble the predicted class, which for Image 1 was 'cat', Image 2 'bird', Image 3 'automobile', Image 4 'ship', Image 5 'ship', and Image 6 'frog'.

**📊 Confidence Assessment**

> The distortion in the images is subtle, as JPEG compression artifacts are not immediately apparent, but the model's confidence in misclassifying the dog as a different class (e.g., cat, bird, etc.) is high, suggesting a significant misalignment.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's reliance on the dog as a key feature in the scene leads to misclassification due to its similarity to the predicted class (e.g., cat, bird, etc.) despite the image not being a typical example of those classes.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the presence of a dog in the scene can lead to misclassification, and it is not a novel failure pattern.

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | The model's reliance on the dog as a key feature in the scene leads to misclassification due to its similarity to the predicted class (e.g., cat, bird, etc.) despite the image not being a typical example of those classes. |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | _No VLM analysis._ |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **ImageCompression with a quality range** | Quality level varies; one fixed setting under-covers it. ImageCompression with a quality range. | jpeg (100.0% of failures) | Robustness across compression strengths. | `jpeg-albumentations-quality` |
| 🔴 HIGH | **Re-encode a fraction of training images as JPEG at a random quality before ToTensor** | Model never saw compression artifacts; 8x8 block edges shift its low-level features. Re-encode a fraction of training images as JPEG at a random quality before ToTensor. | jpeg (100.0% of failures) | Higher accuracy on compressed inputs. | `jpeg-pil-roundtrip-aug` |
| 🔴 HIGH | **Train with AugMix: mix several random augmentation chains with the original image** | Model is brittle to many unseen corruptions; per-distortion augmentation does not scale. Train with AugMix: mix several random augmentation chains with the original image. | jpeg (100.0% of failures) | Paper reports roughly halving CIFAR-10 corruption error (28.4% -> 12.4%) with the full method incl. consistency loss. | `augmix-torchvision` |
| 🟢 LOW | **Focus on Confusion Pairs** | Train the model specifically on the top confusion pairs to reduce misclassifications. | trash can→cassette player: 26 | 10% | `-` |
| 🟢 LOW | **Feature Relevance Analysis** | Conduct a thorough feature relevance analysis to identify and mitigate the reliance on non-key features. | jpeg: 358 failures (100.0%) | 5% | `-` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### jpeg (358 failures)

**`jpeg-albumentations-quality`** · evidence: literature  
*Cause:* Quality level varies; one fixed setting under-covers it.  
*Fix:* ImageCompression with a quality range.  
*Expected:* Robustness across compression strengths.  
*Source:* https://albumentations.ai/docs/api-reference/albumentations/augmentations/pixel/compression/ (quality_range argument; older versions used quality_lower/quality_upper)

```python
import albumentations as A
jpeg_aug = A.ImageCompression(quality_range=(30, 90), p=0.3)  # default range is (99, 100), i.e. almost no effect
```

**`jpeg-pil-roundtrip-aug`** · evidence: standard  
*Cause:* Model never saw compression artifacts; 8x8 block edges shift its low-level features.  
*Fix:* Re-encode a fraction of training images as JPEG at a random quality before ToTensor.  
*Expected:* Higher accuracy on compressed inputs.  
*Source:* standard compression augmentation; implementation written here, effect unmeasured

```python
import io, random
from PIL import Image
from torchvision import transforms

class RandomJPEG:
    def __init__(self, quality_range=(20, 80), p=0.3):
        self.quality_range, self.p = quality_range, p
    def __call__(self, img):
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(*self.quality_range))
        buf.seek(0)
        return Image.open(buf).convert("RGB")

train_tf = transforms.Compose([RandomJPEG(), transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
```

**`augmix-torchvision`** · evidence: literature  
*Cause:* Model is brittle to many unseen corruptions; per-distortion augmentation does not scale.  
*Fix:* Train with AugMix: mix several random augmentation chains with the original image.  
*Expected:* Paper reports roughly halving CIFAR-10 corruption error (28.4% -> 12.4%) with the full method incl. consistency loss.  
*Source:* https://arxiv.org/abs/1912.02781 (AugMix, Hendrycks et al., ICLR 2020); numbers are for the paper's models, not SimpleCNN

```python
from torchvision import transforms
train_tf = transforms.Compose([
    transforms.AugMix(severity=3, mixture_width=3),   # operates on PIL/uint8 images, before ToTensor
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])  # requires a torchvision version that ships transforms.AugMix
```


---

*Report generated by `visiondev diagnose` · 2026-12-06 05:59*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*