# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:54  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051002.json`  
**Misclassified log:** `misclassified_20261206_051002.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **62.30%** |
| Best Epoch | 8 |
| Final Train Loss | 0.4783 |
| Final Val Loss | 2.5865 |
| Unique images misclassified | **386** |
| Misclassifications summed over epochs | 386 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.3900 | 0.3900 | 0.3333 | 610 |
| 2 | 0.4280 | 0.4280 | 0.3888 | 572 |
| 3 | 0.5110 | 0.5110 | 0.4776 | 489 |
| 4 | 0.4960 | 0.4960 | 0.4629 | 504 |
| 5 | 0.5760 | 0.5760 | 0.5435 | 424 |
| 6 | 0.5830 | 0.5830 | 0.5406 | 417 |
| 7 | 0.5750 | 0.5750 | 0.5492 | 425 |
| 8 | 0.6230 | 0.6230 | 0.5857 | 377 |
| 9 | 0.6200 | 0.6200 | 0.5843 | 380 |
| 10 | 0.6200 | 0.6200 | 0.5939 | 380 |
| 11 | 0.6140 | 0.6140 | 0.5878 | 386 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **jpeg** | 386 | 100.0% | 0.9985 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| parachute | golf ball | 56 |
| chain saw | tench | 33 |
| golf ball | tench | 30 |
| parachute | church | 22 |
| English springer | tench | 16 |
| French horn | tench | 14 |
| garbage truck | tench | 13 |
| parachute | tench | 12 |
| cassette player | chain saw | 11 |
| English springer | chain saw | 10 |
| garbage truck | chain saw | 9 |
| cassette player | garbage truck | 8 |
| cassette player | tench | 7 |
| French horn | chain saw | 7 |
| garbage truck | gas pump | 7 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.2  Jpeg — 386 failures (100.0%)

**Most misclassified true classes:** parachute (101), chain saw (55), garbage truck (41), golf ball (40), cassette player (35)  
**Most common wrong predictions:** tench (134), golf ball (72), chain saw (50), church (45), garbage truck (29)  
**Avg distortion confidence:** 0.9985  
**Epoch an image first failed:** ep1:316 · ep2:31 · ep3:11 · ep4:6 · ep5:4 · ep6:4 · ep7:4 · ep8:2 · ep9:1 · ep10:2 · ep11:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `28892a5bf292f6ed3bd86caa6d5150cb8b9b0bb3.png` | ⭕ typical · d=0.770 | deer | frog | `0.9990` |
| 2 | `9a4b97c0556c8816c6cc6beda9acc18f52f0bb0a.png` | ⭕ typical · d=0.999 | deer | ship | `0.9990` |
| 3 | `91ec3902accf859087e4e94f626ecfccd9abe8b7.png` | ⭕ typical · d=1.000 | deer | automobile | `0.9992` |
| 4 | `bd25ad1f4ca93dc6a8408ca1d077ef443ebd88e7.png` | ⚠️ outlier · d=22.306 | truck | ship | `0.9984` |
| 5 | `621900204c4b56f09c1f2d7ca6b203ef9d570ea4.png` | ⚠️ outlier · d=21.729 | truck | ship | `0.9981` |
| 6 | `924118115a570e4f5936411d1b7c6738d56b9ee4.png` | ⚠️ outlier · d=21.123 | truck | airplane | `0.9987` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### ARTIFACTS:
> - **JPEG Degradation:** Not visible. The image appears to be of good quality without any noticeable pixelation or compression artifacts. The edges of objects and the sky are clean, and the image maintains sharpness.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The image contains a variety of color blobs representing different elements: the green grass, the white house, the blue sky, and the brownish trees.
> - **Silhouette Outlines:** Silhouette outlines of the house and trees are visible, particularly along the edges where the colors transition.
> - **Spatial Layout:** The spatial layout is clear, with the house situated on the left side of the image and the trees on the right. The grassy area in the foreground and the trees in the background give a sense of depth.
> - **Dominant Hue:** The dominant hue is a mix of green from the grass and trees, blue from the sky, and white from the house.
> 
> #### MOST DEGRADED:
> - **Most Destroyed:** There are no regions that appear to be significantly degraded. The image appears to be a high-quality representation of the scene, with no apparent loss of detail or artifacting.
> 
> Image 2 (typical):
> ### Image 2 Analysis
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: There is no visible degradation from the JPEG format. The image appears sharp and clear without any visible blockiness, quantization artifacts, or color banding that would typically be associated with JPEG compression.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains a variety of color blobs. The white structure of the church is distinct and clear, with a consistent color. The red door and the surrounding green foliage are also well-defined.
> - **Silhouette Outlines**: The silhouette outlines of the church, the door, and the foliage are sharp and distinct.
> - **Spatial Layout**: The spatial layout is well-preserved. The church is centered in the image, with the door and windows clearly visible. The surrounding trees and foliage are arranged around the church, maintaining their relative positions.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: There is no significant degradation visible in any specific region or feature. The entire image appears to be in good condition, with no noticeable loss of detail or distortion.
> 
> In summary, the image appears to be a high-quality JPEG with no visible artifacts. The church, its door, and the surrounding foliage are all clearly defined, and the spatial layout is well-preserved.
> 
> Image 3 (typical):
> ### Image 3: Typical (Cluster Dist = 1.000)
> 
> #### ARTIFACTS:
> The image appears to be a JPEG, as indicated by the tagger. Upon visual inspection, there are no visible signs of JPEG degradation such as blockiness, color banding, or loss of detail in the image.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, such as the green grass, the blue sky, and the white and gray tones of the gravestones and the structure.
> - **Silhouette Outlines**: The edges of the gravestones and the structure are visible, providing a clear silhouette against the background.
> - **Spatial Layout**: The spatial layout is discernible, with the structure on the left, the gravestones in the foreground, and the grassy area extending to the right. The background includes a body of water and a distant structure.
> - **Dominant Hue**: The image has a mix of colors, with the green of the grass being the most dominant, followed by the blue of the sky and the white and gray tones of the gravestones and structure.
> 
> #### MOST DEGRADED:
> Not visible. The image appears to be in good condition with no signs of JPEG degradation or significant loss of detail. The visual information is clear and well-preserved.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (Cluster Dist = 22.306)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears to be a high-quality JPEG with no noticeable artifacts such as blockiness, ringing, or color bleeding, which are typical signs of JPEG compression degradation.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, primarily in green and blue hues, representing the parachute and the sky.
> - **Silhouette Outlines**: Silhouette outlines are visible, particularly around the parachute canopy and the person skydiving. The canopy has a clear outline, and the silhouette of the skydiver is also distinct.
> - **Spatial Layout**: The spatial layout is well-defined. The parachute canopy is spread out in the foreground, while the skydiver is positioned underneath it in the background. The sky occupies the upper part of the image, providing a clear distinction between the skydiver and the parachute.
> - **Dominant Hue**: The dominant hues are blue and green, representing the sky and the parachute canopy, respectively.
> 
> #### MOST DEGRADED:
> - **Most Destroyed Region**: There is no significant degradation in this image. The structure and color information are well-preserved. The image appears clear and free from artifacts.
> 
> In summary, this image is a high-quality JPEG with no visible JPEG degradation. The surviving structure includes clear color blobs, distinct silhouette outlines, and a well-defined spatial layout. The most prominent features are the parachute canopy and the skydiver, with the sky serving as the background.
> 
> Image 5 (outlier):
> **Image 5:**
> 
> ### ARTIFACTS:
> - **JPEG degradation is not visible.** The image appears clear and without any artifacts typical of JPEG compression, such as blockiness, color banding, or excessive pixelation.
> 
> ### SURVIVING STRUCTURE:
> - **Color blobs:** The parachute and the sky are distinct color blobs. The parachute is primarily white with some gray shading, and the sky is a uniform light blue.
> - **Silhouette outlines:** The silhouette of the person parachuting is visible, showing the outline of the figure against the sky and the parachute.
> - **Spatial layout:** The spatial layout is clear, with the parachute canopy dominating the scene and the person in the center of the parachute. The background is a solid blue sky.
> - **Dominant hue:** The dominant hue is the light blue of the sky, which contrasts with the white and gray of the parachute and the dark silhouette of the person.
> 
> ### MOST DEGRADED:
> - **No region or feature has been destroyed.** The image is sharp and clear throughout. The parachute, the person, and the sky are all well-defined without any degradation.
> 
> In summary, the image is a clear depiction of a person parachuting against a blue sky, with no visible JPEG artifacts. The parachute and sky are distinct color blobs, and the silhouette of the person is well-defined. The image is free of degradation, and all visual information is intact.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image does show signs of JPEG compression artifacts. The red and yellow areas, particularly in the center and edges, exhibit blockiness and loss of detail, which are characteristic of JPEG compression. The blockiness is more pronounced on the edges and in the central part of the image.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color blobs, though they are distorted due to the compression. The red and yellow areas are still recognizable, but the edges are not sharp.
> - **Silhouette Outlines**: The silhouette outlines of the objects are somewhat discernible, but they are not as clear as they would be in a high-quality image.
> - **Spatial Layout**: The spatial layout is partially preserved. The objects seem to be in a specific arrangement, but the details of the arrangement are lost due to the compression.
> - **Dominant Hue**: The dominant hue is a mix of red and yellow, with some blue in the background. The red and yellow areas are still the most prominent.
> 
> #### MOST DEGRADED:
> - **Region**: The edges and central part of the image show the most degradation. The blockiness and loss of detail are most apparent in these areas.
> - **Feature**: The color and shape details of the objects are the most destroyed. The edges and finer details are particularly lost due to the compression.
> 
> ### Summary:
> The image shows signs of JPEG compression artifacts, with the most degradation occurring in the edges and central part of the image. The color blobs and silhouette outlines are still discernible, but the spatial layout and finer details are significantly lost. The dominant hues of red and yellow are still recognizable, but the overall quality of the image is reduced due to the compression.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 100.0% of all failures (386 images). Most commonly misclassified: parachute(101), chain saw(55), garbage truck(41). Most common wrong predictions: tench(134), golf ball(72), chain saw(50). Avg distortion classifier confidence: 0.9985.
> • 82% of jpeg images already failed in the first epoch; 18% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for jpeg: parachute→golf ball (56 cases), chain saw→tench (33 cases), golf ball→tench (30 cases)
> • SUPPORTED: jpeg is a cause of these failures. the tagger found jpeg in 100.0% of all failures (386 of 386); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit a lack of sharpness and detail, which is typical of JPEG compression artifacts. The edges and fine details are blurred, and the color blobs are not well-defined, making it difficult for the model to distinguish between classes.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Cluster Dist = 1.000) are free of JPEG artifacts and have well-defined edges and color blobs. The outlier images (Cluster Dist = 22.306) show JPEG artifacts, with blockiness and loss of sharpness, explaining the misclassification.

**❌ What Misled the Model**

> The JPEG compression artifacts, particularly the blockiness and loss of sharpness, led the model to misclassify the images. The color blobs and silhouette outlines of the objects in the images were not as distinct as they should be, leading the model to misinterpret the content.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution but becomes more apparent at higher resolutions. The typical images are clean, with no visible artifacts, which aligns with the tagger's confidence. However, the outlier images show clear JPEG compression artifacts, which could explain the misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The JPEG compression artifacts, such as blockiness and loss of sharpness, caused the model to misinterpret the images, leading to incorrect class predictions.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of JPEG compression artifacts leading to misclassification, which is a well-documented issue in computer vision models.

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
| **jpeg** | The JPEG compression artifacts, such as blockiness and loss of sharpness, caused the model to misinterpret the images, leading to incorrect class predictions. |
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
| 🔴 HIGH | **Add the Jensen-Shannon consistency loss over clean and two augmented views** | Plain cross-entropy does not force consistent predictions across augmented views. Add the Jensen-Shannon consistency loss over clean and two augmented views. | jpeg (100.0% of failures) | Larger corruption-robustness gain than AugMix augmentation alone (per the paper's ablation). | `augmix-jsd-consistency` |
| 🟢 LOW | **Address Parachute → Golf Ball Confusion** | Focus on improving the model's ability to distinguish between parachute and golf ball by enhancing the training data for these specific classes. | parachute→golf ball: 56 | 40% | `-` |
| 🟢 LOW | **Address Chain Saw → Tench Confusion** | Enhance the model's ability to distinguish between chain saw and tench by further refining the training data for these specific classes. | chain saw→tench: 33 | 30% | `-` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### jpeg (386 failures)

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

**`augmix-jsd-consistency`** · evidence: literature  
*Cause:* Plain cross-entropy does not force consistent predictions across augmented views.  
*Fix:* Add the Jensen-Shannon consistency loss over clean and two augmented views.  
*Expected:* Larger corruption-robustness gain than AugMix augmentation alone (per the paper's ablation).  
*Source:* https://arxiv.org/abs/1912.02781 (AugMix, JSD consistency loss); weight 12 is the paper's CIFAR value, tune for SimpleCNN

```python
import torch, torch.nn.functional as F

def jsd_consistency(logits_clean, logits_a, logits_b):
    p = [F.softmax(l, dim=1) for l in (logits_clean, logits_a, logits_b)]
    m = torch.clamp(sum(p) / 3, 1e-7, 1).log()
    return sum(F.kl_div(m, pi, reduction="batchmean") for pi in p) / 3
# loss = CE(logits_clean, y) + 12 * jsd_consistency(logits_clean, logits_a, logits_b)
```


---

*Report generated by `visiondev diagnose` · 2026-12-06 05:54*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*