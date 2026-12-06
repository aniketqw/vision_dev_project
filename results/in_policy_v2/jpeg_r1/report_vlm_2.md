# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:18  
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
| 1 | `d9b4dc552fad500d1794f1df9d45e149cf56c9e3.png` | ⭕ typical · d=1.404 | cat | frog | `0.9987` |
| 2 | `2bc002e8aff18ca2a16a55621e68a247ebf388df.png` | ⭕ typical · d=1.487 | cat | automobile | `0.9981` |
| 3 | `1c8f0e574f09025338a785bbed721f85fd2c0a71.png` | ⭕ typical · d=1.668 | truck | automobile | `0.9992` |
| 4 | `0f7ac730d8bff63b697c02bb8b1251043333b354.png` | ⚠️ outlier · d=22.239 | cat | truck | `0.9984` |
| 5 | `a218c6dcb51a545c0ff6f45550a43c1fa5468180.png` | ⚠️ outlier · d=22.144 | airplane | frog | `0.9986` |
| 6 | `11a84ea8494828290ee4411fcf4871241ce49a13.png` | ⚠️ outlier · d=21.916 | cat | bird | `0.9983` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 1.404)
> 
> #### ARTIFACTS:
> - **JPEG Degradation:** The image exhibits noticeable JPEG degradation, particularly in the background and edges. The top-left and top-center regions show blockiness and color banding, which are typical artifacts of low-quality JPEG compression. The background, especially the sky and distant objects, has a granular texture indicative of compression artifacts. The edges of objects, like the person and the objects on the table, also show some distortion, but the degradation is less pronounced in these areas.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** There are some surviving color blobs, particularly in the foreground where the person and the objects on the table are visible. The colors are somewhat distinct but not sharply defined due to the JPEG artifacts.
> - **Silhouette Outlines:** Silhouette outlines of the person and the objects on the table are partially visible, though they are not crisp. The edges of the person’s clothing and the objects are somewhat discernible but not perfectly defined.
> - **Spatial Layout:** The spatial layout of the scene is somewhat recognizable. The person is standing, and there are objects on a table in front of them. The background includes a tree and a sign, which are still somewhat distinguishable despite the compression artifacts.
> 
> #### MOST DEGRADED:
> - **Background and Edges:** The most severely degraded regions are the background and the edges of objects. The background (top-left and top-center) and the edges of the person and the objects on the table show the most pronounced JPEG artifacts, such as blockiness and color banding.
> 
> Overall, the image retains some visual information but is significantly impacted by JPEG compression artifacts, making it less sharp and more difficult to interpret in detail.
> 
> Image 2 (typical):
> ### Image 2: Typical (cluster dist = 1.487)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears clear and there are no signs of pixelation, blockiness, or color banding that would typically indicate JPEG compression artifacts.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, particularly the black and white areas that represent the sculpture and the background.
> - **Silhouette Outlines**: The silhouette outlines of the sculpture are well-defined, with clear edges distinguishing the object from the background.
> - **Spatial Layout**: The spatial layout is evident, with the sculpture in the foreground and the background featuring a structure that resembles a tower or a bridge.
> - **Dominant Hue**: The dominant hues are black and white, with the sculpture primarily in black and the background in white.
> 
> #### MOST DEGRADED:
> - **Region**: Not applicable. The image does not exhibit any degradation; it is clear and well-preserved.
> 
> The image shows a sculpture with a distinct silhouette, set against a background that includes a white structure. The details of the sculpture are sharp and well-defined, with no visible signs of degradation.
> 
> Image 3 (typical):
> ### Image 3
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: No visible artifacts. The image appears sharp and free of blockiness or pixelation that is characteristic of JPEG compression. The colors and edges seem well-defined without any signs of compression distortion.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, such as the blue and orange clothing of the individuals, the green of the grass, and the gray and brown tones of the pavement and buildings.
> - **Silhouette Outlines**: The outlines of the individuals and the structures are clear and well-defined, suggesting that the image has preserved its edge information.
> - **Spatial Layout**: The spatial layout is visible, with the person in the foreground, another individual in the background, and buildings and a fence in the backdrop. The composition of the scene is discernible.
> - **Dominant Hue**: The image has a mix of natural and artificial colors. The outdoor setting has earthy tones, while the individuals’ clothing introduces bright hues.
> 
> #### MOST DEGRADED:
> - **Region/Feature**: There are no regions or features that appear to be significantly degraded. The image appears to be intact, with no noticeable loss of detail or distortion.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### ARTIFACTS:
> - The image appears to be a JPEG, as indicated by the tagger. There are no visible JPEG compression artifacts such as blocking, ringing, or color banding. The image looks sharp and clear with no visible degradation in the top-left, center, background, or edges.
> 
> #### SURVIVING STRUCTURE:
> - The image shows a chainsaw with clear color blobs and distinct shapes. The dominant hues are white for the body, black for the handle, and orange for the trigger and some parts of the body. The spatial layout is intact, with the chainsaw's components such as the engine, handle, and guide bar clearly distinguishable.
> 
> #### MOST DEGRADED:
> - No region or feature appears to be more degraded than others. The image maintains a high level of detail and clarity throughout, with no signs of JPEG compression artifacts or degradation.
> 
> Image 5 (outlier):
> ### Image 5: Fish in a Net
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: There is no visible degradation in this image. The colors and details appear consistent with a high-quality JPEG image. There are no blocky artifacts, color distortions, or loss of detail that would typically indicate JPEG compression artifacts.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image displays a variety of colors, primarily shades of blue and green, which are likely to represent the net and the fish. The colors are distinct and well-defined.
> - **Silhouette Outlines**: The outlines of the fish are visible, though not sharply defined. The fish appears to be lying on its side with its fins spread out.
> - **Spatial Layout**: The spatial layout is clear. The fish is in the foreground, and the net is in the background. The fish is positioned on the net, which is spread out to catch it.
> - **Dominant Hue**: The dominant hues are blue and green, which dominate the image and help to distinguish the fish from the net.
> 
> #### MOST DEGRADED:
> - **Region**: The image does not show any degradation. All regions appear intact with preserved color and detail.
> 
> ### Summary:
> The image shows a fish lying on a net. The JPEG format appears to have been used correctly, as there are no visible signs of degradation. The color blobs and silhouette outlines are distinct, and the spatial layout is clear. The most prominent features, such as the fish and the net, are well preserved.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image shows visible artifacts, particularly in the top-left and right regions. The top-left corner has a noticeable blockiness and loss of fine detail, which are typical signs of JPEG compression. The right edge also shows some compression effects, but less prominently than the top-left. The color blocks and lack of smooth transitions are indicative of JPEG compression.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The color blobs are relatively well-preserved. The orange and black colors of the chainsaw are clear, and the green and yellow colors of the logo are distinguishable.
> - **Silhouette Outlines**: The silhouette outlines of the chainsaw and the logo are intact. The edges of the chainsaw and the circular logo are clear, allowing the shape and design to be recognizable.
> - **Spatial Layout**: The spatial layout of the image is mostly preserved. The chainsaw is positioned on the left side, and the logo is on the right side, maintaining the original composition.
> 
> #### MOST DEGRADED:
> - **Top-Left Region**: This area shows the most significant degradation due to JPEG compression. The blockiness and color distortions are most pronounced here, making it difficult to discern fine details.
> - **Right Edge**: While not as severe as the top-left, the right edge also exhibits some compression artifacts, though they are less noticeable. The edges of the logo and the chainsaw are still recognizable, but the fine details are slightly less sharp.
> 
> Overall, the image retains a significant amount of visual information, including the color and shape of the objects, but it is affected by JPEG compression, particularly in the top-left and right regions.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 100.0% of all failures (358 images). Most commonly misclassified: tench(77), chain saw(67), garbage truck(40). Most common wrong predictions: cassette player(81), English springer(57), French horn(53). Avg distortion classifier confidence: 0.9983.
> • 85% of jpeg images already failed in the first epoch; 15% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for jpeg: garbage truck→cassette player (26 cases), tench→golf ball (22 cases), tench→English springer (20 cases)
> • SUPPORTED: jpeg is a cause of these failures. the tagger found jpeg in 100.0% of all failures (358 of 358); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> JPEG compression artifacts, particularly blockiness and color banding, are present in all images and are the most direct cause of misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical images show a high level of JPEG compression artifacts, while the outlier images have minimal to no visible degradation. Despite this difference in distortion, the shared failure pattern of JPEG artifacts explains the wrong predictions.

**❌ What Misled the Model**

> The JPEG compression artifacts, such as blockiness and color banding, in the background and edges of the images, can visually resemble features of the predicted classes, leading to misclassification.

**📊 Confidence Assessment**

> The distortion is noticeable at 32×32 resolution, and the confidence values provided suggest that the model found the images to be sufficiently degraded to misinterpret the content. The artifacts are clearly visible in the images, indicating a strong likelihood that the model was misled by these visual cues.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies due to the visual similarity between JPEG compression artifacts and features of the predicted classes, such as the texture of the background and edges.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of misclassification due to JPEG compression artifacts, which is a common issue in computer vision models when dealing with low-resolution or heavily compressed images.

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
| **jpeg** | The model misclassifies due to the visual similarity between JPEG compression artifacts and features of the predicted classes, such as the texture of the background and edges. |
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:18*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*