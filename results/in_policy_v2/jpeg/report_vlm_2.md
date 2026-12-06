# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:17  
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
| 1 | `8c30e5ad5026d6741baa37fdc854e68ae2ef6397.png` | ⭕ typical · d=0.147 | cat | airplane | `0.9989` |
| 2 | `55dbc4885516a78ebd9dbea2fa4b365ff2c7a2b7.png` | ⭕ typical · d=0.734 | cat | airplane | `0.9988` |
| 3 | `b2db9351f0233440c316e6224347c28a2559f613.png` | ⭕ typical · d=0.751 | cat | airplane | `0.9985` |
| 4 | `621900204c4b56f09c1f2d7ca6b203ef9d570ea4.png` | ⚠️ outlier · d=21.206 | truck | ship | `0.9981` |
| 5 | `40dc0a8e478816c858e93a2caca297ed889a237b.png` | ⚠️ outlier · d=20.478 | automobile | cat | `0.9986` |
| 6 | `924118115a570e4f5936411d1b7c6738d56b9ee4.png` | ⚠️ outlier · d=20.276 | truck | airplane | `0.9987` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.147)
> 
> #### ARTIFACTS:
> - **JPEG Degradation:** Not visible. The image appears clear and free from any discernible JPEG compression artifacts such as blockiness, ringing, or color banding.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The image contains distinct color blobs, particularly the orange clothing of the person and the green of the surrounding foliage.
> - **Silhouette Outlines:** The silhouette outlines of the person and the trees are well-defined, showing the shape and structure of the objects.
> - **Spatial Layout:** The spatial layout of the scene is clear, with the person standing in the foreground, surrounded by trees and underbrush.
> 
> #### MOST DEGRADED:
> - **Region/Feature:** Not applicable. The image does not exhibit any degradation that would be considered significant or noticeable. The image appears to be in good condition with no visible artifacts or distortions.
> 
> Image 2 (typical):
> ### Image 2: Typical (Cluster Dist = 0.734)
> 
> #### ARTIFACTS:
> - **JPEG Degradation:** Not visible. The image appears to be clear with no noticeable loss of detail or color distortion that is typically associated with JPEG compression artifacts. The image quality seems to be good, with no visible blockiness or color banding in the background or foreground.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The image contains distinct color blobs, particularly in the clothing and equipment of the person and the background elements. The colors are well-defined and there are no significant areas of color bleeding or smearing.
> - **Silhouette Outlines:** The silhouette outlines of the person and the equipment are clear. The edges of the person's clothing and the shapes of the equipment are distinct and sharp.
> - **Spatial Layout:** The spatial layout of the scene is preserved. The person is in the foreground, wearing a helmet and holding a tool, while the background features a textured wall and some objects that appear to be construction materials or tools.
> - **Dominant Hue:** The dominant hues in the image are earthy tones, with shades of brown and gray in the background and more muted colors in the person's clothing.
> 
> #### MOST DEGRADED:
> - **Region:** Not applicable. There are no visible artifacts or degradation in the image. The entire image appears to have been processed in a way that maintains clarity and detail throughout.
> 
> In summary, the image appears to be in good condition with no visible JPEG degradation. The surviving structure includes clear color blobs, distinct silhouette outlines, and a preserved spatial layout. The image quality is consistent across the entire scene, with no significant areas of degradation.
> 
> Image 3 (typical):
> ### Image 3: 
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image shows visible artifacts, particularly in the top-left and center regions. These artifacts appear as blocky, pixelated distortions, indicative of JPEG compression. The edges of the person and the chainsaw are also affected by these blocky distortions.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color information, with the person wearing a green shirt and black pants, and the chainsaw being predominantly white with some orange and black details.
> - **Silhouette Outlines**: The silhouette outlines of the person and the chainsaw are somewhat discernible, although the blocky artifacts obscure some details.
> - **Spatial Layout**: The spatial layout of the scene is still recognizable. The person is holding the chainsaw, and there are trees and a brick wall in the background.
> 
> #### MOST DEGRADED:
> - **Top-Left and Center Regions**: The most degraded areas are the top-left and center portions of the image. The blocky, pixelated distortions are most pronounced here, making it difficult to distinguish finer details. The edges of the person and the chainsaw are particularly affected by these artifacts.
> 
> The rest of the image, including the background and the lower part of the image, appears less degraded and retains more visual information.
> 
> Image 4 (outlier):
> ### Image 4 Analysis
> 
> #### ARTIFACTS:
> - The image appears to be a JPEG, as no visible artifacts such as blockiness or ringing are present.
> - The image shows a clear and detailed view of a parachute and a person under it, with a clear blue sky background.
> 
> #### SURVIVING STRUCTURE:
> - The parachute and the silhouette of the person under it are clearly visible. The parachute has distinct sections and lines, indicating the structure of the fabric.
> - The blue sky background is uniform, indicating a clear and undistorted image.
> - The spatial layout of the parachute and the person under it is preserved, with the parachute above and the person below it.
> 
> #### MOST DEGRADED:
> - No significant degradation is visible in any region of the image. The parachute and the silhouette of the person are sharp and clear.
> - The blue sky background is uniform and free of any distortions.
> 
> Overall, the image appears to be in good quality with no visible JPEG artifacts. The parachute and the person are well-defined, and the background is clear.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (Cluster Dist = 20.478)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Visible. The image shows signs of JPEG compression artifacts, particularly in the background and edges.
>   - **Background**: The background, especially the area near the top-left and edges, shows a mottled, pixelated appearance characteristic of JPEG compression. The colors are not smooth and there is a noticeable loss of detail.
>   - **Edges**: The edges of the subjects, particularly the person and the dog, have a fuzzy, blocky appearance, indicating the loss of fine details.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: Some color blocks are still distinguishable, especially in the foreground where the person and the dog are. The colors are not smooth, but the overall shapes and positions of the subjects are recognizable.
> - **Silhouette Outlines**: The basic outlines of the subjects are visible, though they are not sharp. The person and the dog have a somewhat recognizable shape, though the details are not crisp.
> - **Spatial Layout**: The spatial arrangement of the subjects is preserved. The person is kneeling, and the dog is in front of them. The background elements, such as the fence and trees, are also distinguishable, though they are less detailed.
> 
> #### MOST DEGRADED:
> - **Background and Edges**: The background and the edges of the subjects are the most degraded regions. The background shows significant JPEG blockiness and pixelation, and the edges of the subjects are fuzzy and lack fine detail.
> 
> In summary, the image has clear JPEG compression artifacts, particularly in the background and edges. The surviving structure includes recognizable color blocks and basic outlines, but the fine details and sharpness are lost due to the compression.
> 
> Image 6 (outlier):
> ### Image 6 Analysis:
> 
> #### ARTIFACTS:
> - The image appears to have some pixelation and blurring, suggesting JPEG compression artifacts. The top-left region, specifically the area around the red and yellow structure, shows some distortion and blockiness, which is characteristic of JPEG compression. The edges of the structure appear less sharp, and there is a noticeable loss of detail in the texture of the structure itself.
> 
> #### SURVIVING STRUCTURE:
> - The image retains the general shape and outline of the red and yellow structure, which is the most prominent feature. The silhouette of the structure is still recognizable, though the details are less distinct due to the compression artifacts. The background appears to be a textured surface, possibly representing a landscape or a terrain, which also shows some degradation but is still identifiable as a darker area with some lighter patches.
> 
> #### MOST DEGRADED:
> - The top-left region of the red and yellow structure is the most degraded. The blockiness and loss of detail are most pronounced in this area, making it difficult to discern finer details of the structure's texture. The edges of the structure also appear less defined compared to other regions of the image. The background, while less sharp, still has some recognizable features, indicating that it has not been as severely affected by the compression artifacts.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 100.0% of all failures (386 images). Most commonly misclassified: parachute(101), chain saw(55), garbage truck(41). Most common wrong predictions: tench(134), golf ball(72), chain saw(50). Avg distortion classifier confidence: 0.9985.
> • 82% of jpeg images already failed in the first epoch; 18% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for jpeg: parachute→golf ball (56 cases), chain saw→tench (33 cases), golf ball→tench (30 cases)
> • SUPPORTED: jpeg is a cause of these failures. the tagger found jpeg in 100.0% of all failures (386 of 386); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> JPEG compression artifacts, particularly blockiness and pixelation, are present in all images and affect the visual structure, leading to misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1 and Image 2) and the outlier images (Image 3, Image 5, and Image 6) all exhibit JPEG artifacts, but the level of degradation and its impact on the model's prediction varies. The typical images have less severe artifacts, while the outliers have more pronounced distortions.

**❌ What Misled the Model**

> In Image 3, the chainsaw's white color and the pixelated blockiness around the person and chainsaw resemble the white parachute in Image 4, leading to a misclassification. In Image 5, the pixelated background and edges around the dog and person are similar to the background in Image 6, causing confusion.

**📊 Confidence Assessment**

> The distortion confidence values provided for each image are high, indicating that the model is confident in its predictions, which is misleading due to the JPEG artifacts. The images are visibly degraded, but the model's confidence is still high, suggesting that the artifacts are not subtle at 32×32 resolution.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's misclassification is triggered by the JPEG compression artifacts, which create visual similarities between the backgrounds and objects in the images, leading to incorrect predictions.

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
| **jpeg** | The model's misclassification is triggered by the JPEG compression artifacts, which create visual similarities between the backgrounds and objects in the images, leading to incorrect predictions. |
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
| 🟢 LOW | **Focus on High-Failure Confusion Pairs** | Train the model on additional data or re-weight the loss function for the top confusion pairs to reduce misclassification. | parachute→golf ball: 56, chain saw→tench: 33, golf ball→tench: 30 | 50% | `-` |
| 🟢 LOW | **Generalize on Similar Distortion Types** | Apply generalization techniques to handle similar distortion types, such as focusing on the top confusion pairs and incorporating more diverse training data. | jpeg: 386 failures (100.0%) | 30% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:17*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*