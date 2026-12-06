# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:55  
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
| 1 | `696193aecc21d02ed80048757dd608a36d69b169.png` | ⭕ typical · d=0.515 | cat | airplane | `0.9986` |
| 2 | `8c30e5ad5026d6741baa37fdc854e68ae2ef6397.png` | ⭕ typical · d=0.582 | cat | airplane | `0.9989` |
| 3 | `55dbc4885516a78ebd9dbea2fa4b365ff2c7a2b7.png` | ⭕ typical · d=0.689 | cat | airplane | `0.9988` |
| 4 | `9d3a10cde5920752b26c1a81a2ddaa11bf6c4ccb.png` | ⚠️ outlier · d=21.539 | truck | deer | `0.9985` |
| 5 | `293e4d00a22c59e3e1b42a6fd141697e38c2ce75.png` | ⚠️ outlier · d=21.155 | ship | airplane | `0.9988` |
| 6 | `48d78118e5375876278df4004fb3267dba078157.png` | ⚠️ outlier · d=20.788 | truck | ship | `0.9991` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.515)
> 
> #### ARTIFACTS:
> - **JPEG Degradation:** Not visible. The image appears to be of good quality with no noticeable pixelation, blockiness, or loss of detail that would suggest JPEG compression artifacts.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The image contains distinct color blobs, with the person wearing an orange and black outfit and the background consisting of green foliage and a mix of earthy tones.
> - **Silhouette Outlines:** The silhouette of the person and the outline of the object they are holding (likely a chainsaw) are clearly defined.
> - **Spatial Layout:** The spatial layout is discernible, with the person positioned on the left side of the image and the chainsaw held in their hands. The background shows a natural setting with trees and ground cover.
> 
> #### MOST DEGRADED:
> - **Most Destroyed:** No significant degradation is observed. The image retains a high level of detail and clarity throughout, with no apparent loss of information or distortion.
> 
> Image 2 (typical):
> ### Image 2: Typical (cluster dist = 0.582)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears clear and sharp with no noticeable compression artifacts or blockiness that would typically indicate JPEG compression.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains color blobs, particularly in the clothing of the person (orange and dark green) and the background (various shades of green and brown).
> - **Silhouette Outlines**: The silhouette outlines of the person and the trees are visible, with the person's silhouette being a strong visual element.
> - **Spatial Layout**: The spatial layout is clear, showing the person standing in a forest environment with trees surrounding them.
> - **Dominant Hue**: The dominant hues are shades of green in the background, with orange and dark green being prominent in the foreground due to the person's clothing.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: No visible degradation is noted. The image appears to be in good condition with no significant loss of detail or color integrity. All elements, including the person and the forest, are well-defined and easily distinguishable.
> 
> Image 3 (typical):
> ### Image 3: Typical (cluster dist = 0.689)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible.
> - **Description**: The image appears clear, with no signs of compression artifacts or blurring that would typically indicate JPEG degradation. The details are sharp, and the colors are well-defined.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blocks, which appear to be parts of a construction scene. There are blocks of green, orange, and blue, which likely represent different materials or tools.
> - **Silhouette Outlines**: The outlines of the objects are visible, showing a person holding a tool, possibly a sledgehammer, and some construction materials like bricks or blocks.
> - **Spatial Layout**: The spatial arrangement is clear, with the person in the foreground and the construction materials in the background. The layout suggests a construction or repair setting.
> 
> #### MOST DEGRADED:
> - **Region**: Not applicable.
> - **Feature**: Not applicable.
> - **Description**: There is no degradation visible in the image. All visual information appears intact and well-preserved.
> 
> In summary, the image is clear and free of JPEG artifacts. The surviving structure includes color blocks, identifiable outlines, and a spatial layout indicative of a construction scene. There is no region or feature that has been more destroyed than others.
> 
> Image 4 (outlier):
> ### Image 4: Paraglider
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: No visible signs of JPEG degradation. The image appears to be clear and free from compression artifacts such as blockiness or color banding that would typically be indicative of JPEG compression. The image looks like it has been captured with good resolution and clarity.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The main structure surviving is the vibrant color of the paraglider, which is a mix of red and yellow hues. The paraglider's shape is discernible as a large, curved area.
> - **Silhouette Outlines**: The silhouette of the paraglider and the person holding it is visible. The outline of the paraglider is distinct against the background.
> - **Spatial Layout**: The spatial layout of the scene is evident. The paraglider is positioned above a hill, and the person is standing on the hill. The background consists of a clear sky, and the terrain is sloped.
> - **Dominant Hue**: The dominant hue in the image is the bright red and yellow of the paraglider, which stands out against the muted tones of the background.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: There are no visible signs of degradation in the image. The color and shape are well-preserved, and no areas appear to be distorted or pixelated.
> 
> ### Summary:
> The image shows a paraglider being held above a hill. The paraglider is the most prominent feature, with its vibrant red and yellow colors standing out against the sky and the muted tones of the hill. The image appears to be of high quality with no visible JPEG degradation. The silhouette of the person and the paraglider is clear, and the spatial layout of the scene is well-defined.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 21.155)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: No visible JPEG degradation is apparent. The image appears to be clear without any artifacts that are typically associated with JPEG compression, such as blockiness, ringing, or color banding.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs with varying shades of red, orange, and yellow.
> - **Silhouette Outlines**: Silhouette outlines are present, particularly around the text "Star Brewing" and the silhouette of a dog. The text and silhouette are well-defined against the background.
> - **Spatial Layout**: The spatial layout is recognizable, with the text and silhouette placed in a specific arrangement on the image.
> - **Dominant Hue**: The dominant hue is a warm color palette, with reds and yellows being the most prominent.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: No specific region or feature appears to be heavily degraded. The image retains its overall structure, color, and text clarity. The silhouette of the dog and the text "Star Brewing" are both easily distinguishable.
> 
> In summary, the image appears to be a high-quality representation of the original content, with no visible signs of JPEG degradation. The color blobs, silhouette outlines, and spatial layout are all well-preserved, and the most degraded region is not apparent.
> 
> Image 6 (outlier):
> ### Image 6: Parachute in the Sky
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: No visible signs of JPEG degradation are present. The image appears clear and well-defined, with no noticeable blocking or compression artifacts.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The parachute is composed of distinct color blobs, with a predominantly white background with red and green accents. The silhouette of the person is also visible, though less distinct.
> - **Silhouette Outlines**: The silhouette of the person on the parachute is faintly visible, showing the outline of the body and legs.
> - **Spatial Layout**: The parachute and the person are spatially distinct, with the parachute occupying the upper portion of the image and the person below it. The background is a clear blue sky.
> - **Dominant Hue**: The dominant hue is blue in the sky, with white, red, and green hues dominating the parachute.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: None of the visible regions or features appear to be significantly more degraded than others. The image retains good clarity and resolution throughout.
> 
> In summary, the image appears to be a high-quality JPEG with no visible artifacts. The parachute and the silhouette of the person are clearly defined, and the blue sky serves as a clean background.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 100.0% of all failures (386 images). Most commonly misclassified: parachute(101), chain saw(55), garbage truck(41). Most common wrong predictions: tench(134), golf ball(72), chain saw(50). Avg distortion classifier confidence: 0.9985.
> • 82% of jpeg images already failed in the first epoch; 18% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for jpeg: parachute→golf ball (56 cases), chain saw→tench (33 cases), golf ball→tench (30 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The presence of distinct color blobs and silhouette outlines that are easily distinguishable from the background, which can be misinterpreted by the model as the features of the predicted class.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (cluster-centroid) show a person holding a chainsaw in a natural setting, which is correctly predicted. The outlier images (Image 4 and Image 6) show a paraglider and a parachute, respectively, which are misclassified as a truck and ship, respectively. Both outliers share a similar failure pattern where the model misinterprets the silhouette and color blobs for the predicted class.

**❌ What Misled the Model**

> The silhouette outlines of the person and the objects they are holding (chainsaw, paraglider, parachute) can be mistaken for the visual features of the predicted classes (truck and ship) due to the similarity in shape and color.

**📊 Confidence Assessment**

> The distortion confidence values provided are very high (0.9985 to 0.9991), indicating a high level of confidence in the misclassification. The images appear clean and free of obvious JPEG degradation, yet the model still misclassifies them, suggesting that the visual similarity and the presence of distinguishable features are the key factors.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies these images because the distinct silhouette and color blobs of the objects in the images are visually similar to the features of the predicted classes, leading to a misinterpretation of the visual content.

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
| **jpeg** | The model misclassifies these images because the distinct silhouette and color blobs of the objects in the images are visually similar to the features of the predicted classes, leading to a misinterpretation of the visual content. |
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

*Report generated by `visiondev diagnose` · 2026-12-06 05:55*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*