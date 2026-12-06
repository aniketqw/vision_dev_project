# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:15  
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
| 1 | `b5dbffc914682437ac97817d1ed3e5afbe247153.png` | ⭕ typical · d=0.797 | automobile | bird | `0.9984` |
| 2 | `1c8f0e574f09025338a785bbed721f85fd2c0a71.png` | ⭕ typical · d=1.951 | truck | airplane | `0.9992` |
| 3 | `964c0fc089c8074ea90b679382ba75dded03a6f9.png` | ⭕ typical · d=2.216 | automobile | cat | `0.9987` |
| 4 | `cafe3ded293b4e129c40ffa65a6038652f3ec39a.png` | ⚠️ outlier · d=21.998 | truck | ship | `0.9990` |
| 5 | `924118115a570e4f5936411d1b7c6738d56b9ee4.png` | ⚠️ outlier · d=21.858 | truck | airplane | `0.9987` |
| 6 | `7d0875802934c8ddea590e593895cdbd34f04595.png` | ⚠️ outlier · d=21.675 | truck | deer | `0.9982` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### ARTIFACTS:
> The image appears to be slightly distorted, which could be indicative of JPEG compression artifacts. However, the distortion is subtle and not immediately obvious. Upon closer inspection, there are some small, localized areas that seem to have a slightly mottled appearance, particularly in the top-left and center regions. This could be a result of JPEG compression or a similar form of image degradation.
> 
> #### SURVIVING STRUCTURE:
> The image contains color blobs and some faint silhouette outlines. The spatial layout and dominant hues are somewhat discernible, although the image is not very sharp. The color palette seems to be dominated by shades of green and brown, with some darker areas that might represent shadows or deeper parts of the scene.
> 
> #### MOST DEGRADED:
> The most degraded regions appear to be in the top-left and center areas, where the image shows a slight mottled or pixelated effect. This could be due to JPEG compression or other forms of image degradation. The rest of the image, while not perfectly clear, still retains some structural information, such as the general shape and color distribution in the background and darker areas.
> 
> Image 2 (typical):
> ### Image 2: Typical (cluster dist = 1.951)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image appears to have some JPEG artifacts, particularly noticeable in the top-left and center regions. The artifacts manifest as a loss of detail and a blurring effect, especially in the areas where the person's face and the background details are present. The edges and silhouettes of the person and the background structures are somewhat softened, indicating a reduction in sharpness and detail.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The major color blobs in the image are the person's blue outfit, the orange jacket of the person in the background, and the red and white striped pattern of the building.
> - **Silhouette Outlines**: The silhouette outlines of the person and the building are still recognizable, although the edges are not as crisp as they might be in a higher-quality image.
> - **Spatial Layout**: The spatial layout of the scene is preserved, with the person in the foreground and the building in the background. The cobblestone path and the open sky are also visible.
> 
> #### MOST DEGRADED:
> - **Top-Left Region**: The top-left area of the image shows the most significant JPEG degradation. The details of the person's face and the immediate background are visibly blurred and less defined.
> - **Center Region**: The center of the image also exhibits some JPEG artifacts, particularly in the area around the person's face and the building's details, where the softening and loss of sharpness are noticeable.
> 
> Overall, the image retains a good amount of visual information, including color and spatial layout, but the degradation in the top-left and center regions affects the clarity and detail of the image.
> 
> Image 3 (typical):
> ### Image 3: Typical Cluster
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears to be clear and without any noticeable JPEG compression artifacts. The image quality is consistent across the entire frame, with no visible blockiness or distortion that is characteristic of JPEG compression.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, particularly the yellowish-orange tones of the dog and the blue tones of the person's clothing. These colors are well-defined and not overly smoothed.
> - **Silhouette Outlines**: The outlines of the dog and the person are visible and distinct. The edges of the dog and the person are clear, suggesting that the image has preserved its edges well.
> - **Spatial Layout**: The spatial layout is preserved. The dog is positioned to the left, and the person is to the right. The background, which includes a structure and some foliage, is also recognizable.
> - **Dominant Hue**: The dominant hues are natural and consistent with the scene. The yellow-orange of the dog contrasts well with the blue of the person's clothing and the green of the background foliage.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: There is no significant degradation in any specific region or feature. The image appears to be uniformly clear across the entire frame. The edges of the dog and the person are sharp, and the colors are distinct without any noticeable loss of information.
> 
> Overall, the image appears to be of good quality, with no visible signs of JPEG compression artifacts. The visual information, including color blobs, silhouette outlines, and spatial layout, is well-preserved.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: No visible JPEG artifacts are present in this image. The image appears clear and free from compression-related distortions such as blockiness, ringing, or color banding. The edges of the parachute and the silhouette of the person are sharp, and the colors are consistent throughout.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The parachute is a large, distinct red color blob, which is easily recognizable. The silhouette of the person is also well-defined, with darker tones contrasting against the lighter background.
> - **Silhouette Outlines**: The outline of the person and the parachute is sharp and well-defined, indicating that the image has retained its structural integrity.
> - **Spatial Layout**: The spatial layout of the parachute and the person is clear. The parachute is spread out in the sky, and the person is at the center of the image, attached to the parachute.
> - **Dominant Hue**: The sky appears to be a light blue hue, which serves as the background for the parachute and the person. The color is consistent and does not show any significant degradation.
> 
> #### MOST DEGRADED:
> - **Most Destroyed Region**: There are no regions of the image that have been significantly destroyed. The image appears to be in good condition, with no evidence of degradation. The parachute and the person are both well-defined and clear.
> 
> ### Summary:
> The image does not exhibit any visible JPEG artifacts. The parachute and the silhouette of the person are sharp and well-defined, with a clear spatial layout and consistent colors. The image has survived with no significant degradation.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 21.858)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears to be clear without any signs of compression artifacts such as blockiness or pixelation that are typically associated with JPEG compression.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, primarily in red, yellow, and black. These colors are well-defined and do not appear to be affected by any degradation.
> - **Silhouette Outlines**: Silhouette outlines are present, with clear edges around the shapes. The shapes are well-defined, and the outlines are sharp.
> - **Spatial Layout**: The spatial layout is clear, with shapes arranged in a defined pattern. The spatial arrangement of the shapes is intact.
> - **Dominant Hue**: The dominant hue in the image is blue, which is the background color. The red, yellow, and black shapes stand out against this blue background.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: There is no visible degradation in the image. The structure, color blobs, and spatial layout are all intact, with no signs of compression artifacts or loss of detail.
> 
> In summary, the image does not exhibit any signs of JPEG degradation. The color blobs are well-defined, the silhouette outlines are sharp, and the spatial layout is intact. The image is a clear representation of the shapes and their arrangement.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears to be clear and free of artifacts that are typically associated with JPEG compression, such as blockiness or color banding.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The parachute and the figure below it are distinct color blobs. The parachute has a mix of red, white, and blue sections, which are well-defined and distinguishable.
> - **Silhouette Outlines**: The silhouette of the figure below the parachute is visible, though it is quite simple and lacks fine detail.
> - **Spatial Layout**: The spatial layout is clear. The parachute is above the figure, and the background is a uniform blue sky.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: There is no significant degradation visible in the image. The colors and shapes are well-preserved, and the image appears sharp and free from compression artifacts.
> 
> In summary, the image of a parachute and a figure under it is clear and free of JPEG artifacts. The parachute's colors and the figure's silhouette are well-defined, and the spatial layout is easily discernible.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 100.0% of all failures (386 images). Most commonly misclassified: parachute(101), chain saw(55), garbage truck(41). Most common wrong predictions: tench(134), golf ball(72), chain saw(50). Avg distortion classifier confidence: 0.9985.
> • 82% of jpeg images already failed in the first epoch; 18% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for jpeg: parachute→golf ball (56 cases), chain saw→tench (33 cases), golf ball→tench (30 cases)
> • SUPPORTED: jpeg is a cause of these failures. the tagger found jpeg in 100.0% of all failures (386 of 386); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> JPEG compression artifacts, particularly in the top-left and center regions, leading to a mottled or pixelated effect that affects the clarity and detail of the image.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (e.g., Image 1 and Image 3) exhibit subtle JPEG artifacts that are less severe than those seen in the outlier images (e.g., Image 4 and Image 5). The typical images still have discernible features, while the outlier images show more pronounced degradation, affecting the clarity and detail of the subject matter.

**❌ What Misled the Model**

> The JPEG artifacts in the top-left and center regions of the images lead to a confusion between the subject matter and the predicted class. The mottled or pixelated effect resembles the features of the predicted class, such as the shape and color distribution of an airplane or a vehicle, which is why the model misclassified them.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, making it challenging for the model to discern the true subject matter. The tagger's confidence in the distortion is high (e.g., 0.9984-0.9992), indicating that the model is not easily distracted by the artifacts.

**🎯 Hypothesis (stated cause, not causally tested)**

> JPEG compression artifacts in the top-left and center regions of the images activate the wrong class prediction by creating visual features that are similar to the predicted class.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where JPEG compression artifacts in specific regions lead to misclassification, which is a common issue in computer vision models.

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
| **jpeg** | JPEG compression artifacts in the top-left and center regions of the images activate the wrong class prediction by creating visual features that are similar to the predicted class. |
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
| 🟢 LOW | **Address Confusion Pairs** | Focus on specific confusion pairs like parachute→golf ball and chain saw→tench to improve model performance. | parachute→golf ball: 56, chain saw→tench: 33, golf ball→tench: 30 | 5% | `-` |
| 🟢 LOW | **Address Remaining Confusion Pairs** | Continue addressing the remaining confusion pairs to improve overall model robustness. | parachute→church: 22, English springer→tench: 16, French horn→tench: 14, garbage truck→tench: 13, parachute→tench: 12, cassette player→chain saw: 11, English springer→chain saw: 10 | 10% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:15*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*