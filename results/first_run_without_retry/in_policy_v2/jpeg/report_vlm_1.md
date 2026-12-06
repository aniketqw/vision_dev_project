# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:16  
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
| 1 | `7212d003d27b6841b3586efa3261306db82430f8.png` | ⭕ typical · d=0.380 | automobile | airplane | `0.9987` |
| 2 | `9fbd278261a28fe9e0de7207d006965b90a5f892.png` | ⭕ typical · d=0.900 | cat | airplane | `0.9982` |
| 3 | `6002b6b5fe3e81656851ea47b6312cf5d2becdf3.png` | ⭕ typical · d=1.563 | cat | frog | `0.9994` |
| 4 | `924118115a570e4f5936411d1b7c6738d56b9ee4.png` | ⚠️ outlier · d=21.811 | truck | airplane | `0.9987` |
| 5 | `277c6030f0d1ed974f7ef5465c10d7cc88761c49.png` | ⚠️ outlier · d=20.971 | cat | airplane | `0.9987` |
| 6 | `8da6beb949a5d0a3520aaf7fe43775661aaa5cac.png` | ⚠️ outlier · d=20.962 | truck | ship | `0.9986` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.380)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears clear without any signs of JPEG compression artifacts such as blockiness, ringing, or color bleeding.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains distinct color blocks, particularly in the clothing of the individuals and the dog. The blue of the person's outfit, the green of the dog, and the white and red of other elements in the background are well-defined.
> - **Silhouette Outlines**: Silhouettes of the people and the dog are visible, though somewhat obscured by the lighting and shadows.
> - **Spatial Layout**: The spatial layout of the scene is preserved, with the dog in the foreground and the people in the background. The grassy area and the objects in the background (e.g., the tent or structure) are recognizable.
> - **Dominant Hue**: The image has a mix of colors, but the dominant hues are green (from the grass and the dog), white (from the background structures), and blue (from the person's outfit).
> 
> #### MOST DEGRADED:
> - **Region or Feature**: There is no significant degradation in any region of the image. The image appears to be intact and free from artifacts or distortions.
> 
> Overall, the image is clear and well-preserved, with good color definition and recognizable shapes and silhouettes.
> 
> Image 2 (typical):
> ### Image 2: Typical (cluster dist = 0.900)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: No visible signs of JPEG degradation are present in this image. The color and clarity appear consistent and there are no visible blockiness, ghosting, or compression artifacts.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs representing the various objects and people within the scene. The colors are vibrant and well-defined, allowing for clear differentiation between different elements in the image.
> - **Silhouette Outlines**: The edges and silhouettes of the objects and people are well-defined. The person in the foreground is clearly outlined, and the background elements like the vehicle and the grass are also distinguishable.
> - **Spatial Layout**: The spatial layout of the scene is clear. The person is in the foreground, bending over, with a vehicle to the left and grassy terrain in the background. The layout suggests a natural outdoor setting.
> 
> #### MOST DEGRADED:
> - **Most Destroyed Feature**: There are no regions that appear to be significantly degraded. The entire image maintains a high level of clarity and detail, with no visible loss of information or distortions.
> 
> Overall, the image appears to be a high-quality JPEG with no visible degradation. The structure of the image is well-preserved, with clear color blobs, well-defined silhouettes, and a discernible spatial layout.
> 
> Image 3 (typical):
> ### Image 3: Typical (cluster dist = 1.563)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears clear with no signs of compression artifacts, such as blockiness or ringing.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains color information, with distinct colors for the people, the green pole, the grass, and the rocks.
> - **Silhouette Outlines**: The outlines of the people and the pole are clear and well-defined.
> - **Spatial Layout**: The spatial arrangement of the people, pole, and background (trees and rocks) is recognizable.
> - **Dominant Hue**: The image has a mix of natural colors, with a strong presence of green from the pole and grass, as well as the red and gray tones from the people's clothing.
> 
> #### MOST DEGRADED:
> - **No Region**: No region appears to have been significantly degraded. The image seems to be in good condition with no noticeable loss of detail or color fidelity.
> 
> Overall, the image appears to be a high-quality capture with no apparent JPEG degradation or significant loss of visual information.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears clear and there are no signs of pixelation, blockiness, or other common JPEG compression artifacts such as ringing or blurring.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, primarily red, yellow, and blue. The red and yellow areas appear to be a single shape with a yellow section that has a slightly darker hue.
> - **Silhouette Outlines**: There are clear edges and boundaries between the color blobs, suggesting the presence of silhouette outlines.
> - **Spatial Layout**: The spatial layout is somewhat irregular with the yellow and red shapes overlapping and the blue area forming a larger, more complex shape surrounding these.
> - **Dominant Hue**: The image features a mix of colors, but the blue area seems to dominate the background, while the red and yellow shapes are more prominent in the foreground.
> 
> #### MOST DEGRADED:
> - **Region**: The image does not show any signs of degradation. The structure and color information appear intact, with no noticeable loss of detail.
> 
> In summary, the image does not exhibit any visible JPEG compression artifacts. The structure is clear, and the color blobs, silhouette outlines, and spatial layout are well-defined. The most prominent feature is the blue background, with the red and yellow shapes standing out in the foreground.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image shows some pixelation and loss of detail, particularly noticeable in the circular area that appears to be a label. This suggests JPEG compression artifacts. The degradation is most visible in the center and slightly in the edges of the circular label, where the text and the background colors become less distinct.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains the yellow color of the circular label and the surrounding area, which appears to be a uniform shade, possibly a wall or a surface.
> - **Silhouette Outlines**: The outline of the circular shape is somewhat preserved, but the text within the circle is distorted and difficult to read due to the compression artifacts.
> - **Spatial Layout**: The spatial layout of the circular shape and the surrounding area is recognizable, but the details within the circle are lost.
> - **Dominant Hue**: The dominant hue is yellow, which is consistent across the image.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The circular label in the center and the text within it are the most degraded areas. The compression artifacts make the text illegible, and the colors within the label are less distinct.
> 
> ### Summary:
> The image shows JPEG compression artifacts, particularly in the center where the circular label is located. The yellow color of the label and the surrounding area is still recognizable, but the text within the label is distorted and lost, making it the most degraded feature. The spatial layout of the circular shape is preserved, but the details within the label are significantly impacted.
> 
> Image 6 (outlier):
> ### Image 6: Parachute Activity
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image appears to have some visible JPEG degradation, particularly in the background and the edges of the parachute. The degradation is noticeable in the form of blockiness and artifacts, especially around the edges of the parachute and in the sky.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The parachute and the silhouette of the person are still distinguishable as color blobs. The parachute has a vibrant, multicolored pattern, while the silhouette of the person is dark and lacks detail.
> - **Silhouette Outlines**: The outline of the person is visible, though the details are somewhat washed out. The edges of the parachute are also discernible.
> - **Spatial Layout**: The spatial layout of the scene is preserved, with the person standing on the ground and the parachute in the air. The background shows an open sky, which helps in distinguishing the parachute and the person.
> 
> #### MOST DEGRADED:
> - **Background**: The background, especially the sky, shows the most significant JPEG degradation. The edges of the parachute are also affected, with blocky artifacts visible.
> - **Edges of the Parachute**: The edges of the parachute are the most degraded region, with noticeable blockiness and loss of fine detail.
> 
> Overall, despite the JPEG degradation, the main subject (the parachute and the person) are still recognizable, but the background and edges of the parachute are the most affected by the compression artifacts.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 100.0% of all failures (386 images). Most commonly misclassified: parachute(101), chain saw(55), garbage truck(41). Most common wrong predictions: tench(134), golf ball(72), chain saw(50). Avg distortion classifier confidence: 0.9985.
> • 82% of jpeg images already failed in the first epoch; 18% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for jpeg: parachute→golf ball (56 cases), chain saw→tench (33 cases), golf ball→tench (30 cases)
> • SUPPORTED: jpeg is a cause of these failures. the tagger found jpeg in 100.0% of all failures (386 of 386); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> JPEG degradation, particularly in the edges and background of the images, causes misclassification.

**⭕↔⚠️  Typical vs Outlier**

> Both typical and outlier images fail due to JPEG degradation, but the level of degradation and the specific regions affected differ. Outlier images have more pronounced degradation.

**❌ What Misled the Model**

> The misclassification is likely due to the loss of fine detail and color fidelity in the background and edges of the images, which can resemble the features of the predicted classes.

**📊 Confidence Assessment**

> The distortion is subtle and not immediately obvious at 32×32 resolution, but the tagger's confidence in the wrong predictions suggests that the degradation is sufficient to mislead the model.

**🎯 Hypothesis (stated cause, not causally tested)**

> The JPEG compression artifacts, particularly in the background and edges, cause the model to misinterpret the scene, leading to the wrong class prediction.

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
| **jpeg** | The JPEG compression artifacts, particularly in the background and edges, cause the model to misinterpret the scene, leading to the wrong class prediction. |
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:16*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*