# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:17  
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
| 1 | `d0c0f09dbf2f97ee9a1c64dc90eee960314a5ade.png` | ⭕ typical · d=0.566 | truck | frog | `0.9987` |
| 2 | `1c8f0e574f09025338a785bbed721f85fd2c0a71.png` | ⭕ typical · d=0.942 | truck | automobile | `0.9992` |
| 3 | `71e498786c042a0ca9df27607fcd5468dfe5cd43.png` | ⭕ typical · d=1.049 | automobile | cat | `0.9985` |
| 4 | `a218c6dcb51a545c0ff6f45550a43c1fa5468180.png` | ⚠️ outlier · d=25.456 | airplane | frog | `0.9986` |
| 5 | `87919f7242414c19a560b28df980f2311a7b85be.png` | ⚠️ outlier · d=25.122 | airplane | frog | `0.9988` |
| 6 | `1dd6d7a50b9a99731004c596afc458f932c2b296.png` | ⚠️ outlier · d=24.921 | ship | bird | `0.9984` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.566)
> 
> #### ARTIFACTS:
> - The image appears to be a JPEG, as indicated by the tagger. Upon visual inspection, there are visible artifacts in the image, particularly in the background and edges.
> - **Background**: The background, which includes the blue and white tent-like structures, shows noticeable JPEG compression artifacts. These artifacts appear as blocky, pixelated regions, especially in the vertical and horizontal edges of the tent.
> - **Edges**: The edges of the people in the foreground also show some artifacts, but they are less pronounced compared to the background.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The colors of the clothing (pink, blue, and white) are still distinguishable, but the edges and details of the clothing are somewhat blurred.
> - **Silhouette Outlines**: The outlines of the people are still recognizable, though the edges are not sharp.
> - **Spatial Layout**: The spatial layout of the group of people is visible, with some individuals standing closer to the camera and others further back.
> - **Dominant Hue**: The dominant hues in the image are the blue and white of the tent, the pink and blue of the clothing, and the greenish tones of the grass.
> 
> #### MOST DEGRADED:
> - The **most degraded region** is the **background**, particularly the edges of the tent structures and the vertical and horizontal edges where the JPEG compression artifacts are most pronounced. The edges of the people in the foreground are also affected, but to a lesser degree. The artifacts in the background make it difficult to discern fine details in the texture of the tent material.
> 
> Image 2 (typical):
> ### Image 2: Visual Observation
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: No visible degradation in this image. The image appears sharp and clear, without any pixelation, blockiness, or loss of detail that is typically associated with JPEG compression artifacts.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs representing different elements such as the blue and black of the person's clothing, the brown of the cobblestone path, the green of the grass, and the muted colors of the houses in the background.
> - **Silhouette Outlines**: Silhouette outlines are visible, particularly around the person in the foreground wearing a blue and black outfit. The edges of the person and the houses are sharp and distinct.
> - **Spatial Layout**: The spatial layout is clear. The person is in the foreground, with a path leading into the background where two individuals are visible, one wearing orange and the other wearing darker colors. The houses are on either side of the path, and the sky is visible at the top of the image.
> - **Dominant Hue**: The dominant hue is a mix of neutral tones from the cobblestone path and the muted colors of the houses, with the blue and black of the person's outfit standing out as the most vibrant color in the image.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: There is no region or feature that appears to be degraded. The image is uniformly clear across all parts, including the edges, center, and background. The details are sharp and well-defined throughout the image.
> 
> In conclusion, the image appears to be in good condition without any visible JPEG degradation. The surviving structure is characterized by clear color blobs, distinct silhouette outlines, a well-defined spatial layout, and a mix of neutral and vibrant hues.
> 
> Image 3 (typical):
> ### Image 3: Typical (cluster dist = 1.049)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears clear and sharp without any signs of compression artifacts or blockiness that are typically associated with JPEG compression.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains a good level of color detail. The distinct colors of the people's clothing, the trees, and the background are intact.
> - **Silhouette Outlines**: The outlines of the people, trees, and the dog are clear and sharp.
> - **Spatial Layout**: The spatial arrangement of the people and the dog on the road, with trees and mountains in the background, is well-preserved.
> - **Dominant Hue**: The dominant hues are natural and true to life, with no significant hue distortion.
> 
> #### MOST DEGRADED:
> - **No region or feature appears to have been significantly destroyed**. The image looks pristine and free from any degradation.
> 
> Overall, this image appears to be in excellent condition with no visible artifacts or compression issues. The structure and details are well-preserved, and the image maintains its original clarity and color fidelity.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (cluster dist = 25.456)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Visible in the image. The degradation is most noticeable in the top-left and center regions. The pixelation and blockiness are quite apparent, indicating significant loss of detail. The image appears to have been compressed at a high level, leading to these artifacts.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: Some color blobs are still discernible, particularly in the body of the fish and the background. The colors are somewhat muddled, but the overall shape and form of the fish are still recognizable.
> - **Silhouette Outlines**: The silhouette outlines of the fish are still visible, although they are less defined due to the pixelation and blockiness.
> - **Spatial Layout**: The spatial layout of the fish and the background is still apparent, with the fish positioned centrally and the background showing some texture.
> - **Dominant Hue**: The dominant hue in the image is a mix of blue and gray tones, which is consistent with the background and the fish.
> 
> #### MOST DEGRADED:
> - **Top-Left and Center Regions**: These areas show the most significant degradation. The pixelation and blockiness are most pronounced here, making it difficult to discern fine details. The colors are muddled, and the overall structure is less defined compared to other parts of the image.
> 
> In summary, the image is heavily degraded due to JPEG compression, with the top-left and center regions showing the most significant loss of detail. The surviving structure includes recognizable color blobs and silhouette outlines, but the spatial layout and dominant hue are still discernible despite the degradation.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 25.122)
> 
> #### ARTIFACTS:
> - The image appears to be a photograph of a fish lying on a surface, possibly a fishing net or a flat ground. The fish is light-colored with a visible texture that suggests scales.
> - There are no visible JPEG degradation artifacts such as blockiness, compression artifacts, or color banding. The image appears relatively clean without any obvious distortion or pixelation.
> 
> #### SURVIVING STRUCTURE:
> - The image contains a fish with clear outlines and a recognizable shape. The fish's body is elongated, and the texture of the scales is visible, indicating that the image has preserved fine details.
> - The surface on which the fish is lying appears to be a flat, textured surface, possibly a fishing net or a ground with some grass or small debris.
> - The color blobs are distinct, with the fish being a lighter color against the darker background.
> 
> #### MOST DEGRADED:
> - There is no significant degradation visible in this image. The image retains its structure, color, and fine details without any noticeable loss of information or distortion. The most distinct feature is the fish, which is well-defined and has preserved its scale texture.
> 
> In summary, the image appears clean with no visible JPEG degradation. The surviving structure is dominated by the fish and its texture, with the background surface also being well-defined. The most degraded region, if any, is not present as the image is clear and retains its original quality.
> 
> Image 6 (outlier):
> ### Image 6 Analysis
> 
> #### ARTIFACTS:
> - **JPEG Degradation:** The image does not show visible signs of JPEG compression artifacts. The image appears clean and free of blockiness, ringing, or other typical JPEG artifacts. The edges of the ball and the frame are smooth and well-defined, indicating that the image quality is high.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The image contains distinct color blobs, with the ball being a white sphere with black dots, and the frame being a light gray color.
> - **Silhouette Outlines:** The outlines of the ball and the frame are clear and sharp.
> - **Spatial Layout:** The spatial layout is well-defined, with the ball placed centrally within the frame.
> - **Dominant Hue:** The dominant hues are white, black, and light gray, which are consistent with the ball and the frame.
> 
> #### MOST DEGRADED:
> - **Region or Feature:** There are no visible signs of degradation in any specific region or feature. The image appears to be in good condition with no distortions or loss of detail.
> 
> ### Summary:
> - **JPEG Degradation:** Not visible.
> - **Surviving Structure:** The image contains clear color blobs, sharp silhouette outlines, and a well-defined spatial layout.
> - **Most Degraded:** No specific region or feature is most destroyed; the image appears to be in good condition.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 100.0% of all failures (358 images). Most commonly misclassified: tench(77), chain saw(67), garbage truck(40). Most common wrong predictions: cassette player(81), English springer(57), French horn(53). Avg distortion classifier confidence: 0.9983.
> • 85% of jpeg images already failed in the first epoch; 15% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for jpeg: garbage truck→cassette player (26 cases), tench→golf ball (22 cases), tench→English springer (20 cases)
> • SUPPORTED: jpeg is a cause of these failures. the tagger found jpeg in 100.0% of all failures (358 of 358); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> JPEG compression artifacts

**⭕↔⚠️  Typical vs Outlier**

> The typical images show JPEG compression artifacts, while the outlier images do not. The typical images have blocky, pixelated regions, particularly in the background and edges, which can mislead the model. The outlier images are clean and lack these artifacts.

**❌ What Misled the Model**

> The blocky, pixelated regions in the background of the typical images can be mistaken for the features of the predicted class, such as a truck or airplane, due to the similarity in color blobs and silhouette outlines.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, but the tagger confidence is high, indicating that the model is making a wrong prediction based on the visual similarities in the color blobs and silhouette outlines.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model is misled by the JPEG compression artifacts in the background, which visually resemble the features of the predicted class, leading to a wrong prediction.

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
| **jpeg** | The model is misled by the JPEG compression artifacts in the background, which visually resemble the features of the predicted class, leading to a wrong prediction. |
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
| 🟢 LOW | **Address Confusion Pair: Tench → Golf Ball** | Focus on training examples that distinguish between tench and golf ball. | tench→golf ball: 22 | 10% | `-` |
| 🟢 LOW | **Address Confusion Pair: Chain Saw → Cassette Player** | Focus on training examples that distinguish between chain saw and cassette player. | chain saw→cassette player: 16 | 8% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:17*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*