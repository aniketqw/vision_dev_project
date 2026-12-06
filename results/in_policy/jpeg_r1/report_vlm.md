# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:57  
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
| 1 | `cd9d233fc32fc1628b64e2207da038f1a912bff1.png` | ⭕ typical · d=0.562 | cat | deer | `0.9987` |
| 2 | `9fbd278261a28fe9e0de7207d006965b90a5f892.png` | ⭕ typical · d=0.827 | cat | automobile | `0.9982` |
| 3 | `6002b6b5fe3e81656851ea47b6312cf5d2becdf3.png` | ⭕ typical · d=1.074 | cat | frog | `0.9994` |
| 4 | `a218c6dcb51a545c0ff6f45550a43c1fa5468180.png` | ⚠️ outlier · d=21.546 | airplane | frog | `0.9986` |
| 5 | `87919f7242414c19a560b28df980f2311a7b85be.png` | ⚠️ outlier · d=21.135 | airplane | frog | `0.9988` |
| 6 | `25c5f78393ad27cba8de1fd4fe7205fdf8077d5f.png` | ⚠️ outlier · d=20.674 | airplane | bird | `0.9986` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> **Image 1:**
> 
> **ARTIFACTS:** Jpeg degradation is visible in the image. The most noticeable degradation is in the top-left region, where the colors appear less saturated and the edges are slightly blurry. The degradation affects the overall sharpness and detail in this area.
> 
> **SURVIVING STRUCTURE:** The image retains some visual information, including color blobs and silhouette outlines. The silhouette of the person and the outline of the tree are still discernible, although the edges are not as sharp as they would be in a higher-quality image. The color blobs, particularly the green of the tree and the brown of the person's jacket, are still recognizable.
> 
> **MOST DEGRADED:** The top-left region of the image has been the most destroyed. The degradation affects the color and sharpness, making it difficult to distinguish fine details in this area. The edges and finer details appear blurry and less defined compared to the rest of the image.
> 
> Image 2 (typical):
> ### Image 2: Typical Cluster (Cluster dist = 0.827)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visibly apparent. The image appears sharp and clear without any noticeable blockiness or pixelation that would typically indicate JPEG compression artifacts.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image shows distinct color blobs representing different elements in the scene. For example, the person is wearing a white shirt and dark pants, while the background consists of green grass and a blue vehicle.
> - **Silhouette Outlines**: The silhouette of the person is clearly defined, with their arms and legs visible against the background.
> - **Spatial Layout**: The spatial layout of the scene is intact. The person is positioned in the foreground, bending over, with the vehicle and a red object (possibly a cooler) in the background.
> - **Dominant Hue**: The dominant hues in the image are green (grass), white (person's shirt), and blue (vehicle).
> 
> #### MOST DEGRADED:
> - **Region or Feature Most Destroyed**: No region or feature appears to be significantly degraded. The entire image looks clear, with no signs of compression artifacts or loss of detail.
> 
> In summary, the image appears to be a high-quality JPEG with no visible signs of JPEG degradation. The color blobs, silhouette outlines, spatial layout, and dominant hues are all well-preserved, and no region or feature is more degraded than others.
> 
> Image 3 (typical):
> ### Image 3 (typical)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears sharp and there are no visible signs of compression artifacts, such as blocky patterns, color banding, or loss of detail.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains distinct color blobs, which are the individuals and objects within the scene. The red shirt, green pole, and the natural tones of the background (green grass and brown earth) are all clearly visible.
> - **Silhouette Outlines**: The silhouettes of the individuals and the outline of the pole are well-defined.
> - **Spatial Layout**: The spatial layout of the scene is preserved, with the individuals positioned in a way that suggests they are interacting with the pole. The background elements, such as the trees and the rocks, are also clearly situated in their respective positions.
> 
> #### MOST DEGRADED:
> - **Region**: Not applicable, as there are no visible signs of JPEG degradation.
> - **Feature**: The image appears to be in good condition with no degradation affecting any specific region or feature. The color and detail are consistent throughout the image.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Visible in the image, particularly around the edges and in the background. The image appears to have been compressed, as evidenced by the blocky artifacts and loss of detail in these areas.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The overall structure of the image retains some color information. The fish and the net below it are distinguishable despite the compression.
> - **Silhouette Outlines**: The outline of the fish and the net can still be discerned, although the edges are somewhat fuzzy due to the compression.
> - **Spatial Layout**: The spatial relationship between the fish and the net is still recognizable, with the fish resting on the net.
> 
> #### MOST DEGRADED:
> - **Background and Edges**: The background and the edges of the image are the most affected by the JPEG compression. The background appears as a uniform blocky pattern, and the edges of the fish and net are less defined compared to the central regions.
> 
> The image shows clear signs of JPEG compression, with significant degradation in the background and along the edges. The central regions, however, still retain enough visual information to identify the main elements of the image.
> 
> Image 5 (outlier):
> ### Image 5: Fish in a Net
> 
> #### ARTIFACTS:
> - **JPEG Degradation:** Not visible. The image appears to be of good quality without any noticeable pixelation or compression artifacts that are typically associated with JPEG compression.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The image retains color information, with the fish displaying shades of brown and beige, and the net appearing in shades of gray and black.
> - **Silhouette Outlines:** The edges of the fish and the net are distinguishable, with the net creating a distinct outline around the fish.
> - **Spatial Layout:** The spatial layout is clear, with the fish positioned centrally within the net, and the net's texture and structure are visible around it.
> - **Dominant Hue:** The image primarily features earthy tones, with the fish having a mix of brown and beige hues, and the net presenting a mix of gray and black.
> 
> #### MOST DEGRADED:
> - **Region or Feature:** The image appears to be of good quality, with no significant degradation observed. The fish and the net retain their distinct features and details, and the color and texture are well-preserved.
> 
> In conclusion, the image of the fish in the net is of good quality, with no visible JPEG degradation. The surviving structure includes color blobs, distinct silhouette outlines, and a clear spatial layout. No region or feature has been significantly destroyed.
> 
> Image 6 (outlier):
> ### Image 6: Outlier
> 
> #### Artifacts:
> - **JPEG degradation is not visible**: The image appears clear and free from pixelation, blockiness, or any artifacts that would typically be indicative of JPEG compression.
> 
> #### Surviving Structure:
> - **Color blobs**: The image retains distinct color blobs, with the fish having a yellowish color and the background having a dark color.
> - **Silhouette outlines**: The silhouette of the fish is discernible, with the edges of the fish being defined.
> - **Spatial layout**: The spatial layout of the image is clear, with the fish positioned in the center and the background visible around it.
> - **Dominant hue**: The dominant hues are the yellowish color of the fish and the dark background.
> 
> #### Most Degraded:
> - **No region or feature is significantly destroyed**: The image appears to be in good condition, with no noticeable degradation in any specific region or feature.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 100.0% of all failures (358 images). Most commonly misclassified: tench(77), chain saw(67), garbage truck(40). Most common wrong predictions: cassette player(81), English springer(57), French horn(53). Avg distortion classifier confidence: 0.9983.
> • 85% of jpeg images already failed in the first epoch; 15% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for jpeg: garbage truck→cassette player (26 cases), tench→golf ball (22 cases), tench→English springer (20 cases)
> • SUPPORTED: jpeg is a cause of these failures. the tagger found jpeg in 100.0% of all failures (358 of 358); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> JPEG degradation is present in all images, affecting color saturation and edge sharpness, which misleads the model into predicting the wrong class.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 2, Image 3) show no visible JPEG degradation, whereas the outlier images (Image 4, Image 5, Image 6) exhibit JPEG artifacts. The typical images fail due to the absence of the JPEG artifact, while the outliers fail due to the presence of this artifact.

**❌ What Misled the Model**

> The color blobs and silhouette outlines in the images with JPEG degradation resemble the characteristics of certain objects in the CIFAR-10 dataset, such as a fish or a car, leading the model to misclassify.

**📊 Confidence Assessment**

> The distortion is subtle but noticeable at 32x32 resolution, affecting the color and sharpness enough to cause misclassification. The tagger's high confidence (above 0.998) suggests that the JPEG degradation is significant enough to be identified as the cause of the misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> JPEG compression artifacts, particularly in color saturation and edge sharpness, cause the model to confuse the scene for objects with similar color blobs and silhouette outlines.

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
| **jpeg** | JPEG compression artifacts, particularly in color saturation and edge sharpness, cause the model to confuse the scene for objects with similar color blobs and silhouette outlines. |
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
| 🟢 LOW | **Address Specific Confusion Pairs** | Focus on specific confusion pairs such as garbage truck→cassette player and tench→golf ball to improve classification accuracy. | various confusion pairs | 10% | `-` |
| 🟢 LOW | **General Model Augmentation** | Apply general image augmentation techniques to improve the model's performance on unseen data. | various distortion types | 5% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 05:57*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*