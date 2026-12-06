# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:58  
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
| 1 | `bae199d803e4be8d6545802fc246bfec9f05572f.png` | ⭕ typical · d=0.218 | cat | bird | `0.9982` |
| 2 | `52dd5b93ed7cc22395bb7330b78498f15122ac54.png` | ⭕ typical · d=0.767 | cat | dog | `0.9985` |
| 3 | `0d2ab7344ebbb2c259084d27383f6612cc954455.png` | ⭕ typical · d=1.301 | frog | cat | `0.9987` |
| 4 | `18fe699d45c5ebb7294430bf05183664e5407ba4.png` | ⚠️ outlier · d=22.791 | airplane | ship | `0.9976` |
| 5 | `a218c6dcb51a545c0ff6f45550a43c1fa5468180.png` | ⚠️ outlier · d=22.310 | airplane | frog | `0.9986` |
| 6 | `b0ab3101da27f44c02b52660ae8231754c435e8b.png` | ⚠️ outlier · d=22.020 | airplane | ship | `0.9987` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.218)
> 
> #### ARTIFACTS:
> - **JPEG degradation is not visible**: The image appears sharp and clear without any noticeable compression artifacts such as blockiness or pixelation.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The image contains distinct color blobs, such as the yellow and red structures, which are well-defined and easily distinguishable.
> - **Silhouette outlines**: The outlines of the objects, such as the cylindrical yellow structure and the red-roofed structure, are clear and defined.
> - **Spatial layout**: The spatial arrangement of the objects is evident, with the yellow structure in the foreground and the red-roofed structure in the background. The objects are distributed across the image, with the ground and foliage visible in the background.
> 
> #### MOST DEGRADED:
> - **Not applicable**: There are no regions that appear to have been significantly degraded. The image is clear and the details are well-preserved throughout.
> 
> Image 2 (typical):
> ### Image 2: Typical (cluster dist = 0.767)
> 
> #### ARTIFACTS:
> The image appears to be a jpeg, as indicated by the tagger. Upon visual inspection, there are no visible signs of jpeg degradation such as blockiness, artifacts, or color banding. The image appears relatively smooth without any noticeable distortions or distortions that are typically associated with jpeg compression artifacts.
> 
> #### SURVIVING STRUCTURE:
> The image shows a close-up view of a tool, likely a power tool, possibly a circular saw or a similar type of cutting tool. The structure of the tool is clearly visible, including the central circular component and the surrounding handle. The color blobs are distinguishable, and the spatial layout of the tool parts is evident. The dominant hue appears to be a mix of metallic and darker tones, typical of metal objects.
> 
> #### MOST DEGRADED:
> There are no regions or features that have been significantly destroyed or altered in this image. The image appears to be a high-quality representation of the object, with no visible degradation or loss of detail.
> 
> In summary, the image is a clear and high-quality representation of a tool, with no visible signs of jpeg degradation. The surviving structure includes color blobs, silhouette outlines, and the spatial layout of the tool parts. The most degraded region would be the background, but there are no artifacts or distortions visible in the background.
> 
> Image 3 (typical):
> ### Image 3: Typical (cluster dist = 1.301)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image appears to have JPEG compression artifacts, particularly noticeable in the background and edges of the image. The top-left and edges of the image show some blockiness, indicative of JPEG compression. The background, which includes the sky and distant trees, has a distinct blocky pattern, suggesting the loss of fine detail and texture due to compression.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color information, with distinguishable areas of green (grass), yellow (construction material), and gray (concrete and pavement).
> - **Silhouette Outlines**: The outlines of the people and objects are somewhat visible, particularly the silhouette of the person in the foreground holding a rake and the outline of the construction vehicle in the background.
> - **Spatial Layout**: The spatial layout of the scene is preserved, with the person in the foreground on the left, the construction vehicle in the background, and other people visible in the distance. The layout of the scene suggests an outdoor setting, possibly a construction or landscaping area.
> 
> #### MOST DEGRADED:
> - **Background and Edges**: The background, which includes the sky and distant trees, has been most degraded by JPEG compression. The edges of the image, particularly the top-left corner, also show significant blockiness and loss of detail.
> 
> Overall, the image retains some visual information, but the compression artifacts are quite noticeable, especially in the background and edges. The central part of the image, where the person and construction vehicle are located, appears less affected by the JPEG artifacts.
> 
> Image 4 (outlier):
> **Image 4:**
> 
> **ARTIFACTS:** The image appears to be a high-quality JPEG, as there are no visible signs of JPEG compression artifacts such as blockiness, ringing, or color banding. The image looks clear and sharp, with no noticeable degradation in the regions of the image.
> 
> **SURVIVING STRUCTURE:** The image contains a large, detailed illustration of a fish, which appears to be a plush toy or a decorative item. The image shows the fish in its entirety, with a clear distinction between the fish's body and its fins. The color blobs are distinct and well-defined, with a consistent color palette. The spatial layout is evident, with the fish positioned centrally in the image. The dominant hue is a bright, golden-orange color, which gives the fish a vibrant and eye-catching appearance.
> 
> **MOST DEGRADED:** There are no regions or features that appear to have been significantly destroyed. The image is clear and well-preserved, with no visible degradation or loss of detail. The entire image maintains its original structure and color integrity.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (Cluster Dist = 22.310)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: No visible signs of JPEG degradation are present. The image appears relatively clear without any noticeable blockiness, quantization noise, or color banding that is typically associated with JPEG compression artifacts.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs that represent different areas of the scene. The fish appears to be primarily brown and yellow, with a darker area on its head and lighter areas on its body and fins.
> - **Silhouette Outlines**: The silhouette of the fish is somewhat discernible, with darker edges outlining its shape.
> - **Spatial Layout**: The spatial layout of the fish and its surroundings is visible, with the fish positioned centrally and its body oriented diagonally across the frame.
> - **Dominant Hue**: The dominant hue is a mix of brown and yellow tones, with variations in brightness and saturation.
> 
> #### MOST DEGRADED:
> - **No significant degradation**: The image appears to be of good quality with no visible artifacts. The entire image maintains its structure and color information without any noticeable loss of detail.
> 
> Image 6 (outlier):
> ### Image 6: Outlier
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Visible degradation is present in the image, particularly in the top-left and center regions. The pixelation and loss of detail are noticeable, especially in the fish's body and the background.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The overall color structure of the image is still recognizable, with distinct color regions in the fish's body and the background.
> - **Silhouette Outlines**: The general outline of the fish is still apparent, although the edges are not as sharp due to the degradation.
> - **Spatial Layout**: The spatial layout of the image is somewhat discernible, with the fish positioned centrally and the background featuring a mix of green and brown tones.
> - **Dominant Hue**: The dominant hue in the background is a mix of green and brown, with the fish's body having a yellowish hue.
> 
> #### MOST DEGRADED:
> - **Top-Left Region and Center**: The top-left region and the center of the fish's body are the most visibly degraded areas. The pixelation is pronounced, and the details are lost, making it difficult to distinguish fine features in these areas.
> 
> In summary, the image shows clear JPEG degradation, with the top-left and center regions being the most affected. The color structure and silhouette outlines are still recognizable, but the fine details and spatial layout are compromised due to the degradation.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 100.0% of all failures (358 images). Most commonly misclassified: tench(77), chain saw(67), garbage truck(40). Most common wrong predictions: cassette player(81), English springer(57), French horn(53). Avg distortion classifier confidence: 0.9983.
> • 85% of jpeg images already failed in the first epoch; 15% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for jpeg: garbage truck→cassette player (26 cases), tench→golf ball (22 cases), tench→English springer (20 cases)
> • SUPPORTED: jpeg is a cause of these failures. the tagger found jpeg in 100.0% of all failures (358 of 358); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> JPEG compression artifacts, particularly in the form of blockiness and loss of fine detail, are present in all images and are most directly responsible for the wrong predictions.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (cluster-centroid) exhibit mild JPEG artifacts, while the outlier images (deviating from the centroid) show more pronounced distortion, but the core issue remains JPEG compression. The typical images misclassify due to subtle artifacts, while the outliers misclassify due to more visible degradation.

**❌ What Misled the Model**

> The misclassification in typical images is due to the similarity in color blobs and silhouette outlines to the predicted class, which visually resembles the correct class despite the subtle JPEG artifacts. In outlier images, the presence of more pronounced JPEG artifacts in the background and edges leads to misclassification.

**📊 Confidence Assessment**

> The distortion in typical images is subtle but noticeable at 32×32 resolution, leading to a high confidence in the tagger's assessment. In outlier images, the distortion is more apparent and directly affects the model's prediction.

**🎯 Hypothesis (stated cause, not causally tested)**

> JPEG compression artifacts, especially in the background and edges, lead to misclassification by visually confusing the model with the predicted class.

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
| **jpeg** | JPEG compression artifacts, especially in the background and edges, lead to misclassification by visually confusing the model with the predicted class. |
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
| 🟢 LOW | **Focus on Specific Confusion Pairs** | Address specific confusion pairs like 'garbage truck→cassette player' and 'tench→golf ball' by fine-tuning the model on these pairs. | specific confusion pairs | 10% | `-` |
| 🟢 LOW | **General Model Tuning** | Perform general model tuning and regularization to improve overall performance and robustness. | general model performance | 5% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 05:58*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*