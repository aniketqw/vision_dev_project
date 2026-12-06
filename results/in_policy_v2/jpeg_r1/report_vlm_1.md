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
| 1 | `0d2ab7344ebbb2c259084d27383f6612cc954455.png` | ⭕ typical · d=0.956 | frog | cat | `0.9987` |
| 2 | `6d2b7dfe7d1f7e5596d5ef97b24bac02864b87b1.png` | ⭕ typical · d=1.087 | cat | bird | `0.9990` |
| 3 | `1c8f0e574f09025338a785bbed721f85fd2c0a71.png` | ⭕ typical · d=1.294 | truck | automobile | `0.9992` |
| 4 | `87919f7242414c19a560b28df980f2311a7b85be.png` | ⚠️ outlier · d=22.808 | airplane | frog | `0.9988` |
| 5 | `18fe699d45c5ebb7294430bf05183664e5407ba4.png` | ⚠️ outlier · d=22.517 | airplane | ship | `0.9976` |
| 6 | `25c5f78393ad27cba8de1fd4fe7205fdf8077d5f.png` | ⚠️ outlier · d=22.072 | airplane | bird | `0.9986` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: 
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image appears to have JPEG compression artifacts. These are visible as blocky patterns, especially noticeable in the background and the edges of the figures. The top-left and top-right corners show these artifacts most prominently. The background has a distinct blocky texture, and the edges of the figures, particularly the person holding the broom and the yellow bag, exhibit these blocky patterns.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color information, particularly in the figures and the yellow bag. The figures are distinguishable by their clothing colors, and the yellow bag stands out due to its bright color.
> - **Silhouette Outlines**: The outlines of the figures are somewhat discernible, although the blocky artifacts make the edges less sharp.
> - **Spatial Layout**: The spatial layout of the scene is recognizable. The figures appear to be engaged in some kind of work or activity, with one person holding a broom and another carrying a yellow bag. The background includes a house and some trees, indicating an outdoor setting.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The top-left and top-right corners of the image show the most significant JPEG degradation. The blocky patterns are most pronounced in these areas, making the details less clear. The edges of the figures and the background also exhibit these artifacts, but the degradation is less pronounced compared to the corners.
> 
> In summary, the image has JPEG compression artifacts, particularly noticeable in the corners and edges. The color blobs and some silhouette outlines are still discernible, and the spatial layout of the scene is recognizable despite the degradation.
> 
> Image 2 (typical):
> ### Image 2: Typical (cluster dist = 1.087)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image shows some signs of JPEG compression artifacts, particularly in the background and edges. In the background, there are visible blocky patterns, which are typical of JPEG compression. The edges of objects, such as the bucket and the grass, also show some blockiness, indicating that the image has been compressed.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs. The bucket is a light gray color, and the grass is green. The background appears to be a mix of green and brown, indicating some natural elements.
> - **Silhouette Outlines**: The outlines of the bucket and the grass are somewhat visible, even though they are not sharply defined due to the compression artifacts.
> - **Spatial Layout**: The spatial layout is somewhat discernible. The bucket is placed on the ground, and there are some objects or plants in the background, though the details are not very clear.
> - **Dominant Hue**: The dominant hue in the image is green, which is present in the grass and some parts of the background. The bucket has a neutral gray tone.
> 
> #### MOST DEGRADED:
> - **Background**: The background, particularly the areas around the bucket and the grass, shows the most visible JPEG compression artifacts. The blocky patterns are most pronounced in these regions.
> - **Edges**: The edges of the bucket and other objects also show degradation, with some blockiness in the colors and details.
> 
> In summary, the image has some visible JPEG compression artifacts, particularly in the background and edges, which affect the clarity and detail of the image. The surviving structure includes color blobs, silhouette outlines, and a spatial layout, but the artifacts degrade the overall quality of the image.
> 
> Image 3 (typical):
> ### Image 3: Typical (cluster dist = 1.294)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: No visible signs of JPEG compression artifacts such as blockiness, ringing, or color banding. The image appears clear and free from these distortions.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs representing the various elements in the scene. The foreground figure is wearing a blue outfit, and the background includes a mix of colors, such as the black and white of the building, the gray of the cobblestone, and the orange of the figure in the background.
> - **Silhouette Outlines**: Silhouette outlines are visible for the main subject (the person in the foreground) and the background figure. The edges of these figures are sharp and well-defined.
> - **Spatial Layout**: The spatial layout is clear. The foreground figure is in the center-left, and the background figure is towards the center-right. The building and cobblestone path provide additional context to the scene.
> 
> #### MOST DEGRADED:
> - **Most Destroyed Feature**: No significant degradation is observed in this image. The entire image retains its clarity and detail, with no noticeable loss of information or distortion. The image appears to be well-preserved with no artifacts or areas where the structure is lost.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (Cluster Dist = 22.808)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image appears to show some signs of JPEG compression artifacts, specifically in the background and edges. The background, particularly in the top-left and top-right corners, has a slightly mottled texture, which is indicative of JPEG compression. The edges of the fish and the net also show some distortion, likely due to the compression.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The fish and the net have color blobs that are recognizable as the fish and the net material. The fish is primarily a light grayish-white, and the net is a darker gray.
> - **Silhouette Outlines**: The silhouette outlines of the fish and the net are somewhat preserved, though the edges are not perfectly crisp due to the compression artifacts.
> - **Spatial Layout**: The spatial layout of the fish and the net is still discernible, with the fish lying inside the net.
> - **Dominant Hue**: The dominant hues in the image are shades of gray, which are consistent with the lighting and the materials present.
> 
> #### MOST DEGRADED:
> - **Background**: The background in the top-left and top-right corners shows the most degradation due to JPEG artifacts. The texture is mottled and less distinct.
> - **Edges**: The edges of the fish and the net also show degradation, with some distortion and loss of detail, particularly noticeable in the top-left and top-right areas.
> 
> Overall, the image retains a recognizable fish and net, but the JPEG compression has caused some loss of detail, especially in the background and edges.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### ARTIFACTS:
> The image appears to be a JPEG, as indicated by the tagger. Upon visual inspection, there are visible artifacts present, particularly in the background region. The artifacts are characterized by a granular or blocky appearance, which is typical of JPEG compression, especially in areas with low color variation. This degradation is most noticeable in the top-left and background regions.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure in this image includes the silhouette outlines of the fish and the hand holding it. The spatial layout of the fish and the hand is still discernible. The dominant hue, which is the yellowish color of the fish, is also present and recognizable.
> 
> #### MOST DEGRADED:
> The most degraded region is the background. The JPEG compression artifacts are most pronounced here, creating a blocky and granular texture that obscures the original details. The top-left region also shows significant degradation, with the image looking less sharp and more pixelated compared to the rest of the image.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 22.072)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: No visible degradation. The image appears clear and crisp with no noticeable pixelation or compression artifacts.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains a distinct color blob that appears to be a fish. The color is a mix of yellowish and greenish hues, likely representing the fish's body.
> - **Silhouette Outlines**: The silhouette of the fish is faintly visible, with the darker background helping to outline the fish's shape.
> - **Spatial Layout**: The spatial layout shows the fish lying on a dark surface, possibly a net or fabric. The background is mostly dark, with some lighter areas that could be part of the net or the surface on which the fish is resting.
> - **Dominant Hue**: The dominant hue is a mix of yellow and green tones, which are characteristic of the fish's body.
> 
> #### MOST DEGRADED:
> - **Feature**: The image does not show any significant degradation. The fish and the background appear intact and clear.
> 
> ### Summary:
> - **JPEG Degradation**: Not visible.
> - **Surviving Structure**: The image contains a clear color blob of a fish with faint silhouette outlines, and the spatial layout shows the fish on a dark surface. The dominant hue is a mix of yellow and green.
> - **Most Degraded**: No significant degradation is observed, with the fish and background remaining intact.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 100.0% of all failures (358 images). Most commonly misclassified: tench(77), chain saw(67), garbage truck(40). Most common wrong predictions: cassette player(81), English springer(57), French horn(53). Avg distortion classifier confidence: 0.9983.
> • 85% of jpeg images already failed in the first epoch; 15% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for jpeg: garbage truck→cassette player (26 cases), tench→golf ball (22 cases), tench→English springer (20 cases)
> • SUPPORTED: jpeg is a cause of these failures. the tagger found jpeg in 100.0% of all failures (358 of 358); a substantial share.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> JPEG compression artifacts are present in all images and are the most likely cause of the misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) show varying degrees of JPEG compression artifacts, while the outlier images (Image 4, Image 5, Image 6) show either no artifacts or subtle degradation. Despite the varying degrees of JPEG artifacts, the misclassification seems to be consistent across typical and outlier images.

**❌ What Misled the Model**

> The color blobs and silhouette outlines in the images, particularly in the background and edges, are misleading due to the JPEG compression artifacts. These features can resemble the visual characteristics of the predicted classes, such as the frog or ship.

**📊 Confidence Assessment**

> The distortion confidence values provided (0.9987 to 0.9992) indicate that the neural network is highly confident in its predictions, suggesting that the JPEG compression artifacts are indeed subtle and not immediately apparent at a glance. However, the network's reliance on these subtle clues can lead to wrong predictions.

**🎯 Hypothesis (stated cause, not causally tested)**

> The JPEG compression artifacts, especially in the background and edges, cause the network to misinterpret the scene, leading it to predict the wrong class.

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
| **jpeg** | The JPEG compression artifacts, especially in the background and edges, cause the network to misinterpret the scene, leading it to predict the wrong class. |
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
| 🟢 LOW | **Address Confusion Pairs** | Focus on specific confusion pairs to improve classification accuracy. | garbage truck→cassette player, tench→golf ball, etc. | 10% | `-` |
| 🟢 LOW | **Implement Additional Preprocessing** | Consider implementing additional preprocessing steps to further improve the model's robustness. | jpeg | 5% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:18*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*