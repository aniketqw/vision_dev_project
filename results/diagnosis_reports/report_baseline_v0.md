# VisionDev Diagnostic Report
**Generated:** 2026-11-29 11:19  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261129_111545.json`  
**Misclassified log:** `misclassified_20261129_111545.json`  
**Model:** CIFAR-10 · 32×32 px · 3 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **69.19%** |
| Best Epoch | 2 |
| Final Train Loss | 0.5987 |
| Final Val Loss | 0.8799 |
| Total Misclassified | 10776 |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 0 | 0.5784 | 0.5784 | 0.5726 | 4216 |
| 1 | 0.6521 | 0.6521 | 0.6477 | 3479 |
| 2 | 0.6919 | 0.6919 | 0.6935 | 3081 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 108 | 2.1% | 0.4939 |
| **jpeg** | 67 | 1.3% | 0.4302 |
| **pixelate** | 2 | 0.0% | 0.2706 |
| **noise** | 18 | 0.4% | 0.5255 |
| **none** | 4913 | 96.2% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| cat | dog | 425 |
| truck | automobile | 251 |
| deer | bird | 232 |
| airplane | ship | 225 |
| dog | cat | 213 |
| horse | dog | 182 |
| bird | dog | 179 |
| deer | horse | 151 |
| bird | deer | 145 |
| automobile | truck | 143 |
| ship | airplane | 140 |
| cat | bird | 129 |
| deer | dog | 128 |
| dog | bird | 120 |
| frog | cat | 120 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 108 failures (2.1%)

**Most misclassified true classes:** bird (28), airplane (19), cat (16), dog (15), truck (8)  
**Most common wrong predictions:** dog (25), ship (19), cat (17), airplane (12), bird (10)  
**Avg distortion confidence:** 0.4939  
**Epoch distribution:** ep0:75 · ep1:17 · ep2:16

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `2d00551e98358a45f1df5cfbf873f3e5f41aea70.png` | ⭕ typical · d=1.815 | bird | horse | `0.4892` |
| 2 | `b3474c027afe58df1664328c636113ea6f99fe4f.png` | ⭕ typical · d=1.914 | bird | horse | `0.5826` |
| 3 | `41500e181efd6ccc417831a6e12c81cbb3c05b37.png` | ⭕ typical · d=2.873 | horse | dog | `0.2573` |
| 4 | `9542fb1328d95af8c54574dccaada469a0f6d32e.png` | ⚠️ outlier · d=30.038 | airplane | dog | `0.4619` |
| 5 | `9b7f03c5e2cd20ef5965bc2b17ff66b5810e69a9.png` | ⚠️ outlier · d=27.251 | cat | dog | `0.6675` |
| 6 | `e0038a791a221899db02fef4332301a0b95a154d.png` | ⚠️ outlier · d=26.543 | cat | dog | `0.2932` |

#### Turn 1 — Visual Observations (no labels)

> ### Image 1:
> - **ARTIFACTS:** The blur is most pronounced in the **top-left** corner, where there are **blur halos**. The edges of the image appear softened, and the texture is lost in this region.
> - **SURVIVING STRUCTURE:** The **silhouette outlines** of the ostrich's head are still visible, particularly the eye and beak. The dominant hue is a mix of brown and white, which is recognizable despite the blur.
> - **MOST DEGRADED:** The **top-left corner** and the **edges** of the image are the most destroyed, with the blur halos and loss of fine detail.
> - **COMMON PATTERN:** The **silhouette outlines** are the most consistent visual element across all images.
> 
> ### Image 2:
> - **ARTIFACTS:** The blur is most evident in the **center**, where there is a **mosaic tile-like pattern**. The image appears to be broken into small, square blocks, indicating a blocky blur.
> - **SURVIVING STRUCTURE:** The **silhouette outlines** of the ostrich are still discernible, particularly the eye and beak. The dominant hue is a mix of brown and white.
> - **MOST DEGRADED:** The **center** of the image is the most destroyed, with the blocky blur pattern obscuring fine details.
> - **COMMON PATTERN:** The **silhouette outlines** are the most consistent visual element across all images.
> 
> ### Image 3:
> - **ARTIFACTS:** The blur is most pronounced in the **background**, where there is a **mosaic tile-like pattern**. The edges of the image are also softened, with a **speckle pattern**.
> - **SURVIVING STRUCTURE:** The **silhouette outlines** of the horse are still visible, particularly the eye and the shape of the head. The dominant hue is a mix of white and gray.
> - **MOST DEGRADED:** The **background** and the **edges** are the most destroyed, with the speckle pattern and loss of fine detail.
> - **COMMON PATTERN:** The **silhouette outlines** are the most consistent visual element across all images.
> 
> ### Image 4:
> - **ARTIFACTS:** The blur is most evident in the **entire image**, with a **mosaic tile-like pattern** throughout. The image appears broken into small, square blocks.
> - **SURVIVING STRUCTURE:** The **silhouette outlines** of the airplane are barely visible, with the dominant hue being yellow and black.
> - **MOST DEGRADED:** The **entire image** is the most destroyed, with the blocky blur pattern obscuring all fine details.
> - **COMMON PATTERN:** The **silhouette outlines** are the most consistent visual element across all images.
> 
> ### Image 5:
> - **ARTIFACTS:** The blur is most pronounced in the **entire image**, with a **mosaic tile-like pattern** throughout. The image appears broken into small, square blocks.
> - **SURVIVING STRUCTURE:** The **silhouette outlines** of the cat are barely visible, with the dominant hue being orange and white.
> - **MOST DEGRADED:** The **entire image** is the most destroyed, with the blocky blur pattern obscuring all fine details.
> - **COMMON PATTERN:** The **silhouette outlines** are the most consistent visual element across all images.
> 
> ### Image 6:
> - **ARTIFACTS:** The blur is most evident in the **entire image**, with a **mosaic tile-like pattern** throughout. The image appears broken into small, square blocks.
> - **SURVIVING STRUCTURE:** The **silhouette outlines** of the dog are barely visible, with the dominant hue being brown and white.
> - **MOST DEGRADED:** The **entire image** is the most destroyed, with the blocky blur pattern obscuring all fine details.
> - **COMMON PATTERN:** The **silhouette outlines** are the most consistent visual element across all images.

#### 🔧 Verification Tool Results

> • Blur accounts for 2.1% of all failures (108 images). Most commonly misclassified: bird(28), airplane(19), cat(16). Most common wrong predictions: dog(25), ship(19), cat(17). Avg distortion classifier confidence: 0.4939.
> • Failures declined across epochs (69% → 15%) — model is learning but not converging fully.
> • Top confusion pairs for blur: bird→dog (25 cases), airplane→ship (19 cases), cat→cat (17 cases)

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The mosaic tile-like pattern and blocky blur are present in all images and explain the wrong predictions.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (bird, horse, airplane) fail due to the same visual artifact (mosaic tile-like pattern and blocky blur), while the outlier images (cat) fail due to a different mechanism (ambiguous features and background).

**❌ What Misled the Model**

> The silhouette outlines of the animals are still recognizable despite the blur, leading the model to predict the wrong class.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, but the tagger's confidence in the wrong predictions is high, indicating that the model is indeed misled by the visual artifacts.

**🎯 Root Cause**

> The model is misled by the recognizable silhouette outlines of the animals, which are similar to the predicted classes despite the blur.

### 4.2  Jpeg — 67 failures (1.3%)

**Most misclassified true classes:** cat (13), automobile (10), truck (8), deer (6), ship (6)  
**Most common wrong predictions:** dog (17), automobile (12), airplane (9), ship (8), horse (5)  
**Avg distortion confidence:** 0.4302  
**Epoch distribution:** ep0:54 · ep1:8 · ep2:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `99d2f1dc7e5649c4a875b54aaaec2b2f485e55b8.png` | ⭕ typical · d=3.017 | deer | horse | `0.8390` |
| 2 | `effb6d2bef6c46220513ebc1a10222cc798ade15.png` | ⭕ typical · d=3.677 | horse | dog | `0.4688` |
| 3 | `80c991285f1d7b3b8e02b2d28fbe617a379623d6.png` | ⭕ typical · d=3.942 | horse | dog | `0.2971` |
| 4 | `0bdbe7a63391dc44262603934e0213acc920f98d.png` | ⚠️ outlier · d=28.459 | dog | cat | `0.5066` |
| 5 | `e425d46052fff4cea1f736b95a9abe199aa0ebda.png` | ⚠️ outlier · d=27.450 | horse | truck | `0.6216` |
| 6 | `08a32dbdeb967d3bddc65acbf11b13da215cfe2b.png` | ⚠️ outlier · d=26.436 | cat | horse | `0.4457` |

#### Turn 1 — Visual Observations (no labels)

> ### Image 1:
> - **ARTIFACTS:** The top-left corner shows a 8×8 block grid pattern, indicative of JPEG compression artifacts. The edges of the image also exhibit some blurring.
> - **SURVIVING STRUCTURE:** The silhouette of a horse is recognizable, with the main body and head being distinguishable. The background is indistinct but appears to be a light color.
> - **MOST DEGRADED:** The top-left corner and edges are the most affected by the blocky artifacts and blurring.
> - **COMMON PATTERN:** The silhouette of a horse is the common element across this image.
> 
> ### Image 2:
> - **ARTIFACTS:** The center of the image displays a 8×8 block grid pattern, with some blurring around the edges. The top-left corner also shows some blockiness.
> - **SURVIVING STRUCTURE:** The silhouette of a horse is still recognizable, with the main body and head being distinguishable. The background is light and indistinct.
> - **MOST DEGRADED:** The center and top-left corner are the most affected by the blocky artifacts and blurring.
> - **COMMON PATTERN:** The silhouette of a horse is the common element across this image.
> 
> ### Image 3:
> - **ARTIFACTS:** The top-left corner shows a 8×8 block grid pattern, with some blurring around the edges. The center of the image also shows some blockiness.
> - **SURVIVING STRUCTURE:** The silhouette of a horse is recognizable, with the main body and head being distinguishable. The background is light and indistinct.
> - **MOST DEGRADED:** The top-left corner and center are the most affected by the blocky artifacts and blurring.
> - **COMMON PATTERN:** The silhouette of a horse is the common element across this image.
> 
> ### Image 4:
> - **ARTIFACTS:** The entire image is heavily distorted with a 8×8 block grid pattern, especially in the center and edges. There is significant blurring and distortion throughout.
> - **SURVIVING STRUCTURE:** The image is unrecognizable, with no clear silhouette or distinct features.
> - **MOST DEGRADED:** The entire image is equally affected by the blocky artifacts and blurring.
> - **COMMON PATTERN:** The silhouette of a horse is the common element across this image, but it is unrecognizable due to the distortion.
> 
> ### Image 5:
> - **ARTIFACTS:** The top-left corner shows a 8×8 block grid pattern, with some blurring around the edges. The center of the image also shows some blockiness.
> - **SURVIVING STRUCTURE:** The silhouette of a horse is recognizable, with the main body and head being distinguishable. The background is light and indistinct.
> - **MOST DEGRADED:** The top-left corner and center are the most affected by the blocky artifacts and blurring.
> - **COMMON PATTERN:** The silhouette of a horse is the common element across this image.
> 
> ### Image 6:
> - **ARTIFACTS:** The top-left corner shows a 8×8 block grid pattern, with some blurring around the edges. The center of the image also shows some blockiness.
> - **SURVIVING STRUCTURE:** The silhouette of a horse is recognizable, with the main body and head being distinguishable. The background is light and indistinct.
> - **MOST DEGRADED:** The top-left corner and center are the most affected by the blocky artifacts and blurring.
> - **COMMON PATTERN:** The silhouette of a horse is the common element across this image.
> 
> ### Summary:
> - **ARTIFACTS:** The common pattern across all images is the 8×8 block grid pattern, which is indicative of JPEG compression artifacts.
> - **SURVIVING STRUCTURE:** The silhouette of a horse is the common element across all images, although it is more recognizable in the typical images (1-3) and less so in the outlier images (4-6).
> - **MOST DEGRADED:** The top-left corner and center regions are the most affected by the blocky artifacts and blurring in all images.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 1.3% of all failures (67 images). Most commonly misclassified: cat(13), automobile(10), truck(8). Most common wrong predictions: dog(17), automobile(12), airplane(9). Avg distortion classifier confidence: 0.4302.
> • 81% of jpeg failures in epoch 0 — model never learned to handle this distortion type. Strong signal: add this distortion to training augmentation.
> • Top confusion pairs for jpeg: cat→dog (17 cases), automobile→automobile (12 cases), truck→airplane (9 cases)

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The 8×8 block grid pattern indicative of JPEG compression artifacts is present in all images and most directly explains the wrong prediction.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (1-3) fail due to the same reason (JPEG compression artifacts), while the outlier images (4-6) fail due to a different mechanism (distortion and blurring).

**❌ What Misled the Model**

> The blocky artifacts and blurring in the top-left corner and center regions of the images resemble the features of the predicted class (horse, dog, cat).

**📊 Confidence Assessment**

> The distortion is obvious at 32×32 resolution, as the blocky artifacts and blurring are clearly visible. The tagger confidence shown is indicative of the model's reliance on these artifacts to predict the wrong class.

**🎯 Root Cause**

> The model misclassifies due to its reliance on the blocky artifacts and blurring in the images, which visually resemble the features of the predicted class.

### 4.3  Pixelate — 2 failures (0.0%)

**Most misclassified true classes:** deer (1), truck (1)  
**Most common wrong predictions:** ship (1), horse (1)  
**Avg distortion confidence:** 0.2706  
**Epoch distribution:** ep0:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `f897316cc702fe8d94956cfb5635abe77226aef7.png` | ⭕ typical · d=7.880 | truck | horse | `0.2782` |
| 2 | `f70a69d8714e47c19ad3c05c21c14eaf8483b52a.png` | ⭕ typical · d=7.880 | deer | ship | `0.2631` |

#### Turn 1 — Visual Observations (no labels)

> ### Image 1:
> - **ARTIFACTS**: The image exhibits a 8×8 block grid pattern, particularly noticeable in the center and edges. The blocks appear to be uniform in size and color, suggesting a mosaic-like distortion.
> - **SURVIVING STRUCTURE**: There are faint color blobs and some spatial layout visible, especially in the center where the grid is less pronounced. The dominant hue seems to be a mix of green and blue tones.
> - **MOST DEGRADED**: The edges and corners of the image are the most destroyed, with the block grid pattern being most evident there. The center is less affected but still shows the grid pattern.
> - **COMMON PATTERN**: The 8×8 block grid pattern is the common visual element across both images.
> 
> ### Image 2:
> - **ARTIFACTS**: This image also shows a 8×8 block grid pattern, similar to Image 1, but the blocks appear more blurred and less uniform. The distortion is more pronounced in the center and edges.
> - **SURVIVING STRUCTURE**: The image retains some silhouette outlines and spatial layout, particularly in the center where the grid is less blurred. The dominant hue seems to be a mix of blue and white tones.
> - **MOST DEGRADED**: The edges and corners are the most destroyed, with the grid pattern being more blurred and less defined. The center is less affected but still shows the grid pattern.
> - **COMMON PATTERN**: The 8×8 block grid pattern is the common visual element across both images.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.0% of all failures (2 images). Most commonly misclassified: deer(1), truck(1). Most common wrong predictions: ship(1), horse(1). Avg distortion classifier confidence: 0.2706.
> • 100% of pixelate failures in epoch 0 — model never learned to handle this distortion type. Strong signal: add this distortion to training augmentation.
> • Top confusion pairs for pixelate: deer→ship (1 cases), truck→horse (1 cases)

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> 8×8 block grid pattern

**⭕↔⚠️  Typical vs Outlier**

> Both images exhibit the same 8×8 block grid pattern, which is the common visual element across both images. The typical image (Image 1) has a more uniform block pattern, while the outlier image (Image 2) has a more blurred and less uniform block pattern.

**❌ What Misled the Model**

> The grid pattern in both images visually resembles the features of the predicted classes (horse and ship). The model might have been misled by the grid pattern, which could be mistaken for the features of the predicted classes.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, but the tagger confidence is relatively low (0.2782 and 0.2631), indicating that the model is not very confident in its predictions. This suggests that the model might be relying on the grid pattern to make its predictions, which is not a reliable feature for distinguishing between the classes.

**🎯 Root Cause**

> The model's reliance on the 8×8 block grid pattern as a feature for class prediction, which is not a reliable distinguishing feature for the classes.

### 4.4  Noise — 18 failures (0.4%)

**Most misclassified true classes:** cat (3), deer (3), ship (3), frog (2), bird (2)  
**Most common wrong predictions:** bird (4), airplane (3), dog (3), frog (2), horse (2)  
**Avg distortion confidence:** 0.5255  
**Epoch distribution:** ep0:13 · ep1:3 · ep2:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `923c037ae29d5a008d26c7eed55b179065fdc7c2.png` | ⭕ typical · d=1.065 | deer | bird | `0.7050` |
| 2 | `ae965fede06261b355c47b7eec3fffb53a1b2390.png` | ⭕ typical · d=1.482 | deer | bird | `0.5860` |
| 3 | `72f2a3ad3b4d17cb9e641b2b7c85d6724fd55d5b.png` | ⭕ typical · d=5.092 | horse | frog | `0.3417` |
| 4 | `30e71851ca96d829d75862efb09742241670337f.png` | ⚠️ outlier · d=23.037 | dog | cat | `0.5391` |
| 5 | `8edbe5432c46445a6cd1048bf4866d2498eca527.png` | ⚠️ outlier · d=22.191 | truck | automobile | `0.5773` |
| 6 | `45c8a28ad186d5bddb6e56860a8395a13b4b5485.png` | ⚠️ outlier · d=21.804 | ship | airplane | `0.4109` |

#### Turn 1 — Visual Observations (no labels)

> ### Image 1:
> **ARTIFACTS:** The entire image appears to be blurred, with a soft focus effect. The noise seems to be uniformly distributed across the image, affecting the edges and the background equally.
> 
> **SURVIVING STRUCTURE:** The silhouette of a small animal, possibly a fox or a similar creature, is faintly visible. The color blobs are discernible, but the details are lost due to the blurring.
> 
> **MOST DEGRADED:** The edges and finer details of the animal are the most destroyed, making it difficult to distinguish specific features.
> 
> **COMMON PATTERN:** The common visual element across all images is the presence of noise affecting the entire image uniformly.
> 
> ### Image 2:
> **ARTIFACTS:** The image exhibits a speckle pattern, with small, scattered noise dots throughout the image. The noise is more pronounced in the center and edges, while the background seems less affected.
> 
> **SURVIVING STRUCTURE:** The silhouette of a deer or similar animal is faintly visible. The color blobs are present, but the speckle pattern obscures finer details.
> 
> **MOST DEGRADED:** The center and edges of the image are the most destroyed, with the speckle pattern making it difficult to discern specific features.
> 
> **COMMON PATTERN:** The common visual element across all images is the presence of noise affecting the entire image uniformly.
> 
> ### Image 3:
> **ARTIFACTS:** The image shows a 8×8 block grid pattern, with distinct blocks of color. The noise is concentrated in the blocks, creating a mosaic-like effect.
> 
> **SURVIVING STRUCTURE:** The silhouette of a horse or similar animal is faintly visible. The color blobs are present, but the block grid makes it difficult to discern finer details.
> 
> **MOST DEGRADED:** The blocks in the image are the most destroyed, with the grid pattern obscuring finer details.
> 
> **COMMON PATTERN:** The common visual element across all images is the presence of noise affecting the entire image uniformly.
> 
> ### Image 4:
> **ARTIFACTS:** The image shows a speckle pattern, with small, scattered noise dots throughout the image. The noise is more pronounced in the center and edges, while the background seems less affected.
> 
> **SURVIVING STRUCTURE:** The silhouette of a puppy or similar animal is faintly visible. The color blobs are present, but the speckle pattern obscures finer details.
> 
> **MOST DEGRADED:** The center and edges of the image are the most destroyed, with the speckle pattern making it difficult to discern specific features.
> 
> **COMMON PATTERN:** The common visual element across all images is the presence of noise affecting the entire image uniformly.
> 
> ### Image 5:
> **ARTIFACTS:** The image shows a 8×8 block grid pattern, with distinct blocks of color. The noise is concentrated in the blocks, creating a mosaic-like effect.
> 
> **SURVIVING STRUCTURE:** The silhouette of a van or similar vehicle is faintly visible. The color blobs are present, but the block grid makes it difficult to discern finer details.
> 
> **MOST DEGRADED:** The blocks in the image are the most destroyed, with the grid pattern obscuring finer details.
> 
> **COMMON PATTERN:** The common visual element across all images is the presence of noise affecting the entire image uniformly.
> 
> ### Image 6:
> **ARTIFACTS:** The image shows a speckle pattern, with small, scattered noise dots throughout the image. The noise is more pronounced in the center and edges, while the background seems less affected.
> 
> **SURVIVING STRUCTURE:** The silhouette of a ship or similar vessel is faintly visible. The color blobs are present, but the speckle pattern obscures finer details.
> 
> **MOST DEGRADED:** The center and edges of the image are the most destroyed, with the speckle pattern making it difficult to discern specific features.
> 
> **COMMON PATTERN:** The common visual element across all images is the presence of noise affecting the entire image uniformly.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.4% of all failures (18 images). Most commonly misclassified: cat(3), deer(3), ship(3). Most common wrong predictions: bird(4), airplane(3), dog(3). Avg distortion classifier confidence: 0.5255.
> • 72% of noise failures in epoch 0 — model never learned to handle this distortion type. Strong signal: add this distortion to training augmentation.
> • Top confusion pairs for noise: cat→bird (4 cases), deer→airplane (3 cases), ship→dog (3 cases)

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Speckle pattern and block grid noise affecting the entire image uniformly.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (deer, horse, dog, truck, ship) fail due to the same speckle pattern and block grid noise, while the outlier (dog) has a different speckle pattern.

**❌ What Misled the Model**

> The speckle pattern and block grid noise in the images caused the model to misclassify the images, as the noise visually resembled the predicted class.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, but the speckle pattern and block grid noise are visually obvious and affect the entire image uniformly, leading to low confidence in the model's predictions.

**🎯 Root Cause**

> The speckle pattern and block grid noise visually resemble the features of the predicted class, leading to misclassification.

### 4.5  None — 4913 failures (96.2%)

**Most misclassified true classes:** cat (799), deer (671), bird (624), dog (515), truck (459)  
**Most common wrong predictions:** dog (994), bird (688), ship (507), cat (488), airplane (478)  
**Avg distortion confidence:** 0.0000  
**Epoch distribution:** ep0:4072 · ep1:501 · ep2:340

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `089c1318ea26b55da09ea606b54e502025a360c8.png` | ⭕ typical · d=1.117 | deer | dog | `0.0000` |
| 2 | `027ef94499783bc3d254de659bc994fd13673fcf.png` | ⭕ typical · d=1.590 | bird | dog | `0.0000` |
| 3 | `038fbc0f254d86847acb970319b561775a5a0b50.png` | ⭕ typical · d=1.660 | bird | horse | `0.0000` |
| 4 | `010036e562a53a6adcea7e630cd3db3cf693e0dc.png` | ⚠️ outlier · d=29.015 | automobile | ship | `0.0000` |
| 5 | `0f51181a2617cef46fa522582ed69468e5fe4e68.png` | ⚠️ outlier · d=28.334 | deer | bird | `0.0000` |
| 6 | `0ab9a78f826e8d88879290f967ea5a3f45de3b9f.png` | ⚠️ outlier · d=27.619 | cat | bird | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> ### Image 1:
> - **QUALITY CHECK:** The image appears clean with no visible degradation.
> - **CONTENT:** The image shows a small animal, possibly a deer or a similar creature, with a reddish-brown body and a white underbelly. The animal is in profile, facing left. The background is plain and light-colored, which contrasts with the animal's darker features.
> - **AMBIGUITY:** The small size of the animal and the plain background make it somewhat ambiguous, but the distinct coloration and shape are clear enough to identify it as an animal.
> 
> ### Image 2:
> - **QUALITY CHECK:** The image appears clean with no visible degradation.
> - **CONTENT:** This image shows a large bird, possibly an ostrich, with a long neck and legs. The bird is in profile, facing left. The background is plain and light-colored, similar to the previous image, which contrasts with the bird's darker features.
> - **AMBIGUITY:** The bird's size and distinct features make it recognizable, but the plain background could make it slightly ambiguous.
> 
> ### Image 3:
> - **QUALITY CHECK:** The image appears clean with no visible degradation.
> - **CONTENT:** This image shows a small animal, possibly a sheep or goat, with a light-colored body and darker legs. The animal is in profile, facing left. The background is plain and light-colored, similar to the previous images, which contrasts with the animal's darker features.
> - **AMBIGUITY:** The small size and plain background make it somewhat ambiguous, but the distinct shape and coloration are clear enough to identify it as an animal.
> 
> ### Image 4:
> - **QUALITY CHECK:** The image appears clean with no visible degradation.
> - **CONTENT:** This image shows a small toy car, possibly a sedan, with a bright orange body and a white roof. The car is in profile, facing left. The background is plain and light-colored, which contrasts with the car's bright color.
> - **AMBIGUITY:** The small size and distinct shape make it recognizable, but the plain background could make it slightly ambiguous.
> 
> ### Image 5:
> - **QUALITY CHECK:** The image appears clean with no visible degradation.
> - **CONTENT:** This image shows a small animal, possibly a deer or a similar creature, with a reddish-brown body and a white underbelly. The animal is in profile, facing left. The background is plain and light-colored, which contrasts with the animal's darker features.
> - **AMBIGUITY:** The small size and distinct coloration make it recognizable, but the plain background could make it slightly ambiguous.
> 
> ### Image 6:
> - **QUALITY CHECK:** The image appears clean with no visible degradation.
> - **CONTENT:** This image shows a small animal, possibly a cat, with a light-colored body and darker markings. The animal is in profile, facing left. The background is plain and light-colored, similar to the previous images, which contrasts with the animal's darker features.
> - **AMBIGUITY:** The small size and distinct shape make it recognizable, but the plain background could make it slightly ambiguous.
> 
> ### COMMON PATTERN:
> - Across all images, the common visual element is the **profile view** of the objects. This is a consistent feature in all images, making it a key aspect of the visual pattern.

#### 🔧 Verification Tool Results

> • None accounts for 96.2% of all failures (4913 images). Most commonly misclassified: cat(799), deer(671), bird(624). Most common wrong predictions: dog(994), bird(688), ship(507). The tagger found no distortion in these images.
> • 83% of no-distortion failures are in epoch 0 — the model is simply undertrained on these images; more training may help.
> • Top confusion pairs for none: cat→dog (994 cases), deer→bird (688 cases), bird→ship (507 cases)

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Profile view of the objects

**⭕↔⚠️  Typical vs Outlier**

> The typical images (deer, bird, sheep, cat) fail due to visual ambiguity between classes, while the outlier (automobile) fails due to a likely wrong label.

**❌ What Misled the Model**

> The profile view of the objects can be visually ambiguous between classes, leading the model to misclassify them.

**📊 Confidence Assessment**

> The images appear clean at 32×32 resolution, and the tagger found no distortion, which suggests the model's failure is due to visual ambiguity.

**🎯 Root Cause**

> The profile view of the objects can be visually ambiguous between classes, leading the model to misclassify them.

---

## 5. Model Blind Spot Summary  _(RAG-grounded, agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model is misled by the recognizable silhouette outlines of the animals, which are similar to the predicted classes despite the blur. |
| **jpeg** | The model misclassifies due to its reliance on the blocky artifacts and blurring in the images, which visually resemble the features of the predicted class. |
| **pixelate** | The model's reliance on the 8×8 block grid pattern as a feature for class prediction, which is not a reliable distinguishing feature for the classes. |
| **noise** | The speckle pattern and block grid noise visually resemble the features of the predicted class, leading to misclassification. |
| **none** | The profile view of the objects can be visually ambiguous between classes, leading the model to misclassify them. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above — not hardcoded.

| Priority | Recommendation | Description | Addresses | Est. Impact |
|----------|---------------|-------------|-----------|-------------|
| 🔴 HIGH | **See raw LLM output** | ```json {   "$defs": {     "Recommendation": {       "description": "One prioritised recommendation generated from the failure analysis.",       "properties": {         "priority": {           "description": "Impact priority: HIGH \| MEDIUM \| LOW",           "enum": ["HIGH", "MEDIUM", "LOW"],           "title": "Priority",           "type": "string"         },         "title": {           "description": "Short title (5–10 words)",           "title": "Title",           "type": "string"         },  | all | unknown |

---

*Report generated by `visiondev diagnose` · 2026-11-29 11:19*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*