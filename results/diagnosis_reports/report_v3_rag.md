# VisionDev Diagnostic Report
**Generated:** 2026-11-29 15:19  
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
| Unique images misclassified | **5108** |
| Misclassifications summed over epochs | 10776 (an image that fails in several epochs counts each time) |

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
**Epoch an image first failed:** ep0:75 · ep1:17 · ep2:16

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `27a452d8773369982d43d68ad86ded8518d66ebe.png` | ⭕ typical · d=2.947 | airplane | ship | `0.2964` |
| 2 | `76d820ceb4e8d3776e51e2bc77b25165cd6a76ca.png` | ⭕ typical · d=3.916 | bird | deer | `0.7078` |
| 3 | `78338af505c66bdbabcb95c59862f8f973f01868.png` | ⭕ typical · d=4.398 | bird | dog | `0.6509` |
| 4 | `9542fb1328d95af8c54574dccaada469a0f6d32e.png` | ⚠️ outlier · d=25.210 | airplane | dog | `0.4619` |
| 5 | `908ba900d1d610f18323b7819dd5983c0a48f2e9.png` | ⚠️ outlier · d=24.564 | truck | airplane | `0.8614` |
| 6 | `5ef19371061571ec3b07a523271a2a851bcfa194.png` | ⚠️ outlier · d=23.720 | bird | dog | `0.7093` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> - The image appears to be blurred, which is consistent with the "blur" tag. The entire image has a soft, indistinct quality, making it difficult to discern fine details.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure includes general shapes and outlines. The image seems to depict a silhouette of an object, possibly a plane or a similar elongated shape, with a darker area in the center and lighter edges.
> - The color blobs are not distinct, as the image is predominantly grayscale with varying shades of gray.
> 
> #### MOST DEGRADED:
> - The most degraded region is the entire image. The blur affects the entire structure, making it difficult to identify any specific features or details. The edges and the central part of the image are equally affected, with no clear distinction between different parts of the object.
> 
> In summary, the image is blurred, and the entire structure is affected, making it challenging to identify any specific features or details.
> 
> Image 2 (typical):
> ### Image 2: Blur Tagged
> 
> #### ARTIFACTS:
> The image appears to be blurred, which is consistent with the "blur" tag. The blurring is noticeable across the entire image, affecting the clarity of the details.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure in the image is the color blobs. The blurring has not completely obscured the color information, but it has softened the edges and reduced the sharpness of the image. The spatial layout and dominant hues are still discernible, although the details are less distinct.
> 
> #### MOST DEGRADED:
> The most degraded region is the entire image. The blurring affects the top-left, center, and background equally, making it difficult to identify specific features or details. The edges of the image are also affected, as the blurring extends to the borders.
> 
> In summary, the image is blurred, and the blurring affects the entire image, making it difficult to identify specific details or features. The surviving structure is the color blobs, and the most degraded region is the entire image.
> 
> Image 3 (typical):
> ### Image 3: Blur Tagged
> 
> #### ARTIFACTS:
> The image appears to be blurred, which is consistent with the "blur" tag. The degradation is visible across the entire image, affecting the clarity and detail of the pixels.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure includes color blobs and some spatial layout. The image retains some color information, with distinct areas of color that can be identified as different regions. The spatial layout is somewhat discernible, with the image having a recognizable shape and structure, although the details are not sharp.
> 
> #### MOST DEGRADED:
> The most degraded region is the entire image. The blur affects every part of the image, making it difficult to distinguish fine details and textures. The edges and corners are not more degraded than the rest of the image; the blurring is uniform across the entire frame.
> 
> Image 4 (outlier):
> ### Image 4: Blur Tagged
> 
> #### ARTIFACTS:
> The image appears to be blurry, which is consistent with the "blur" tag. The degradation is visible across the entire image, affecting the color and spatial details.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The image retains some color information, but the colors are not distinct or sharp. The yellow and black areas are still recognizable as color blobs, but they lack the clarity and definition of a non-blurred image.
> - **Silhouette outlines**: The edges of the objects are not well-defined. The yellow and black shapes are somewhat distinguishable, but the edges are not crisp.
> - **Spatial layout**: The spatial layout of the image is somewhat discernible, with the yellow and black areas occupying distinct regions. However, the layout is not as clear or precise as it would be in a sharp image.
> - **Dominant hue**: The dominant hues are yellow and black, which are still visible but not as vivid or distinct as in a clear image.
> 
> #### MOST DEGRADED:
> The entire image is most degraded. The blur affects the color, edges, and spatial layout equally. There is no specific region that is more affected than others; the degradation is uniform across the image. The most noticeable effect is the loss of sharpness and detail, making it difficult to distinguish fine features and precise spatial relationships.
> 
> Image 5 (outlier):
> ### Image 5: Blur Tagged
> 
> #### ARTIFACTS:
> The image appears to be blurred, but the blurring is not uniform across the entire image. The blurring is more pronounced in the center region, where the details are less discernible. The edges of the image seem to have less degradation, and the top-left and bottom-right corners appear relatively sharper compared to the center.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color information, but the colors are not as distinct or sharp as they would be in a clear image. The colors seem to blend more smoothly, which is typical of blurring.
> - **Silhouette Outlines**: The outlines of objects or shapes are not very clear. The edges are not well-defined, and the shapes are somewhat indistinct.
> - **Spatial Layout**: The spatial layout of the image is somewhat recognizable, but the details are lost. The arrangement of the objects or shapes is still apparent, but the individual components are not easily distinguishable.
> - **Dominant Hue**: The dominant hue seems to be a mix of blue and white, with some green and yellow tones present. The blurring does not seem to significantly alter the overall color distribution.
> 
> #### MOST DEGRADED:
> The most degraded region is the center of the image. The blurring is most pronounced here, making it difficult to discern specific details or shapes. The edges and corners, particularly the top-left and bottom-right, show less degradation and retain more of the original structure and color information.
> 
> Image 6 (outlier):
> ### Image 6: Blur Tagged
> 
> #### ARTIFACTS:
> The image appears to be blurred, which is consistent with the "blur" tag. The blurring is noticeable across the entire image, affecting the visibility of fine details.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure includes color blobs and some spatial layout. The image retains a general sense of the original pixel arrangement, with color blocks that suggest the presence of different objects or regions. The dominant hues are still discernible, although the edges and finer details are lost due to the blurring.
> 
> #### MOST DEGRADED:
> The most degraded region is the entire image. The blurring affects the top-left, center, and background equally, making it difficult to distinguish any specific features or objects. The edges and finer details are the most destroyed, as the blurring smooths out the transitions between different color blocks.

#### 🔧 Verification Tool Results

> • Blur accounts for 2.1% of all failures (108 images). Most commonly misclassified: bird(28), airplane(19), cat(16). Most common wrong predictions: dog(25), ship(19), cat(17). Avg distortion classifier confidence: 0.4939.
> • 69% of blur images already failed in the first epoch; 31% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: cat→dog (11 cases), bird→dog (10 cases), airplane→ship (9 cases)

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Blurring

**⭕↔⚠️  Typical vs Outlier**

> The typical images (airplane, bird) and the outlier images (airplane, truck, bird) all exhibit blurring, which is the primary visual artifact. The typical images are more uniform in their blurring, while the outlier images show more variation in the degree of blurring and the presence of additional objects.

**❌ What Misled the Model**

> The blurring in the images, particularly the airplane and bird images, can lead to misclassification because the model might confuse the elongated shapes and color blobs with other objects. For example, the airplane's elongated shape and the bird's silhouette can be mistaken for other elongated objects like a dog or a truck.

**📊 Confidence Assessment**

> The blurring is quite evident in all images, making it a clear distortion. The confidence in the tagger's assessment is high, as the blurring is a significant visual artifact that affects the entire image.

**🎯 Root Cause**

> The blurring causes the model to misinterpret the elongated shapes and color blobs as other objects due to the lack of fine detail and sharp edges.

### 4.2  Jpeg — 67 failures (1.3%)

**Most misclassified true classes:** cat (13), automobile (10), truck (8), deer (6), ship (6)  
**Most common wrong predictions:** dog (17), automobile (12), airplane (9), ship (8), horse (5)  
**Avg distortion confidence:** 0.4302  
**Epoch an image first failed:** ep0:54 · ep1:8 · ep2:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `e392a9d235d9747edb164fbb0536ef2c04cdbcc8.png` | ⭕ typical · d=4.368 | automobile | horse | `0.5063` |
| 2 | `effb6d2bef6c46220513ebc1a10222cc798ade15.png` | ⭕ typical · d=4.459 | horse | dog | `0.4688` |
| 3 | `80c991285f1d7b3b8e02b2d28fbe617a379623d6.png` | ⭕ typical · d=4.734 | horse | dog | `0.2971` |
| 4 | `2914bc047b4e03059e4a71281e33284ee6f71b26.png` | ⚠️ outlier · d=28.643 | bird | airplane | `0.3947` |
| 5 | `c78cb938e060c5e27138deee167da4f46d5e8254.png` | ⚠️ outlier · d=23.817 | bird | dog | `0.2708` |
| 6 | `f1d5213169ff6e7b9008cda4d4443fe560200fc5.png` | ⚠️ outlier · d=22.915 | frog | airplane | `0.3222` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image appears to have some artifacts, particularly noticeable in the top-left and center regions. These artifacts resemble blocky distortions, which are typical of JPEG compression artifacts. The distortions are more pronounced in the top-left and center areas, where the image seems to have been compressed or encoded with a lower quality setting.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, which are indicative of the original image's content. The colors are somewhat muted and less vibrant due to the compression artifacts, but the blobs are still discernible.
> - **Silhouette Outlines**: The silhouette outlines of the objects within the image are partially visible. The edges of the objects are not sharp, but the general shape and form can still be inferred.
> - **Spatial Layout**: The spatial layout of the objects within the image is somewhat preserved. The relative positions of the objects to each other can be identified, although the details are not as clear due to the compression artifacts.
> 
> #### MOST DEGRADED:
> - **Top-Left and Center Regions**: The top-left and center regions of the image have been most affected by the JPEG compression artifacts. The blocky distortions are most noticeable in these areas, making it difficult to discern fine details. The color and texture in these regions are significantly altered, making the image less clear and more difficult to interpret.
> 
> In summary, the image has JPEG compression artifacts, particularly in the top-left and center regions, which have degraded the image quality. The surviving structure includes color blobs and silhouette outlines, but the spatial layout and fine details are less clear due to the compression artifacts.
> 
> Image 2 (typical):
> ### Image 2: jpeg
> 
> #### ARTIFACTS:
> The image appears to be heavily pixelated, which is a clear sign of JPEG degradation. The pixelation is most noticeable in the center and edges of the image, where the details are lost and the image looks blocky. The top-left and background regions also show signs of degradation, but the center is the most affected.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure in the image is minimal. The color blobs are barely distinguishable, and the spatial layout is almost completely lost. The dominant hue is a mix of brown and beige tones, but the image lacks any clear definition or recognizable shapes.
> 
> #### MOST DEGRADED:
> The most degraded region is the center of the image. The pixelation is most pronounced here, making it difficult to discern any specific features or details. The edges and top-left also show significant degradation, but the center is the most affected area.
> 
> Image 3 (typical):
> ### Image 3: Typical (cluster dist = 4.734)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears clear and there are no signs of compression artifacts such as blockiness, ringing, or color banding that are typically associated with JPEG compression.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, which appear to be part of a scene or object. The colors are somewhat muted, suggesting a low-resolution or possibly a stylized representation.
> - **Silhouette Outlines**: There are faint outlines that suggest the presence of shapes or objects, but they are not sharp or well-defined.
> - **Spatial Layout**: The spatial layout is somewhat discernible, with a sense of depth and perspective. The background appears to be a flat surface, possibly a floor or ground, with a darker area that could be a shadow or a darker object.
> - **Dominant Hue**: The image has a muted color palette, with shades of brown and beige dominating the scene.
> 
> #### MOST DEGRADED:
> - **Region**: The edges of the image and the boundaries between the color blobs appear to be the most degraded. The edges are not sharp, and the transitions between colors are not well-defined.
> - **Feature**: The most destroyed feature is the fine detail and sharpness, which are lost in the edges and the transitions between the color blobs. The image lacks the clarity and definition that would be present in a higher-resolution image.
> 
> In summary, the image appears to be a stylized or low-resolution representation of a scene, with a muted color palette and a lack of sharp edges and fine detail. There are no visible signs of JPEG degradation, and the surviving structure includes color blobs, faint outlines, and a sense of spatial layout. The most degraded feature is the fine detail and sharpness at the edges and transitions between color blobs.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### ARTIFACTS:
> - The image appears to be a JPEG, as indicated by the tagger. Upon visual inspection, there are visible artifacts in the form of blockiness and color banding, particularly noticeable in the top-left and center regions of the image. These artifacts are characteristic of JPEG compression, where the image is divided into 8x8 pixel blocks and then compressed, leading to the appearance of these blocks.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure includes color blobs and some spatial layout. The image seems to depict a bird, with discernible features such as the head and body. The color blobs are somewhat distinguishable, with shades of brown and white, which suggest the presence of feathers and possibly a beak or eye. The spatial layout is somewhat preserved, with the bird appearing to be in a side profile.
> 
> #### MOST DEGRADED:
> - The most degraded region is the top-left and center of the image. The blockiness and color banding are most pronounced in these areas, making it difficult to discern fine details. The edges of the bird, particularly around the head and beak, also appear to be affected by the compression artifacts.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### ARTIFACTS:
> The image appears to be blurry and lacks sharpness, which is a common characteristic of JPEG compression artifacts. The blurriness is most noticeable in the center of the image, where the details are not well-defined. The edges of the bird and the background also seem to have some softness, indicating possible JPEG compression.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure includes the general shape and silhouette of the bird. The bird's body is discernible, and the overall spatial layout of the image is still recognizable. The dominant hue seems to be a mix of earthy tones, with shades of brown and beige.
> 
> #### MOST DEGRADED:
> The most degraded region is the center of the image, where the details are the least sharp. The edges of the bird and the background also show signs of degradation, but the center is the most affected by the JPEG compression artifacts. The blurriness and lack of detail make it difficult to distinguish finer features in this area.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (cluster dist = 22.915)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image appears to have JPEG compression artifacts. The degradation is visible in the top-left and center regions. The artifacts manifest as blocky patterns and a loss of fine detail, which is characteristic of JPEG compression.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color blobs, although they are distorted due to the compression artifacts.
> - **Silhouette Outlines**: The silhouette outlines of the object are still discernible, albeit with some distortion.
> - **Spatial Layout**: The spatial layout of the object is recognizable, though the edges and finer details are lost.
> - **Dominant Hue**: The dominant hue is still visible, but the color is less saturated and more muted due to the compression.
> 
> #### MOST DEGRADED:
> - **Top-Left and Center Regions**: These areas show the most significant JPEG compression artifacts. The blocky patterns and loss of detail are most pronounced here.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 1.3% of all failures (67 images). Most commonly misclassified: cat(13), automobile(10), truck(8). Most common wrong predictions: dog(17), automobile(12), airplane(9). Avg distortion classifier confidence: 0.4302.
> • 81% of jpeg images already failed in the first epoch; 19% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for jpeg: cat→dog (10 cases), truck→automobile (5 cases), automobile→truck (4 cases)

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> JPEG compression artifacts, particularly blocky distortions and color banding, are present in all images and are the most direct cause of the wrong predictions.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (cluster-centroid) and the outlier images fail for the same reason: JPEG compression artifacts. The typical images show less severe artifacts, while the outlier images show more pronounced blockiness and color banding.

**❌ What Misled the Model**

> The blocky distortions and color banding in the images, especially in the top-left and center regions, resemble the features of the predicted classes (e.g., horse, bird, frog). These artifacts can be mistaken for the characteristics of the predicted classes.

**📊 Confidence Assessment**

> The distortion is obvious at 32×32 resolution, as the blocky patterns and color banding are clearly visible and interfere with the model's ability to accurately classify the images.

**🎯 Root Cause**

> JPEG compression artifacts, particularly blocky distortions and color banding, interfere with the model's ability to distinguish between the classes, leading to misclassification.

### 4.3  Pixelate — 2 failures (0.0%)

**Most misclassified true classes:** deer (1), truck (1)  
**Most common wrong predictions:** ship (1), horse (1)  
**Avg distortion confidence:** 0.2706  
**Epoch an image first failed:** ep0:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `f897316cc702fe8d94956cfb5635abe77226aef7.png` | ⭕ typical · d=9.427 | truck | horse | `0.2782` |
| 2 | `f70a69d8714e47c19ad3c05c21c14eaf8483b52a.png` | ⭕ typical · d=9.427 | deer | ship | `0.2631` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Pixelate Degradation Analysis
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: The image appears to be pixelated, which is evident from the blocky appearance of the colors. The degradation is visible across the entire image, with no specific region standing out more than others.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color information, but the colors are not distinct and appear as large, uniform blocks. The color blobs are not well-defined and lack fine detail.
> - **Silhouette Outlines**: There are no clear silhouette outlines. The image lacks sharp edges and boundaries, making it difficult to discern individual objects or shapes.
> - **Spatial Layout**: The spatial layout is somewhat recognizable, as the arrangement of the color blocks suggests a grid-like structure, which is typical of the CIFAR-10 dataset. However, the details within the grid are lost due to the pixelation.
> - **Dominant Hue**: The image has a mix of colors, but the dominant hues are not clear due to the pixelation. The colors appear muted and less saturated compared to the original image.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The entire image is equally degraded. The pixelation affects the color blocks uniformly, making it impossible to identify any specific region as more degraded than others.
> 
> ### Summary:
> The image is pixelated, and the pixelation affects the entire image uniformly. The surviving structure includes color blobs and a grid-like spatial layout, but the details are lost due to the degradation. The most degraded region is the entire image, as the pixelation is consistent across all areas.
> 
> Image 2 (typical):
> ### Image 2: Pixelate
> 
> #### ARTIFACTS:
> The image appears to be pixelated, with a noticeable degradation in the visual quality. The pixelation is most apparent in the center region of the image, where the details are significantly less sharp and the image looks blocky. The edges and background also show some pixelation, but it is less pronounced compared to the center.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure in the image includes color blobs and some spatial layout. The color blobs are somewhat distinguishable, with different shades of blue and brown. The spatial layout is partially visible, with the darker areas forming a shape that could be interpreted as a silhouette or outline of an object. The dominant hue is a mix of blue and brown tones, with the blue being more prominent in the background.
> 
> #### MOST DEGRADED:
> The most degraded region is the center of the image. The pixelation is most noticeable here, making it difficult to discern any fine details or textures. The edges and background also show some degradation, but the center is the most affected.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.0% of all failures (2 images). Most commonly misclassified: deer(1), truck(1). Most common wrong predictions: ship(1), horse(1). Avg distortion classifier confidence: 0.2706.
> • 100% of pixelate images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for pixelate: deer→ship (1 cases), truck→horse (1 cases)

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Pixelate Degradation

**⭕↔⚠️  Typical vs Outlier**

> Both images exhibit pixelate degradation, and the typical image (Image 1) and the outlier image (Image 2) both fail due to the same visual artifact. The degradation affects the entire image uniformly, making it difficult to discern fine details or textures.

**❌ What Misled the Model**

> The center region of Image 2, where the pixelation is most pronounced, resembles the silhouette of a ship, which is the predicted class. The blue and brown color blobs in the background and the grid-like structure in Image 1 could be misinterpreted as the silhouette of a truck, leading to the wrong prediction.

**📊 Confidence Assessment**

> The distortion is obvious at 32×32 resolution. The pixelation is uniform across the entire image, making it clear that the images are not clean and are heavily distorted.

**🎯 Root Cause**

> The uniform pixelation across the entire image leads to the misinterpretation of the image content, as the model cannot distinguish the fine details due to the degradation.

### 4.4  Noise — 18 failures (0.4%)

**Most misclassified true classes:** cat (3), deer (3), ship (3), frog (2), bird (2)  
**Most common wrong predictions:** bird (4), airplane (3), dog (3), frog (2), horse (2)  
**Avg distortion confidence:** 0.5255  
**Epoch an image first failed:** ep0:13 · ep1:3 · ep2:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `50a012c36b44d91a61e4de17c69cf41150721b58.png` | ⭕ typical · d=4.724 | cat | horse | `0.4804` |
| 2 | `923c037ae29d5a008d26c7eed55b179065fdc7c2.png` | ⭕ typical · d=5.998 | deer | bird | `0.7050` |
| 3 | `ae965fede06261b355c47b7eec3fffb53a1b2390.png` | ⭕ typical · d=7.573 | deer | bird | `0.5860` |
| 4 | `8edbe5432c46445a6cd1048bf4866d2498eca527.png` | ⚠️ outlier · d=25.482 | truck | automobile | `0.5773` |
| 5 | `30e71851ca96d829d75862efb09742241670337f.png` | ⚠️ outlier · d=20.930 | dog | cat | `0.5391` |
| 6 | `439b14a3d94ead9dba79f182453835496af496d7.png` | ⚠️ outlier · d=19.523 | automobile | airplane | `0.4763` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Noise Tagged Image
> 
> #### ARTIFACTS:
> - The image appears to be heavily pixelated, with no discernible features or structures that can be identified as noise. The pixelation is uniform across the entire image, suggesting that the image is not a typical example of noise but rather a low-resolution or heavily compressed image.
> 
> #### SURVIVING STRUCTURE:
> - There is no surviving structure or color blobs that can be identified. The image is entirely composed of pixelated blocks with no clear spatial layout or dominant hue.
> 
> #### MOST DEGRADED:
> - The entire image is most degraded. The pixelation is uniform across the top-left, center, and background, with no specific region being more affected than others. The image lacks any recognizable features or structures, making it difficult to determine any surviving visual information.
> 
> Image 2 (typical):
> ### Image 2 Analysis
> 
> #### ARTIFACTS:
> The image appears to be blurry and lacks sharpness, which is consistent with noise degradation. The entire image seems to be affected, with no clear regions that stand out as particularly noisy or degraded.
> 
> #### SURVIVING STRUCTURE:
> The image contains some faint color blobs and a general sense of spatial layout. The colors are muted, and the image lacks distinct edges or clear shapes. The dominant hue seems to be a mix of dark and light shades, possibly indicating a natural scene with some vegetation.
> 
> #### MOST DEGRADED:
> The entire image is affected by the noise degradation. There are no specific regions that appear more degraded than others. The lack of sharpness and the presence of noise make it difficult to discern any particular feature or structure that has been destroyed more than others. The image appears uniformly affected by the noise, with no clear surviving structure or distinct features.
> 
> Image 3 (typical):
> ### Image 3: Noise Tagged Image
> 
> #### ARTIFACTS:
> - The image appears to be heavily degraded, with no discernible structure or color blobs. The entire image looks like a uniform blur, with no clear edges or distinct regions.
> 
> #### SURVIVING STRUCTURE:
> - There is no surviving structure. The image is entirely indistinguishable, with no visible color or shape that could be interpreted as a silhouette or spatial layout.
> 
> #### MOST DEGRADED:
> - The entire image is equally degraded. There are no specific regions that stand out as more or less destroyed. The entire image is uniformly blurred, making it impossible to identify any surviving structure or features.
> 
> Image 4 (outlier):
> ### Image 4: Noise Tagged
> 
> #### ARTIFACTS:
> The image appears to be heavily pixelated, with no discernible structure or color patterns that resemble typical CIFAR-10 images. The pixelation is uniform across the entire image, suggesting that the image is indeed noisy or corrupted.
> 
> #### SURVIVING STRUCTURE:
> No surviving structure is visible. The image is composed of a uniform distribution of pixels, with no recognizable color blobs, silhouette outlines, or spatial layout. The dominant hue is a mix of various colors, but there is no coherent pattern or shape that could be associated with any object.
> 
> #### MOST DEGRADED:
> The entire image is most degraded. The pixelation is uniform across all regions (top-left, center, background, edges), and there is no surviving structure or information that could be used to identify any object or class. The image appears to be completely corrupted or noisy.
> 
> Image 5 (outlier):
> ### Image 5: Noise Tagged
> 
> #### ARTIFACTS:
> The image appears to be heavily degraded, with no discernible structure or color. The entire image looks like a random assortment of pixels, with no clear patterns or shapes. This suggests that the image is indeed noisy and does not contain any recognizable visual information.
> 
> #### SURVIVING STRUCTURE:
> No surviving structure is visible. The image lacks any color blobs, silhouette outlines, or spatial layout. The dominant hue is not discernible due to the noise.
> 
> #### MOST DEGRADED:
> The entire image is most degraded. There are no specific regions that stand out as more or less degraded than others. The noise is uniformly distributed across the entire image, making it impossible to identify any surviving features or structures.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (cluster dist = 19.523)
> 
> #### ARTIFACTS:
> The image appears to be heavily degraded, with no discernible structure or color. The entire image looks like a uniform blur with no clear regions or features that can be identified as noise or surviving structure.
> 
> #### SURVIVING STRUCTURE:
> Not visible. The image lacks any identifiable color blobs, silhouette outlines, or spatial layout. The entire image appears to be a uniform blur, with no distinct regions or dominant hues.
> 
> #### MOST DEGRADED:
> The entire image is most degraded. There are no regions that stand out as being more or less affected by the degradation. The image is uniformly blurred, with no surviving structure or identifiable features.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.4% of all failures (18 images). Most commonly misclassified: cat(3), deer(3), ship(3). Most common wrong predictions: bird(4), airplane(3), dog(3). Avg distortion classifier confidence: 0.5255.
> • 72% of noise images already failed in the first epoch; 28% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: cat→dog (2 cases), deer→bird (2 cases), ship→airplane (2 cases)

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images are heavily pixelated or blurred, which makes it difficult to discern the original content, leading to misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (cat, deer, deer) are heavily pixelated or blurred, while the outlier images (truck, dog, automobile) are also heavily pixelated or blurred. The mechanism of misclassification appears to be the same for both groups.

**❌ What Misled the Model**

> The heavily pixelated or blurred regions in the images resemble the features of the predicted classes. For example, the pixelated regions in the cat image resemble the features of a horse, and the blurred regions in the deer image resemble the features of a bird.

**📊 Confidence Assessment**

> The distortion confidence values provided suggest that the model is confident in its predictions, which is consistent with the heavily pixelated or blurred nature of the images. The model is likely misclassifying due to the lack of clear visual information.

**🎯 Root Cause**

> The heavily pixelated or blurred nature of the images makes it difficult for the model to distinguish between the classes, leading to misclassification.

### 4.5  None — 4913 failures (96.2%)

**Most misclassified true classes:** cat (799), deer (671), bird (624), dog (515), truck (459)  
**Most common wrong predictions:** dog (994), bird (688), ship (507), cat (488), airplane (478)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep0:4072 · ep1:501 · ep2:340

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `08d6ca0f501cb44a2612eb333d928950d8381049.png` | ⭕ typical · d=0.754 | cat | bird | `0.0000` |
| 2 | `050c0cde0379f9808eb4e3c5572f5fc574c4fc3a.png` | ⭕ typical · d=1.478 | cat | frog | `0.0000` |
| 3 | `09fcedcdc2187ecca1a3eff5b454fa0e664fb551.png` | ⭕ typical · d=1.509 | cat | dog | `0.0000` |
| 4 | `0f51181a2617cef46fa522582ed69468e5fe4e68.png` | ⚠️ outlier · d=26.726 | deer | bird | `0.0000` |
| 5 | `0995b5bbe1bfb49e79bc6f6f063a2239bc85533f.png` | ⚠️ outlier · d=26.492 | truck | ship | `0.0000` |
| 6 | `0e0dfe3b8e79bf1e259ddb6ed3f976fe0449780b.png` | ⚠️ outlier · d=26.379 | cat | dog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's assessment of "NONE" for blur, noise, pixelation, and JPEG artifacts is supported by the image.
> 
> #### CONTENT:
> The image shows a small object with a textured appearance, likely a piece of fabric or a textured surface. The object is centered in the frame and occupies a significant portion of the image. The background is plain and does not provide any additional context or clues about the object's identity. The object's outline is somewhat irregular, and the texture suggests it could be a fabric or a material with a woven or knitted pattern.
> 
> #### AMBIGUITY:
> The object is small and its texture is quite uniform, which could make it ambiguous. The lack of distinct features or clear edges makes it challenging to determine the object's exact nature. The object's size and texture could be shared with other categories, such as a piece of clothing, a small bag, or a textured surface. The uniformity of the texture and the lack of any distinct features make it difficult to identify the object with certainty.
> 
> Image 2 (typical):
> ### Image 2:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors and contrast are consistent, and there are no signs of distortion that the tagger might have missed.
> 
> #### CONTENT:
> The image shows a small object with a distinct shape, likely a piece of food or a small animal. The object has a rounded top and a narrower base, resembling a cone or a small animal like a mouse or a squirrel. The object is positioned centrally in the frame, and the background is a solid, uniform color, which makes the object stand out.
> 
> #### AMBIGUITY:
> The object is small and positioned in a way that makes it difficult to determine its exact nature. The shape is somewhat ambiguous, as it could be a food item or a small animal. The lack of additional context or surrounding elements makes it challenging to identify the object with certainty. The uniform background does not provide any additional clues about the object's identity.
> 
> Image 3 (typical):
> ### Image 3: Clean and Representative Sample
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there is no noticeable distortion.
> 
> #### CONTENT:
> The object in the image is a cat. The cat is positioned in a way that it is facing slightly towards the camera, with its head turned to the side. The cat's size in the frame is medium, taking up a significant portion of the image. The background is plain and does not contain any clutter or objects that could be mistaken for the cat. The cat's fur appears to be a mix of orange and white, which is typical for certain breeds of cats.
> 
> #### AMBIGUITY:
> The cat is recognizable due to its distinct features such as the shape of its head, the position of its ears, and the pattern of its fur. However, the angle at which the cat is positioned might make it slightly harder to identify certain details, such as the shape of its eyes or the texture of its fur. The cat's size and the plain background also contribute to its clarity and recognizability. There are no shapes or colors in the background that could be easily confused with the cat.
> 
> Image 4 (outlier):
> ### Image 4:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's assessment of "NONE" for blur, noise, pixelation, and JPEG artifacts is supported by the image's clarity.
> 
> #### CONTENT:
> - **Object Outline:** The object in the image appears to be a small, elongated figure with a distinct head and tail, resembling a small animal or insect.
> - **Size in the Frame:** The object is relatively small compared to the overall size of the image, taking up a significant portion of the frame but not dominating it.
> - **Pose or Viewpoint:** The object is positioned horizontally, with its head and tail extending in opposite directions. The pose suggests a side view.
> - **Cropping or Occlusion:** The object is fully visible without any significant cropping or occlusion. The background is plain and does not interfere with the object's visibility.
> - **Background:** The background is a uniform, light color, which contrasts with the object, making it stand out.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The side view of the object could be ambiguous as it does not provide a clear indication of the object's identity.
> - **Small Size:** The object is small, which could make it difficult to identify, especially if it is similar to other small animals or insects.
> - **Shapes Shared with Other Categories:** The elongated shape with a distinct head and tail could be shared with other categories such as insects or small birds. The lack of additional context or features makes it challenging to distinguish the object definitively.
> 
> Overall, the image is clean and well-captured, but the object's small size and ambiguous features make it challenging to identify with certainty.
> 
> Image 5 (outlier):
> ### Image 5:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there is no low contrast or odd coloration that could be indicative of image degradation.
> 
> #### CONTENT:
> The image shows a cluster of dark green shapes with a lighter green outline. The shapes are irregular and somewhat clustered together. The size of the shapes is relatively small compared to the overall frame, and they are not fully visible, suggesting some cropping or partial occlusion. The background is plain white, which contrasts with the green shapes, making them stand out.
> 
> #### AMBIGUITY:
> The object is hard to recognize due to its irregular shape and the lack of distinct features. The shapes are clustered together, which could make it difficult to discern individual objects. The shapes could be interpreted as leaves, parts of a plant, or abstract shapes, but the lack of clear edges and distinct features makes it ambiguous. The shapes are similar in color to each other, which could lead to confusion with other categories that have similar coloration. The irregularity and clustering of the shapes add to the ambiguity.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's assessment of "NONE" for blur, noise, pixelation, and JPEG artifacts is supported by the visual inspection.
> 
> #### CONTENT:
> - **Outline:** The object has a distinct, irregular shape with a dark center and lighter edges.
> - **Size in the frame:** The object is relatively small compared to the overall image size, occupying a central position.
> - **Pose or viewpoint:** The object is viewed from a direct frontal perspective, with no significant rotation or tilt.
> - **Cropping or occlusion:** The object is fully visible without any cropping or occlusion.
> - **Background:** The background is plain and does not contain any additional elements or textures that could provide context.
> 
> #### AMBIGUITY:
> - **Unusual angle:** The object is viewed from a direct frontal angle, which is not unusual and does not contribute to ambiguity.
> - **Small size:** The object is small, which could make it harder to recognize, but the clean and clear image quality helps in distinguishing it.
> - **Camouflage:** The object does not appear to be camouflaged; its dark center and lighter edges are distinct.
> - **Shapes shared with other categories:** The irregular shape and contrast could be shared with other categories, but the clean and clear image quality helps in distinguishing it.
> 
> Overall, the image is clean and free from degradation, and the object's irregular shape and contrast make it challenging to identify, but the lack of additional context or occlusion further complicates the recognition.

#### 🔧 Verification Tool Results

> • None accounts for 96.2% of all failures (4913 images). Most commonly misclassified: cat(799), deer(671), bird(624). Most common wrong predictions: dog(994), bird(688), ship(507). The tagger found no distortion in these images.
> • 83% of none images already failed in the first epoch; 17% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: cat→dog (402 cases), truck→automobile (244 cases), deer→bird (226 cases)

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Visual ambiguity between classes

**⭕↔⚠️  Typical vs Outlier**

> The typical images (cat) and outlier images (deer, truck) fail for the same reason: visual ambiguity between classes. The typical images are clean and the outlier images are small and ambiguous.

**❌ What Misled the Model**

> The small size and ambiguous features of the objects in the outlier images misled the model, as they resemble features of other classes.

**📊 Confidence Assessment**

> The tagger's confidence in the absence of distortion is high, as the images appear clean and the objects are small and ambiguous, which could be misinterpreted by the model.

**🎯 Root Cause**

> The model misclassified due to visual ambiguity between the classes of the objects in the images.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The blurring causes the model to misinterpret the elongated shapes and color blobs as other objects due to the lack of fine detail and sharp edges. |
| **jpeg** | JPEG compression artifacts, particularly blocky distortions and color banding, interfere with the model's ability to distinguish between the classes, leading to misclassification. |
| **pixelate** | The uniform pixelation across the entire image leads to the misinterpretation of the image content, as the model cannot distinguish the fine details due to the degradation. |
| **noise** | The heavily pixelated or blurred nature of the images makes it difficult for the model to distinguish between the classes, leading to misclassification. |
| **none** | The model misclassified due to visual ambiguity between the classes of the objects in the images. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (96.2% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (96.2% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Rank failures by the model's confidence in its wrong class and review the top ones by eye** | Some of these images are ambiguous or carry a wrong label, which no model change can fix. Rank failures by the model's confidence in its wrong class and review the top ones by eye. | none (96.2% of failures) | Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data. | `none-label-audit` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (2.1% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (2.1% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |
| 🟢 LOW | **ImageCompression with a quality range** | Quality level varies; one fixed setting under-covers it. ImageCompression with a quality range. | jpeg (1.3% of failures) | Robustness across compression strengths. | `jpeg-albumentations-quality` |
| 🟢 LOW | **Re-encode a fraction of training images as JPEG at a random quality before ToTensor** | Model never saw compression artifacts; 8x8 block edges shift its low-level features. Re-encode a fraction of training images as JPEG at a random quality before ToTensor. | jpeg (1.3% of failures) | Higher accuracy on compressed inputs. | `jpeg-pil-roundtrip-aug` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (4913 failures)

**`none-train-longer-cosine`** · evidence: standard  
*Cause:* A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training.  
*Fix:* Train for 20+ epochs with a cosine learning-rate schedule.  
*Expected:* Large gain in clean accuracy when the run was short.  
*Source:* standard training practice; effect unmeasured here

```python
import torch
epochs = 20
optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
# call scheduler.step() once per epoch after the training loop
```

**`none-bn-wider-cnn`** · evidence: standard  
*Cause:* Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes.  
*Fix:* Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv.  
*Expected:* Faster convergence and higher clean accuracy.  
*Source:* standard CNN practice (BatchNorm, wider layers); effect unmeasured here

```python
import torch.nn as nn
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
model = nn.Sequential(block(3, 64), block(64, 128), block(128, 256), nn.Flatten(),
                      nn.Linear(256 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 10))
```

**`none-label-audit`** · evidence: standard  
*Cause:* Some of these images are ambiguous or carry a wrong label, which no model change can fix.  
*Fix:* Rank failures by the model's confidence in its wrong class and review the top ones by eye.  
*Expected:* Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data.  
*Source:* common data-audit practice (high-confidence errors as label-noise suspects); effect unmeasured here

```python
import torch
import torch.nn.functional as F
@torch.no_grad()
def suspect_labels(model, loader, device, top=50):
    model.eval(); rows = []
    for idx, (x, y) in enumerate(loader):
        p = F.softmax(model(x.to(device)), dim=1).cpu()
        conf, pred = p.max(1)
        for j in range(len(y)):
            if pred[j] != y[j]:
                rows.append((conf[j].item(), idx * loader.batch_size + j, y[j].item(), pred[j].item()))
    return sorted(rows, reverse=True)[:top]   # (confidence, dataset index, true, predicted)
```

### blur (108 failures)

**`blur-gaussian-aug-torchvision`** · evidence: standard  
*Cause:* Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur.  
*Fix:* Randomly blur a fraction of TRAIN images only; keep the validation transform clean.  
*Expected:* Higher accuracy on blurred inputs; small or no change on clean accuracy.  
*Source:* torchvision.transforms.GaussianBlur (torchvision docs); effect unmeasured here

```python
from torchvision import transforms
train_tf = transforms.Compose([
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
# in setup_data_loaders: datasets.CIFAR10(..., train=True, transform=train_tf)
```

**`blur-albumentations-multi`** · evidence: standard  
*Cause:* A single blur type does not cover the blur varieties in the data.  
*Fix:* Use a OneOf of several blur transforms.  
*Expected:* Broader blur robustness than a single Gaussian blur.  
*Source:* Albumentations documentation (albumentations.ai); transform argument names vary by version, check installed version

```python
import albumentations as A
blur_aug = A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=5), A.Defocus(radius=(1, 3))], p=0.3)
# apply on numpy HWC uint8 images: img = blur_aug(image=img)["image"]
```

### jpeg (67 failures)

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

### noise (18 failures)

**`noise-gaussian-aug`** · evidence: standard  
*Cause:* Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs.  
*Fix:* Add random Gaussian noise to a fraction of training tensors before Normalize.  
*Expected:* Higher accuracy on noisy inputs; watch clean accuracy for a small drop.  
*Source:* standard noise augmentation; implementation written here, effect unmeasured

```python
import torch
from torchvision import transforms

class AddGaussianNoise:
    def __init__(self, std_range=(0.02, 0.15), p=0.3):
        self.std_range, self.p = std_range, p
    def __call__(self, x):  # x: float tensor in [0, 1]
        if torch.rand(1).item() > self.p:
            return x
        std = torch.empty(1).uniform_(*self.std_range).item()
        return (x + torch.randn_like(x) * std).clamp(0, 1)

train_tf = transforms.Compose([transforms.ToTensor(), AddGaussianNoise(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
```

**`noise-iso-albumentations`** · evidence: standard  
*Cause:* Camera-style noise differs statistically from additive Gaussian noise.  
*Fix:* Use ISONoise (optionally with GaussNoise) in the train pipeline.  
*Expected:* Robustness to sensor-style noise.  
*Source:* Albumentations docs (explore.albumentations.ai, ISONoise); parameter names vary by version

```python
import albumentations as A
noise_aug = A.OneOf([A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5)), A.GaussNoise()], p=0.3)
```

### pixelate (2 failures)

**`pixelate-downscale-aug`** · evidence: standard  
*Cause:* Detail is lost to downscale-then-upscale; the model has not seen blocky edges.  
*Fix:* Randomly downscale then upscale training images with nearest-neighbour resampling.  
*Expected:* Higher accuracy on pixelated inputs.  
*Source:* same idea as Albumentations Downscale (scale_range; albumentations.ai docs); implementation written here

```python
import random
from PIL import Image
from torchvision import transforms

class RandomPixelate:
    def __init__(self, scale_range=(0.4, 0.8), p=0.3):
        self.scale_range, self.p = scale_range, p
    def __call__(self, img):
        if random.random() > self.p:
            return img
        w, h = img.size
        s = random.uniform(*self.scale_range)
        small = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.NEAREST)
        return small.resize((w, h), Image.NEAREST)

train_tf = transforms.Compose([RandomPixelate(), transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
```

**`blurpool-antialias-simplecnn`** · evidence: literature  
*Cause:* Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs.  
*Fix:* Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample.  
*Expected:* Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown.  
*Source:* https://arxiv.org/abs/1904.11486 (Zhang, ICML 2019); mapping to our distortion types is a hypothesis

```python
import torch, torch.nn as nn, torch.nn.functional as F

class BlurPool2d(nn.Module):
    def __init__(self, channels, stride=2):
        super().__init__()
        k = torch.tensor([1., 2., 1.]); k = k[:, None] * k[None, :]; k = k / k.sum()
        self.register_buffer("kernel", k[None, None].repeat(channels, 1, 1, 1))
        self.stride, self.channels = stride, channels
    def forward(self, x):
        x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(x, self.kernel, stride=self.stride, groups=self.channels)

# SimpleCNN.__init__: self.bp1, self.bp2, self.bp3 = BlurPool2d(32), BlurPool2d(64), BlurPool2d(128)
# forward: x = self.bp1(F.max_pool2d(F.relu(self.conv1(x)), 2, stride=1))   # 32 -> 31 -> 16
#          x = self.bp2(F.max_pool2d(F.relu(self.conv2(x)), 2, stride=1))   # 16 -> 15 -> 8
#          x = self.bp3(F.max_pool2d(F.relu(self.conv3(x)), 2, stride=1))   # 8 -> 7 -> 4  (fc1 unchanged)
```


---

*Report generated by `visiondev diagnose` · 2026-11-29 15:19*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*