# VisionDev Diagnostic Report
**Generated:** 2026-11-29 13:34  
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
| 1 | `27a452d8773369982d43d68ad86ded8518d66ebe.png` | ⭕ typical · d=3.323 | airplane | ship | `0.2964` |
| 2 | `53c2f150a077d970d0656e981eea4a683740b1ad.png` | ⭕ typical · d=3.983 | bird | dog | `0.8988` |
| 3 | `f740f4a2ad93594016a127d72a8ad573b356d8ff.png` | ⭕ typical · d=4.441 | airplane | cat | `0.5334` |
| 4 | `9b7f03c5e2cd20ef5965bc2b17ff66b5810e69a9.png` | ⚠️ outlier · d=23.174 | cat | dog | `0.6675` |
| 5 | `14d9844c145bf4615e0ffa0dc9d6f451afef803f.png` | ⚠️ outlier · d=22.609 | bird | dog | `0.2781` |
| 6 | `e0038a791a221899db02fef4332301a0b95a154d.png` | ⚠️ outlier · d=22.533 | cat | dog | `0.2932` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> The image appears to be blurred, which is consistent with the "blur" tag. The blurring is noticeable across the entire image, affecting the edges, center, and background.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure in this image is primarily the silhouette outlines of what appears to be an airplane. The edges of the airplane are less distinct due to the blurring, but the overall shape is still recognizable. The background, which seems to be a cloudy sky, is also blurred, but the general layout of the clouds is still discernible.
> 
> #### MOST DEGRADED:
> The most degraded region is the edges of the airplane and the background. The blurring makes it difficult to distinguish fine details and textures. The edges of the airplane are the most affected, as they are the sharpest features in the image. The background, which includes the clouds, is also blurred, but the overall layout of the clouds is still somewhat recognizable.
> 
> Image 2 (typical):
> ### Image 2: Blur Tagged
> 
> #### ARTIFACTS:
> The image appears to be blurred, which is consistent with the "blur" tag. The degradation is visible across the entire image, affecting the clarity of the details.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure includes color blobs and some spatial layout. The colors are somewhat distinguishable, and there are hints of shapes and patterns, although they are not sharp or clear.
> 
> #### MOST DEGRADED:
> The most degraded region is the entire image. The blur affects the edges, the center, and the background equally, making it difficult to discern any specific features or details. The image lacks sharpness and clarity, which are the primary indicators of blur degradation.
> 
> Image 3 (typical):
> ### Image 3: Blur Tagged
> 
> #### ARTIFACTS:
> The image appears to be blurred, which is consistent with the "blur" tag. The degradation is visible across the entire image, affecting the clarity and detail of the pixels.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure includes color blobs and some spatial layout. The colors are somewhat distinguishable, and there are hints of shapes and patterns, though they are not sharp or clear. The spatial layout is somewhat discernible, with a general sense of where different elements might be located, but the details are lost due to the blurring.
> 
> #### MOST DEGRADED:
> The most degraded region is the entire image. The blurring affects every part of the image, making it difficult to identify specific features or objects. The edges and corners are not more degraded than the rest of the image, as the blurring is uniform across the entire frame. The dominant hue is somewhat preserved, but the details and textures are lost.
> 
> Image 4 (outlier):
> ### Image 4: Blur Artifact
> 
> #### ARTIFACTS:
> The image appears to be blurred, which is consistent with the tag "blur." The degradation is visible throughout the image, affecting the entire structure.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure includes color blobs and some spatial layout. The color blobs are indicative of the original image's color distribution, and the spatial layout suggests the general shape and position of the object, although it is not as sharp as in the original image.
> 
> #### MOST DEGRADED:
> The most degraded region is the entire image. The blur affects the edges, the center, and the background uniformly, making it difficult to discern fine details or specific features of the object. The image lacks sharpness and clarity, which are the primary characteristics of a blurred image.
> 
> Image 5 (outlier):
> ### Image 5: Blur Tagged
> 
> #### ARTIFACTS:
> The image appears to be blurred, but the blurring is not uniform across the entire image. The top-left and center regions seem to have more pronounced blurring, while the edges and background appear less affected. The blurring is noticeable in the color transitions and the lack of sharpness in the details.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The image retains some color blobs, particularly in the top-left and center regions. The colors are still distinguishable, even though the edges are not sharp.
> - **Silhouette outlines**: The silhouette outlines are somewhat visible, especially in the top-left and center areas. The edges of the shapes are not crisp, but the general form is still recognizable.
> - **Spatial layout**: The spatial layout is partially preserved. The arrangement of the shapes and their relative positions to each other can still be discerned, albeit with less clarity.
> - **Dominant hue**: The dominant hues are still identifiable, but the transitions between different hues are less distinct due to the blurring.
> 
> #### MOST DEGRADED:
> - **Top-left and center regions**: These areas have the most pronounced blurring. The details and edges are the most destroyed in these regions, making it difficult to distinguish fine features.
> - **Edges and background**: These areas show less degradation. The edges are still somewhat defined, and the background maintains a general shape and color, though with less detail.
> 
> In summary, the blurring is most noticeable in the top-left and center regions, where the details and edges are significantly less defined. The color blobs and silhouette outlines are still recognizable, but the spatial layout and dominant hues are preserved to some extent.
> 
> Image 6 (outlier):
> ### Image 6: Blur Tagged
> 
> #### ARTIFACTS:
> The image appears to be blurry, which is consistent with the "blur" tag. The blurriness is noticeable across the entire image, affecting the clarity of the details.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color information, with visible shades of orange and brown. The color distribution seems somewhat uniform, but the lack of sharpness makes it difficult to discern specific color gradients or patterns.
> - **Silhouette Outlines**: There are faint outlines that suggest the presence of an object, but these are not distinct or sharp. The edges of the object are not well-defined, and the overall shape is not clear.
> - **Spatial Layout**: The spatial layout is somewhat discernible, with a central area that appears to be the main focus of the image. However, the lack of sharpness makes it challenging to determine the exact arrangement of elements within the image.
> - **Dominant Hue**: The dominant hue appears to be a warm orange-brown color, but the blurriness obscures any finer details or variations in hue.
> 
> #### MOST DEGRADED:
> The most degraded region is the entire image. The blurriness affects all parts of the image, including the top-left, center, and background. The edges of the object are the most destroyed, as they are the least defined and the least sharp. The overall structure and details of the object are significantly compromised due to the blurriness.

#### 🔧 Verification Tool Results

> • Blur accounts for 2.1% of all failures (108 images). Most commonly misclassified: bird(28), airplane(19), cat(16). Most common wrong predictions: dog(25), ship(19), cat(17). Avg distortion classifier confidence: 0.4939.
> • Failures declined across epochs (69% → 15%) — model is learning but not converging fully.
> • Top confusion pairs for blur: cat→dog (11 cases), bird→dog (10 cases), airplane→ship (9 cases)
> • cat→cat appears 0 times (not in top 20 confusion pair, 0.0% of all failures).

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Blurring across the entire image, affecting edges, center, and background uniformly.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (airplane, bird, airplane) fail due to the same mechanism of blurring, while the outlier images (cat) fail due to a different mechanism, which is the lack of sharpness in the object's features.

**❌ What Misled the Model**

> The blurring in the typical images makes the airplane and bird appear less distinct, leading to misclassification. In the outlier images, the lack of sharpness in the cat's features makes it difficult to distinguish the cat from a dog.

**📊 Confidence Assessment**

> The blurring in the typical images is obvious at 32×32 resolution, making it clear that the model is misclassifying due to the lack of detail. The outlier images also show a lack of sharpness, which is subtle but still noticeable, leading to misclassification.

**🎯 Root Cause**

> The misclassification is triggered by the lack of sharpness and detail in the images, which makes it difficult for the model to distinguish between the classes.

### 4.2  Jpeg — 67 failures (1.3%)

**Most misclassified true classes:** cat (13), automobile (10), truck (8), deer (6), ship (6)  
**Most common wrong predictions:** dog (17), automobile (12), airplane (9), ship (8), horse (5)  
**Avg distortion confidence:** 0.4302  
**Epoch distribution:** ep0:54 · ep1:8 · ep2:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `f1d5213169ff6e7b9008cda4d4443fe560200fc5.png` | ⭕ typical · d=1.331 | frog | airplane | `0.3222` |
| 2 | `effb6d2bef6c46220513ebc1a10222cc798ade15.png` | ⭕ typical · d=2.377 | horse | dog | `0.4688` |
| 3 | `2cc30d2e40dce78d5c822b0208802ae1b51c82c8.png` | ⭕ typical · d=2.740 | airplane | cat | `0.3793` |
| 4 | `2914bc047b4e03059e4a71281e33284ee6f71b26.png` | ⚠️ outlier · d=26.463 | bird | airplane | `0.3947` |
| 5 | `d6d06472b713d1c22e5086342480a0aa53247c34.png` | ⚠️ outlier · d=24.992 | dog | horse | `0.2601` |
| 6 | `3cef664d172c8b0da0d41bd993d0cb3900220b58.png` | ⚠️ outlier · d=23.804 | deer | frog | `0.6041` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 1.331)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears clear and there are no signs of compression artifacts such as blockiness, ringing, or color banding that are typically associated with JPEG compression.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, which appear to be part of a larger object or scene. The colors are vivid and well-defined, suggesting that the image has not been significantly degraded.
> - **Silhouette Outlines**: There are clear outlines of shapes, indicating that the edges of the objects are preserved.
> - **Spatial Layout**: The spatial layout of the image is discernible, with a recognizable arrangement of colors and shapes that suggest a three-dimensional structure or object.
> 
> #### MOST DEGRADED:
> - **Region**: Not applicable. The image does not show any signs of degradation. The structure and color information are intact, and there are no areas that appear more degraded than others.
> 
> ### Summary:
> The image appears to be a high-quality representation of a scene or object, with no visible signs of JPEG degradation. The color blobs and silhouette outlines are well-defined, and the spatial layout is clear. The image is a typical sample, as indicated by the cluster distance of 1.331.
> 
> Image 2 (typical):
> ### Image 2: jpeg
> 
> #### ARTIFACTS:
> - **Top-Left Region**: There appears to be some pixelation or blurring in the top-left corner. The pixels in this area seem to be less distinct, which could be indicative of JPEG compression artifacts.
> - **Background**: The background appears relatively smooth and does not show any significant pixelation or blurring.
> - **Edges**: The edges of the image do not show any noticeable JPEG artifacts. The transitions between different areas of the image are clear.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, which are indicative of the original pixel values. The colors are not uniform, suggesting that the image contains a variety of colors.
> - **Silhouette Outlines**: There are visible silhouette outlines, particularly around the horse and the rider. These outlines are somewhat clear, although they may not be as sharp as they could be.
> - **Spatial Layout**: The spatial layout of the image is discernible. The horse and rider are positioned in the center, with the horse in motion and the rider holding the reins.
> - **Dominant Hue**: The dominant hue in the image is a mix of earthy tones, with shades of brown and beige dominating the scene.
> 
> #### MOST DEGRADED:
> - **Top-Left Region**: This area shows the most degradation. The pixelation and blurring are most pronounced here, indicating that this region has been most affected by JPEG compression artifacts.
> 
> In summary, the image shows some JPEG compression artifacts in the top-left corner, with the rest of the image maintaining a relatively clear and detailed representation of the scene.
> 
> Image 3 (typical):
> ### Image 3: Typical (cluster dist = 2.740)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: Not visible. The image appears to be clear and free of any visible artifacts that would suggest JPEG compression or degradation.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, which are likely the result of the original image being clustered into distinct regions. The colors are not uniform and suggest a mix of different hues.
> - **Silhouette Outlines**: There are no clear silhouette outlines visible. The image appears to be more abstract, with no distinct shapes or edges that can be easily identified.
> - **Spatial Layout**: The spatial layout is somewhat discernible, with the image divided into distinct sections that seem to represent different color clusters. However, the exact spatial arrangement is not clear due to the abstract nature of the image.
> - **Dominant Hue**: The image has a mix of colors, with no single hue dominating the scene. The colors are distributed across the image, creating a mosaic-like effect.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: The image does not show any significant degradation. The structure and color distribution appear consistent throughout the image, with no particular region being more destroyed than others.
> 
> ### Summary:
> - **JPEG Degradation**: Not visible.
> - **Surviving Structure**: The image contains color blobs and a spatial layout, but no clear silhouette outlines.
> - **Most Degraded**: The image does not show any significant degradation, with all regions appearing equally intact.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (cluster dist = 26.463)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image shows visible artifacts, particularly in the top-left and center regions. These artifacts appear as blocky, pixelated distortions, which are characteristic of JPEG compression. The blockiness is more pronounced in the top-left and center areas, where the image seems to have been compressed at a lower quality setting.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color information, with distinct color blocks visible. The color blobs are not uniform and appear to be distorted due to the JPEG compression artifacts.
> - **Silhouette Outlines**: There are faint outlines of shapes that can be discerned, although they are not sharp or clear. The outlines are more visible in the background and less so in the foreground due to the compression artifacts.
> - **Spatial Layout**: The spatial layout of the image is somewhat recognizable, with a general sense of where different elements might be located. However, the distortion makes it difficult to determine the exact arrangement of the elements.
> 
> #### MOST DEGRADED:
> - **Top-Left and Center Regions**: These areas are the most degraded due to the JPEG compression artifacts. The blocky distortions are most noticeable here, making it difficult to identify any specific features or details. The color and spatial information in these regions is significantly compromised.
> 
> In summary, the image shows clear signs of JPEG compression artifacts, particularly in the top-left and center regions. The surviving structure includes color blobs and faint outlines, but the most degraded region is the top-left and center areas due to the compression artifacts.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### ARTIFACTS:
> - The image appears to be a pixelated representation of a dog, which is consistent with the CIFAR-10 dataset. There are no visible signs of JPEG degradation such as blockiness, color banding, or loss of detail that would typically be associated with JPEG compression artifacts.
> 
> #### SURVIVING STRUCTURE:
> - The image retains the silhouette outlines of a dog, with distinct shapes and proportions. The color blobs are visible, with the dog having a dark body and lighter legs. The spatial layout of the dog's body parts is recognizable, with the head, torso, and legs clearly defined.
> 
> #### MOST DEGRADED:
> - There is no significant degradation visible in the image. The pixelation is consistent with the CIFAR-10 dataset, and the image maintains its structure and color information without any noticeable loss of detail.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 23.804)
> 
> #### ARTIFACTS:
> - **JPEG Degradation**: The image appears to have JPEG compression artifacts. These are visible in the form of blocky patterns, particularly noticeable in the background and edges of the image. The artifacts are most prominent in the top-left and background regions, where the image seems to have been compressed and decompressed multiple times, resulting in a blocky texture.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color information, with distinct color blocks visible in the background and the subject's fur. The color blobs are not uniform and have a somewhat pixelated appearance due to the compression artifacts.
> - **Silhouette Outlines**: The silhouette outlines of the subject (likely a deer) are still discernible, although the edges are not sharp due to the compression artifacts.
> - **Spatial Layout**: The spatial layout of the image is somewhat preserved, with the subject positioned in the foreground and the background in the background. The compression artifacts do not significantly distort the overall spatial arrangement.
> - **Dominant Hue**: The dominant hue in the image is a mix of green and brown, with the green being more prominent in the background and the brown in the subject's fur.
> 
> #### MOST DEGRADED:
> - **Region**: The top-left and background regions are the most degraded. The compression artifacts are most pronounced in these areas, making the image appear blocky and losing fine details.
> - **Feature**: The most destroyed feature is the fine detail in the background and the edges of the subject. The compression artifacts obscure the finer details, making it difficult to discern specific textures or patterns in these regions.
> 
> In summary, the image has JPEG compression artifacts, particularly in the top-left and background regions, which obscure fine details and make the image appear blocky. The subject's silhouette and the overall spatial layout are still recognizable, but the compression artifacts significantly degrade the image quality.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 1.3% of all failures (67 images). Most commonly misclassified: cat(13), automobile(10), truck(8). Most common wrong predictions: dog(17), automobile(12), airplane(9). Avg distortion classifier confidence: 0.4302.
> • 81% of jpeg failures in epoch 0 — model never learned to handle this distortion type. Strong signal: add this distortion to training augmentation.
> • Top confusion pairs for jpeg: cat→dog (10 cases), truck→automobile (5 cases), automobile→truck (4 cases)

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> JPEG compression artifacts

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 3, Image 5) do not show significant JPEG artifacts, while the outlier images (Image 2, Image 4, Image 6) do exhibit these artifacts. The typical images are correctly predicted, while the outliers are misclassified due to the presence of JPEG artifacts.

**❌ What Misled the Model**

> The JPEG compression artifacts in the outlier images, particularly the blocky patterns and pixelation, can be visually similar to certain features of the predicted classes. For example, the blocky patterns in Image 2 can resemble the silhouette of a horse, and the pixelation in Image 6 can resemble the texture of a deer.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, but the JPEG artifacts are clearly visible and can be identified as the cause of misclassification. The tagger confidence shown (e.g., 0.4688) reflects the model's uncertainty in distinguishing between the classes due to the visual similarity of the artifacts to the predicted classes.

**🎯 Root Cause**

> JPEG compression artifacts obscure fine details and create blocky patterns that can visually resemble certain features of the predicted classes, leading to misclassification.

### 4.3  Pixelate — 2 failures (0.0%)

**Most misclassified true classes:** deer (1), truck (1)  
**Most common wrong predictions:** ship (1), horse (1)  
**Avg distortion confidence:** 0.2706  
**Epoch distribution:** ep0:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `f70a69d8714e47c19ad3c05c21c14eaf8483b52a.png` | ⭕ typical · d=8.654 | deer | ship | `0.2631` |
| 2 | `f897316cc702fe8d94956cfb5635abe77226aef7.png` | ⭕ typical · d=8.654 | truck | horse | `0.2782` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Pixelate Degradation Analysis
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: The image appears to have pixelate degradation, as the original pixel structure is visible, and the image looks blocky and lacks smooth transitions.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image shows distinct color blobs, which are the result of the pixelate effect. The colors are not smooth but rather appear as blocks of color.
> - **Silhouette Outlines**: Silhouette outlines are partially visible, especially around the edges of the object, where the color blocks transition.
> - **Spatial Layout**: The spatial layout is somewhat discernible, with the object having a recognizable shape, although it is fragmented due to the pixelate effect.
> - **Dominant Hue**: The dominant hue is not clearly defined due to the pixelate effect, but there are distinct areas of blue and yellow.
> 
> #### MOST DEGRADED:
> - **Edges and Background**: The edges and background are the most degraded regions. The pixelate effect is most noticeable in these areas, where the color blocks are less defined and the transitions between colors are abrupt.
> 
> ### Summary:
> The image shows pixelate degradation, with the most significant degradation occurring in the edges and background. The surviving structure includes color blobs and partial silhouette outlines, but the spatial layout and dominant hue are not clearly defined due to the blocky nature of the image.
> 
> Image 2 (typical):
> ### Image 2: Pixelate Degradation Analysis
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: The image appears to be pixelated, which is evident from the blocky appearance of the image. The degradation is visible across the entire image, with no specific region standing out more than others.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color information, but the colors are not distinct and appear as large, uniform blocks. The color blobs are not sharp and are spread across the image.
> - **Silhouette Outlines**: There are no clear silhouette outlines. The image lacks fine details that would define shapes or objects.
> - **Spatial Layout**: The spatial layout is somewhat discernible, as the blocks seem to follow a grid-like pattern, which is typical of pixelated images.
> - **Dominant Hue**: The image has a mix of colors, but the dominant hue is not clear due to the pixelation. The colors appear muted and are not distinct enough to identify a single dominant hue.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The entire image is equally degraded. There is no specific region that has been more destroyed than others. The pixelation affects the entire image uniformly.
> 
> ### Summary:
> The image is pixelated, and the pixelation is visible across the entire image. The surviving structure includes color blobs and a grid-like spatial layout, but the image lacks fine details and sharp outlines. The most degraded feature is the overall image quality due to the pixelation, which affects the entire image uniformly.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.0% of all failures (2 images). Most commonly misclassified: deer(1), truck(1). Most common wrong predictions: ship(1), horse(1). Avg distortion classifier confidence: 0.2706.
> • 100% of pixelate failures in epoch 0 — model never learned to handle this distortion type. Strong signal: add this distortion to training augmentation.
> • Top confusion pairs for pixelate: deer→ship (1 cases), truck→horse (1 cases)

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelate Degradation

**⭕↔⚠️  Typical vs Outlier**

> Both images exhibit pixelate degradation, which is the primary visual artifact affecting the model's prediction.

**❌ What Misled the Model**

> The pixelate effect in both images creates color blobs and silhouette outlines that resemble the shapes of the predicted classes (ship and horse).

**📊 Confidence Assessment**

> The distortion is obvious at 32×32 resolution, as the blocky nature of the pixelate effect is clearly visible, making it easy to identify the degradation. The tagger confidence (0.2631 and 0.2782) suggests that the model is not very confident in its predictions, which aligns with the degradation affecting the image.

**🎯 Root Cause**

> The pixelate effect creates ambiguous color blobs and silhouette outlines that visually resemble the shapes of the predicted classes, leading to misclassification.

### 4.4  Noise — 18 failures (0.4%)

**Most misclassified true classes:** cat (3), deer (3), ship (3), frog (2), bird (2)  
**Most common wrong predictions:** bird (4), airplane (3), dog (3), frog (2), horse (2)  
**Avg distortion confidence:** 0.5255  
**Epoch distribution:** ep0:13 · ep1:3 · ep2:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `923c037ae29d5a008d26c7eed55b179065fdc7c2.png` | ⭕ typical · d=4.441 | deer | bird | `0.7050` |
| 2 | `ae965fede06261b355c47b7eec3fffb53a1b2390.png` | ⭕ typical · d=4.733 | deer | bird | `0.5860` |
| 3 | `8457301456aa7e8474c4a2a0ad49a2cbbf879747.png` | ⭕ typical · d=6.562 | frog | bird | `0.2525` |
| 4 | `f0b84f3bd77dfff521cf6bbd758468a386735d87.png` | ⚠️ outlier · d=21.830 | cat | dog | `0.6751` |
| 5 | `8edbe5432c46445a6cd1048bf4866d2498eca527.png` | ⚠️ outlier · d=21.106 | truck | automobile | `0.5773` |
| 6 | `439b14a3d94ead9dba79f182453835496af496d7.png` | ⚠️ outlier · d=19.753 | automobile | airplane | `0.4763` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Noise Tagged Image
> 
> #### ARTIFACTS:
> - The image appears to be heavily degraded, with no discernible features or structures that can be identified as noise. The entire image is uniformly blurred and lacks any clear color or shape.
> 
> #### SURVIVING STRUCTURE:
> - No surviving structure is visible. The image is entirely indistinguishable, with no color blobs, silhouette outlines, or spatial layout that can be identified.
> 
> #### MOST DEGRADED:
> - The entire image is equally degraded. There are no specific regions or features that stand out as more or less destroyed. The image is uniformly blurred, making it impossible to identify any surviving structure or detail.
> 
> Image 2 (typical):
> ### Image 2: Noise Tagged Image
> 
> #### ARTIFACTS:
> - The image appears to be heavily degraded, with no discernible features or structures that can be identified as noise. The entire image is uniformly blurred and lacks any clear color or shape.
> 
> #### SURVIVING STRUCTURE:
> - There is no surviving structure or color blobs that can be identified. The image is entirely indistinguishable from a uniform blur.
> 
> #### MOST DEGRADED:
> - The entire image is equally degraded. There are no specific regions or features that stand out as more or less destroyed. The image is uniformly blurred, with no distinguishable elements.
> 
> ### Conclusion:
> The image is not a typical example of noise. It appears to be uniformly blurred, with no visible color or shape. The degradation is consistent across the entire image, and no specific regions or features can be identified as more or less destroyed. The image is likely a result of a different type of degradation or corruption, such as Gaussian blur or a similar smoothing effect.
> 
> Image 3 (typical):
> ### Image 3: Noise Tagged
> 
> #### ARTIFACTS:
> The image appears to be heavily degraded, with no discernible structure or color. The entire image looks like a uniform blur with no clear regions or features that can be identified as noise or any other artifact.
> 
> #### SURVIVING STRUCTURE:
> No surviving structure is visible. The image lacks any color blobs, silhouette outlines, or spatial layout. The dominant hue is indistinguishable due to the overall blurriness.
> 
> #### MOST DEGRADED:
> The entire image is equally degraded. There are no specific regions that stand out as more or less destroyed. The blurriness is uniform across the image, making it impossible to identify any particular feature or region as the most degraded.
> 
> ### Conclusion:
> The image is not representative of noise. It appears to be a completely blurred image with no discernible structure or features. The degradation is uniform across the entire image, and no specific region or feature can be identified as more or less destroyed.
> 
> Image 4 (outlier):
> ### Image 4: Noise Tagged
> 
> #### ARTIFACTS:
> The image appears to be heavily pixelated, with no discernible structure or color. The pixelation is uniform across the entire image, suggesting that the image is indeed noisy or has been heavily degraded.
> 
> #### SURVIVING STRUCTURE:
> No surviving structure is visible. The image is composed of a uniform pattern of pixels, with no color blobs, silhouette outlines, or spatial layout that can be identified.
> 
> #### MOST DEGRADED:
> The entire image is equally degraded. There are no specific regions that stand out as more or less degraded than others. The pixelation is consistent across the top-left, center, and background, as well as the edges of the image.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 21.106)
> 
> #### ARTIFACTS:
> - **Noise Degradation**: The image appears to have some noise degradation, particularly in the center region. The colors are not as distinct or uniform as they would be in a clean image. There are some areas where the colors seem to blend or overlap in an unusual way, which is not typical of the CIFAR-10 dataset.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are still visible color blobs, but they are not as sharp or defined as they should be. The colors seem to be clustered in certain areas, but the boundaries between the blobs are not clear.
> - **Silhouette Outlines**: The silhouette outlines are somewhat discernible, but they are not as crisp as they would be in a clean image. The edges of the objects are not well-defined, and there is some blurring or distortion.
> - **Spatial Layout**: The spatial layout is somewhat recognizable, but the arrangement of the objects is not as clear as it should be. The objects appear to be in a grid-like pattern, but the spacing and alignment are not as precise.
> - **Dominant Hue**: The dominant hues are still present, but they are not as vivid or distinct as they should be. The colors are muted and there is a lack of contrast.
> 
> #### MOST DEGRADED:
> - **Center Region**: The center region of the image appears to be the most degraded. The colors are not as distinct, and there is a noticeable lack of sharpness and definition. The blending of colors in this area is unusual and suggests noise degradation.
> 
> In summary, the image shows signs of noise degradation, particularly in the center region. The color blobs and silhouette outlines are still present but are not as sharp or defined as they should be. The spatial layout is somewhat recognizable, but the arrangement of the objects is not as precise. The most degraded region is the center, where the colors are not as distinct and there is a lack of sharpness.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (cluster dist = 19.753)
> 
> #### ARTIFACTS:
> - **Noise Degradation**: The image appears to have some noise degradation, particularly in the center region. The pixels in this area seem to be less distinct and more blurred compared to the surrounding areas.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are some color blobs visible, but they are not well-defined. The colors seem to be smeared and not clearly separated.
> - **Silhouette Outlines**: Silhouette outlines are not clearly visible. The edges of the objects are not sharp, and the transitions between different colors are not distinct.
> - **Spatial Layout**: The spatial layout is somewhat discernible, but the details are not clear. The image appears to have a general shape, but the finer details are lost.
> - **Dominant Hue**: The dominant hue seems to be a mix of blue and white, but the image lacks the clarity to determine a single dominant color.
> 
> #### MOST DEGRADED:
> - **Center Region**: The center region of the image is the most degraded. The pixels here are less distinct, and the color transitions are not clear. This area appears to have the most noise and lacks sharpness.
> 
> In summary, the image shows some noise degradation, particularly in the center region, which makes the color blobs and silhouette outlines less distinct. The spatial layout is somewhat recognizable, but the finer details are lost due to the degradation. The most degraded region is the center of the image.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.4% of all failures (18 images). Most commonly misclassified: cat(3), deer(3), ship(3). Most common wrong predictions: bird(4), airplane(3), dog(3). Avg distortion classifier confidence: 0.5255.
> • 72% of noise failures in epoch 0 — model never learned to handle this distortion type. Strong signal: add this distortion to training augmentation.
> • Top confusion pairs for noise: cat→dog (2 cases), deer→bird (2 cases), ship→airplane (2 cases)

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The images are uniformly blurred and lack any clear color or shape, making it impossible to identify any surviving structure or detail.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) are uniformly blurred and lack any clear structure or color, while the outlier images (Image 4, Image 5, Image 6) show some noise degradation, particularly in the center region, which makes the color blobs and silhouette outlines less distinct.

**❌ What Misled the Model**

> The center region of the images, where the colors are not as distinct and there is a lack of sharpness and definition, misled the model into predicting the wrong class.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, but the tagger's confidence in the wrong predictions (0.7050, 0.5860, 0.2525, 0.6751, 0.5773, 0.4763) indicates that the model was misled by the subtle noise and blurring.

**🎯 Root Cause**

> The model was misled by the subtle noise and blurring in the center region of the images, which made the color blobs and silhouette outlines less distinct and led to the wrong class prediction.

### 4.5  None — 4913 failures (96.2%)

**Most misclassified true classes:** cat (799), deer (671), bird (624), dog (515), truck (459)  
**Most common wrong predictions:** dog (994), bird (688), ship (507), cat (488), airplane (478)  
**Avg distortion confidence:** 0.0000  
**Epoch distribution:** ep0:4072 · ep1:501 · ep2:340

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `0c4d9db3d8db071765d677d758414437f7807968.png` | ⭕ typical · d=0.630 | cat | dog | `0.0000` |
| 2 | `08724f79452de49018c0b94ccae49d628bd8bd31.png` | ⭕ typical · d=0.971 | dog | airplane | `0.0000` |
| 3 | `0f83803efb01c41a3a0f08b78183e183e37ecc06.png` | ⭕ typical · d=2.067 | airplane | bird | `0.0000` |
| 4 | `0f51181a2617cef46fa522582ed69468e5fe4e68.png` | ⚠️ outlier · d=24.676 | deer | bird | `0.0000` |
| 5 | `0c81502bdcfae7ae77be976778219914e1f033c9.png` | ⚠️ outlier · d=24.443 | truck | automobile | `0.0000` |
| 6 | `098ea2899978fd685d615fb456d735210d5efbbb.png` | ⚠️ outlier · d=24.189 | truck | automobile | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's assessment of "NONE" for blur, noise, pixelation, and JPEG artifacts is supported by the image.
> 
> #### CONTENT:
> - **Object Outline:** The object has a distinct outline with a clear shape, suggesting it is not heavily pixelated or distorted.
> - **Size in the Frame:** The object is relatively large in the frame, taking up a significant portion of the image.
> - **Pose or Viewpoint:** The object is viewed from a frontal perspective, allowing for a clear view of its shape and features.
> - **Cropping or Occlusion:** The object is not occluded by other elements in the image, and the cropping is centered on the object, providing a full view of its shape.
> - **Background:** The background is plain and does not contain any distracting elements. The colors of the background are similar to the object, which could potentially make it harder to distinguish the object.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The object is viewed from a frontal angle, which is not unusual and does not contribute to ambiguity.
> - **Small Size:** The object is not small in the frame, so this is not a factor.
> - **Camouflage:** The object does not appear to be camouflaged, as the background is plain and similar in color to the object.
> - **Shapes Shared with Other Categories:** The shape of the object is somewhat ambiguous, as it could be mistaken for other categories such as a bird or a piece of machinery. The lack of fine details and the plain background make it challenging to definitively identify the object.
> 
> Overall, the image is clean and well-captured, but the object's shape and the plain background make it difficult to definitively identify the object.
> 
> Image 2 (typical):
> ### Image 2: Clean and Representative Sample
> 
> #### Quality Check:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors and contrasts are consistent and there are no signs of distortion that the tagger might have missed.
> 
> #### Content:
> - The object in the image is a small, irregularly shaped object with a mix of light and dark tones.
> - The object is positioned centrally in the frame and is relatively small compared to the overall size of the image.
> - The background is plain and does not contain any other objects or elements that could provide additional context or clues about the object's identity.
> - The object's outline is somewhat ambiguous due to its irregular shape and the lack of distinct features.
> 
> #### Ambiguity:
> - The object's shape and coloration make it difficult to identify. It could be mistaken for various small objects such as a piece of food, a toy, or a small electronic device.
> - The lack of distinct features or context in the background further contributes to the ambiguity of the object's identity.
> 
> Overall, the image is clean and representative of a typical sample, making it a good example for analysis and comparison with other images.
> 
> Image 3 (typical):
> ### Image 3: Clean and Representative Sample
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there are no signs of distortion that the tagger missed.
> 
> #### CONTENT:
> - The object in the image is a bird, specifically a blue jay.
> - The bird is positioned in the center of the frame, occupying a significant portion of the image.
> - The bird is in a side profile, facing to the left.
> - The background is plain and consists of a uniform green color, which is typical of grass or a similar natural setting.
> 
> #### AMBIGUITY:
> - The bird's outline is clear, and the blue and white coloration is distinct and easily recognizable.
> - The size of the bird in the frame is large enough to be easily identified as a bird.
> - The bird's pose and coloration are not ambiguous and are consistent with the typical appearance of a blue jay.
> - There are no unusual angles or shapes that would make the bird hard to recognize. The bird's features, such as its beak, wings, and tail, are clearly visible and distinct.
> 
> Overall, this image is a clean and representative sample of a blue jay, with no ambiguity in its identification.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's assessment of "NONE" for these issues is supported by the image's clarity.
> 
> #### CONTENT:
> - **Object Outline:** The object in the image appears to be a small, elongated figure with a distinct head and body, resembling a deer or antelope.
> - **Size in the Frame:** The object is relatively small compared to the overall size of the image, taking up a significant portion of the frame but not dominating it.
> - **Pose or Viewpoint:** The object is positioned in a side profile, with its head slightly tilted upwards, giving a sense of movement or alertness.
> - **Cropping or Occlusion:** The object is fully visible without any significant cropping or occlusion. The background is plain and does not interfere with the object's visibility.
> - **Background:** The background is a uniform, light color, which contrasts with the object, making it stand out.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The side profile and the tilt of the head could make it ambiguous at first glance, as it might resemble other animals or objects.
> - **Small Size:** The object is small, which could contribute to the difficulty in recognizing it.
> - **Shapes Shared with Other Categories:** The elongated shape and the presence of a head and body could be shared with other categories, such as birds or small mammals, which might make it harder to identify.
> 
> Overall, the image is clean and well-captured, with the object clearly visible against a plain background. The small size and the side profile pose some ambiguity, but the image quality is good, and the object is not obscured or distorted.
> 
> Image 5 (outlier):
> ### Image 5:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors and contrast are consistent and there are no signs of distortion that the tagger might have missed.
> 
> #### CONTENT:
> The object in the image is a yellow and black object with a distinct shape. It appears to be a rectangular block with rounded edges, possibly a toy or a small object. The object is centered in the frame and takes up a significant portion of the image. The background is plain and does not provide any additional context or clues about the object's identity.
> 
> #### AMBIGUITY:
> The object is hard to recognize due to its ambiguous shape and color. The yellow and black coloration could be associated with various objects, such as a toy, a piece of food, or a small electronic device. The lack of additional context or features in the image makes it challenging to determine the exact nature of the object. The object's size and shape are not typical of any specific category, which adds to the ambiguity.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there is no evidence of low contrast or unusual coloration that could have been missed by the tagger.
> 
> #### CONTENT:
> - **Object Outline:** The object has a distinct outline with a rectangular shape and rounded edges. It appears to be a blocky structure with a slightly irregular shape.
> - **Size in the Frame:** The object is medium-sized, taking up a significant portion of the image but not dominating the entire frame.
> - **Pose or Viewpoint:** The object is viewed from a slightly angled perspective, giving a sense of depth and dimensionality.
> - **Cropping or Occlusion:** The object is fully visible with no apparent cropping or occlusion. The background is plain and does not distract from the object.
> - **Background:** The background is a uniform dark color, which contrasts with the lighter color of the object, making it stand out.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The object's shape and angle make it somewhat ambiguous, as it could be interpreted as a variety of objects depending on the viewer's perspective.
> - **Small Size:** While the object is not tiny, its size relative to the frame and the lack of context make it challenging to identify precisely.
> - **Camouflage:** The object does not have a pattern that would suggest camouflage, but its shape and color could be mistaken for other objects.
> - **Shapes Shared with Other Categories:** The object's shape is somewhat generic and could be mistaken for other categories such as a piece of furniture, a toy, or a small electronic device.
> 
> Overall, the object is visually distinct and the lack of context makes it challenging to definitively identify, but there are no signs of degradation that would affect the classification.

#### 🔧 Verification Tool Results

> • None accounts for 96.2% of all failures (4913 images). Most commonly misclassified: cat(799), deer(671), bird(624). Most common wrong predictions: dog(994), bird(688), ship(507). The tagger found no distortion in these images.
> • 83% of no-distortion failures are in epoch 0 — the model is simply undertrained on these images; more training may help.
> • Top confusion pairs for none: cat→dog (402 cases), truck→automobile (244 cases), deer→bird (226 cases)

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Visual ambiguity between classes

**⭕↔⚠️  Typical vs Outlier**

> The typical images fail due to visual ambiguity, while the outlier images fail due to a likely wrong label.

**❌ What Misled the Model**

> The object's shape and coloration in the typical images are ambiguous, resembling other classes such as a bird or a piece of machinery. In the outlier images, the object's shape and coloration are ambiguous and could be mistaken for other objects, such as a toy or a small electronic device.

**📊 Confidence Assessment**

> The tagger's confidence in the absence of distortion is high, as the images appear clean and well-captured. However, the ambiguity in the object's shape and coloration makes it challenging to definitively identify the object.

**🎯 Root Cause**

> The model misclassifies the images due to the visual ambiguity between the object's shape and coloration and other classes.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The misclassification is triggered by the lack of sharpness and detail in the images, which makes it difficult for the model to distinguish between the classes. |
| **jpeg** | JPEG compression artifacts obscure fine details and create blocky patterns that can visually resemble certain features of the predicted classes, leading to misclassification. |
| **pixelate** | The pixelate effect creates ambiguous color blobs and silhouette outlines that visually resemble the shapes of the predicted classes, leading to misclassification. |
| **noise** | The model was misled by the subtle noise and blurring in the center region of the images, which made the color blobs and silhouette outlines less distinct and led to the wrong class prediction. |
| **none** | The model misclassifies the images due to the visual ambiguity between the object's shape and coloration and other classes. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (96.2% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (2.1% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **ImageCompression with a quality range** | Quality level varies; one fixed setting under-covers it. ImageCompression with a quality range. | jpeg (1.3% of failures) | Robustness across compression strengths. | `jpeg-albumentations-quality` |
| 🟢 LOW | **Add random Gaussian noise to a fraction of training tensors before Normalize** | Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs. Add random Gaussian noise to a fraction of training tensors before Normalize. | noise (0.4% of failures) | Higher accuracy on noisy inputs; watch clean accuracy for a small drop. | `noise-gaussian-aug` |
| 🟢 LOW | **Randomly downscale then upscale training images with nearest-neighbour resampling** | Detail is lost to downscale-then-upscale; the model has not seen blocky edges. Randomly downscale then upscale training images with nearest-neighbour resampling. | pixelate (0.0% of failures) | Higher accuracy on pixelated inputs. | `pixelate-downscale-aug` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (4913 failures)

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

**`none-label-smoothing`** · evidence: standard  
*Cause:* Hard one-hot targets push the model to be overconfident on classes it cannot tell apart.  
*Fix:* Use label smoothing in the loss.  
*Expected:* Better calibration; small accuracy change.  
*Source:* torch.nn.CrossEntropyLoss label_smoothing argument (PyTorch docs); effect unmeasured here

```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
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

*Report generated by `visiondev diagnose` · 2026-11-29 13:34*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*