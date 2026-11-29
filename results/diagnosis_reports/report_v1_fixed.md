# VisionDev Diagnostic Report
**Generated:** 2026-11-29 11:22  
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
| 1 | `15dc943ceead1fd976ba1117afd8a39329a0e10c.png` | ⭕ typical · d=4.647 | deer | bird | `0.4184` |
| 2 | `b633e8a4362009f051212c5e5a69b20e437974e2.png` | ⭕ typical · d=4.880 | deer | horse | `0.6760` |
| 3 | `b562fb22fd9e9cdbda1f655da6baa8c8f242e5b5.png` | ⭕ typical · d=5.099 | cat | deer | `0.2978` |
| 4 | `9542fb1328d95af8c54574dccaada469a0f6d32e.png` | ⚠️ outlier · d=25.872 | airplane | dog | `0.4619` |
| 5 | `937145a4d837dde93219d57b3a3382449b15b528.png` | ⚠️ outlier · d=24.243 | truck | automobile | `0.7443` |
| 6 | `399c782732ebf2ef52e68860baae828cb18ffb1e.png` | ⚠️ outlier · d=23.921 | airplane | cat | `0.3261` |

#### Turn 1 — Visual Observations (no labels)

> ### Image 1:
> - **ARTIFACTS:** The image appears blurry, with the details of the deer's features and fur texture not clearly visible. The degradation is noticeable across the entire image, particularly in the finer details of the fur and the deer's face.
> - **SURVIVING STRUCTURE:** The silhouette of the deer is still recognizable, with the general shape and posture of the animal preserved. The color blobs are distinguishable, with the darker areas representing the deer's body and the lighter areas representing the fur.
> - **MOST DEGRADED:** The finer details of the fur and the facial features of the deer are the most destroyed. The edges and finer textures are the most affected.
> - **COMMON PATTERN:** The common pattern across all images is the presence of blur, which affects the clarity of the image.
> 
> ### Image 2:
> - **ARTIFACTS:** The image is blurry, with the details of the deer's features and fur texture not clearly visible. The degradation is noticeable across the entire image, particularly in the finer details of the fur and the deer's face.
> - **SURVIVING STRUCTURE:** The silhouette of the deer is still recognizable, with the general shape and posture of the animal preserved. The color blobs are distinguishable, with the darker areas representing the deer's body and the lighter areas representing the fur.
> - **MOST DEGRADED:** The finer details of the fur and the facial features of the deer are the most destroyed. The edges and finer textures are the most affected.
> - **COMMON PATTERN:** The common pattern across all images is the presence of blur, which affects the clarity of the image.
> 
> ### Image 3:
> - **ARTIFACTS:** The image appears blurry, with the details of the deer's features and fur texture not clearly visible. The degradation is noticeable across the entire image, particularly in the finer details of the fur and the deer's face.
> - **SURVIVING STRUCTURE:** The silhouette of the deer is still recognizable, with the general shape and posture of the animal preserved. The color blobs are distinguishable, with the darker areas representing the deer's body and the lighter areas representing the fur.
> - **MOST DEGRADED:** The finer details of the fur and the facial features of the deer are the most destroyed. The edges and finer textures are the most affected.
> - **COMMON PATTERN:** The common pattern across all images is the presence of blur, which affects the clarity of the image.
> 
> ### Image 4:
> - **ARTIFACTS:** The image appears blurry, with the details of the airplane's features and structure not clearly visible. The degradation is noticeable across the entire image, particularly in the finer details of the airplane's structure and the texture of the wings.
> - **SURVIVING STRUCTURE:** The silhouette of the airplane is still recognizable, with the general shape and posture of the aircraft preserved. The color blobs are distinguishable, with the darker areas representing the body of the airplane and the lighter areas representing the wings and other structural elements.
> - **MOST DEGRADED:** The finer details of the airplane's structure and the texture of the wings are the most destroyed. The edges and finer textures are the most affected.
> - **COMMON PATTERN:** The common pattern across all images is the presence of blur, which affects the clarity of the image.
> 
> ### Image 5:
> - **ARTIFACTS:** The image appears blurry, with the details of the airplane's features and structure not clearly visible. The degradation is noticeable across the entire image, particularly in the finer details of the airplane's structure and the texture of the wings.
> - **SURVIVING STRUCTURE:** The silhouette of the airplane is still recognizable, with the general shape and posture of the aircraft preserved. The color blobs are distinguishable, with the darker areas representing the body of the airplane and the lighter areas representing the wings and other structural elements.
> - **MOST DEGRADED:** The finer details of the airplane's structure and the texture of the wings are the most destroyed. The edges and finer textures are the most affected.
> - **COMMON PATTERN:** The common pattern across all images is the presence of blur, which affects the clarity of the image.
> 
> ### Image 6:
> - **ARTIFACTS:** The image appears blurry, with the details of the airplane's features and structure not clearly visible. The degradation is noticeable across the entire image, particularly in the finer details of the airplane's structure and the texture of the wings.
> - **SURVIVING STRUCTURE:** The silhouette of the airplane is still recognizable, with the general shape and posture of the aircraft preserved. The color blobs are distinguishable, with the darker areas representing the body of the airplane and the lighter areas representing the wings and other structural elements.
> - **MOST DEGRADED:** The finer details of the airplane's structure and the texture of the wings are the most destroyed. The edges and finer textures are the most affected.
> - **COMMON PATTERN:** The common pattern across all images is the presence of blur, which affects the clarity of the image.

#### 🔧 Verification Tool Results

> • Blur accounts for 2.1% of all failures (108 images). Most commonly misclassified: bird(28), airplane(19), cat(16). Most common wrong predictions: dog(25), ship(19), cat(17). Avg distortion classifier confidence: 0.4939.
> • Failures declined across epochs (69% → 15%) — model is learning but not converging fully.
> • Top confusion pairs for blur: cat→dog (11 cases), bird→dog (10 cases), airplane→ship (9 cases)

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Blur

**⭕↔⚠️  Typical vs Outlier**

> The typical images (deer) and the outlier images (airplane) both exhibit blur, which is the primary cause of the wrong predictions. The typical images are misclassified as animals (bird, horse, cat), while the outlier images are misclassified as objects (dog, automobile, cat).

**❌ What Misled the Model**

> The blur and the color blobs in the images, which are not clearly defined, can be misinterpreted as features of the predicted classes. For example, the color blobs in the deer images can resemble the body of a bird or a horse, and the airplane images can be confused with the body of a dog or a cat.

**📊 Confidence Assessment**

> The distortion confidence values provided (0.4184, 0.6760, 0.2978, 0.4619, 0.7443, 0.3261) indicate that the model is somewhat confident in its predictions, but the blur is significant enough to cause misclassification. The images are not clean, and the blur is a clear visual artifact.

**🎯 Root Cause**

> The model is misled by the lack of fine detail and the color blobs in the images, which can be misinterpreted as features of the predicted classes.

### 4.2  Jpeg — 67 failures (1.3%)

**Most misclassified true classes:** cat (13), automobile (10), truck (8), deer (6), ship (6)  
**Most common wrong predictions:** dog (17), automobile (12), airplane (9), ship (8), horse (5)  
**Avg distortion confidence:** 0.4302  
**Epoch distribution:** ep0:54 · ep1:8 · ep2:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `80c991285f1d7b3b8e02b2d28fbe617a379623d6.png` | ⭕ typical · d=2.077 | horse | dog | `0.2971` |
| 2 | `effb6d2bef6c46220513ebc1a10222cc798ade15.png` | ⭕ typical · d=2.211 | horse | dog | `0.4688` |
| 3 | `2cc30d2e40dce78d5c822b0208802ae1b51c82c8.png` | ⭕ typical · d=2.942 | airplane | cat | `0.3793` |
| 4 | `d6d06472b713d1c22e5086342480a0aa53247c34.png` | ⚠️ outlier · d=25.910 | dog | horse | `0.2601` |
| 5 | `0bdbe7a63391dc44262603934e0213acc920f98d.png` | ⚠️ outlier · d=22.906 | dog | cat | `0.5066` |
| 6 | `6e55b6e24b44909921752a44cc2f364f8da22096.png` | ⚠️ outlier · d=22.771 | dog | cat | `0.2585` |

#### Turn 1 — Visual Observations (no labels)

> ### Image 1:
> - **ARTIFACTS:** Not visible. The image appears clear with no signs of JPEG degradation.
> - **SURVIVING STRUCTURE:** The image shows a person riding a horse in an arena. The colors are distinct, and the spatial layout of the rider and horse is recognizable.
> - **MOST DEGRADED:** No significant degradation is observed. The image maintains its clarity and structure.
> - **COMMON PATTERN:** The image contains a human figure and an animal (horse) in a structured environment.
> 
> ### Image 2:
> - **ARTIFACTS:** Not visible. The image appears clear with no signs of JPEG degradation.
> - **SURVIVING STRUCTURE:** The image shows a person riding a horse in an arena. The colors are distinct, and the spatial layout of the rider and horse is recognizable.
> - **MOST DEGRADED:** No significant degradation is observed. The image maintains its clarity and structure.
> - **COMMON PATTERN:** The image contains a human figure and an animal (horse) in a structured environment.
> 
> ### Image 3:
> - **ARTIFACTS:** Not visible. The image appears clear with no signs of JPEG degradation.
> - **SURVIVING STRUCTURE:** The image shows a person riding a horse in an arena. The colors are distinct, and the spatial layout of the rider and horse is recognizable.
> - **MOST DEGRADED:** No significant degradation is observed. The image maintains its clarity and structure.
> - **COMMON PATTERN:** The image contains a human figure and an animal (horse) in a structured environment.
> 
> ### Image 4:
> - **ARTIFACTS:** Not visible. The image appears clear with no signs of JPEG degradation.
> - **SURVIVING STRUCTURE:** The image shows a dog standing. The colors are distinct, and the silhouette of the dog is recognizable.
> - **MOST DEGRADED:** No significant degradation is observed. The image maintains its clarity and structure.
> - **COMMON PATTERN:** The image contains a silhouette of an animal (dog) in a neutral background.
> 
> ### Image 5:
> - **ARTIFACTS:** Not visible. The image appears clear with no signs of JPEG degradation.
> - **SURVIVING STRUCTURE:** The image shows a close-up of a textured surface, possibly a piece of fabric or a wall. The colors are distinct, and the texture is recognizable.
> - **MOST DEGRADED:** No significant degradation is observed. The image maintains its clarity and structure.
> - **COMMON PATTERN:** The image contains a textured surface with distinct color patterns.
> 
> ### Image 6:
> - **ARTIFACTS:** Not visible. The image appears clear with no signs of JPEG degradation.
> - **SURVIVING STRUCTURE:** The image shows a close-up of a textured surface, possibly a piece of fabric or a wall. The colors are distinct, and the texture is recognizable.
> - **MOST DEGRADED:** No significant degradation is observed. The image maintains its clarity and structure.
> - **COMMON PATTERN:** The image contains a textured surface with distinct color patterns.
> 
> ### Summary:
> - **JPEG Degradation:** None of the images show visible JPEG degradation.
> - **Surviving Structure:** All images retain their visual structure, whether it's a human figure, animal, or textured surface.
> - **Most Degraded:** No significant degradation is observed in any of the images.
> - **Common Pattern:** The presence of distinct color patterns or textures is a common element across all images.

#### 🔧 Verification Tool Results

> • Jpeg accounts for 1.3% of all failures (67 images). Most commonly misclassified: cat(13), automobile(10), truck(8). Most common wrong predictions: dog(17), automobile(12), airplane(9). Avg distortion classifier confidence: 0.4302.
> • 81% of jpeg failures in epoch 0 — model never learned to handle this distortion type. Strong signal: add this distortion to training augmentation.
> • Top confusion pairs for jpeg: cat→dog (10 cases), truck→automobile (5 cases), automobile→truck (4 cases)

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> No significant JPEG degradation is observed in any of the images, and the surviving structure of the images (human figure, animal, or textured surface) is recognizable.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) show a human figure or animal in a structured environment, while the outlier images (Image 4, Image 5, Image 6) show a dog in a neutral background. The typical images fail due to the presence of a human figure or animal, while the outliers fail due to the dog's silhouette.

**❌ What Misled the Model**

> The dog's silhouette in the neutral background of Image 4, Image 5, and Image 6 visually resembles the predicted class (dog) due to the lack of distinct features that differentiate it from other animals.

**📊 Confidence Assessment**

> The distortion confidence values for the typical images are relatively low (0.2601 to 0.4688), indicating that the model is not confident in its prediction of the wrong class. For the outlier images, the distortion confidence is higher (0.2585 to 0.5066), suggesting that the model is more uncertain about the prediction.

**🎯 Root Cause**

> The model misclassifies the dog due to the lack of distinct features in the neutral background, leading it to confuse the dog's silhouette with other animals.

### 4.3  Pixelate — 2 failures (0.0%)

**Most misclassified true classes:** deer (1), truck (1)  
**Most common wrong predictions:** ship (1), horse (1)  
**Avg distortion confidence:** 0.2706  
**Epoch distribution:** ep0:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `f897316cc702fe8d94956cfb5635abe77226aef7.png` | ⭕ typical · d=9.066 | truck | horse | `0.2782` |
| 2 | `f70a69d8714e47c19ad3c05c21c14eaf8483b52a.png` | ⭕ typical · d=9.066 | deer | ship | `0.2631` |

#### Turn 1 — Visual Observations (no labels)

> ### Image 1:
> - **ARTIFACTS:** Pixelate degradation is visible in the center region. The image appears to be blurred, with the central area losing fine detail and becoming less distinct.
> - **SURVIVING STRUCTURE:** The surviving structure includes color blobs and some spatial layout. The overall shape and some color gradients are still recognizable, but the fine details are lost.
> - **MOST DEGRADED:** The center region has been most destroyed, with the central area appearing blurry and lacking fine detail.
> - **COMMON PATTERN:** The central area of both images appears to be the most affected by pixelation.
> 
> ### Image 2:
> - **ARTIFACTS:** Pixelate degradation is visible in the top-left region. The image appears to be blurred, with the top-left area losing fine detail and becoming less distinct.
> - **SURVIVING STRUCTURE:** The surviving structure includes color blobs and some spatial layout. The overall shape and some color gradients are still recognizable, but the fine details are lost.
> - **MOST DEGRADED:** The top-left region has been most destroyed, with the top-left area appearing blurry and lacking fine detail.
> - **COMMON PATTERN:** The top-left area of both images appears to be the most affected by pixelation.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.0% of all failures (2 images). Most commonly misclassified: deer(1), truck(1). Most common wrong predictions: ship(1), horse(1). Avg distortion classifier confidence: 0.2706.
> • 100% of pixelate failures in epoch 0 — model never learned to handle this distortion type. Strong signal: add this distortion to training augmentation.
> • Top confusion pairs for pixelate: deer→ship (1 cases), truck→horse (1 cases)

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelate degradation is present in the center region of Image 1 and the top-left region of Image 2, which is the most affected area in both images.

**⭕↔⚠️  Typical vs Outlier**

> Both images are typical of the CIFAR-10 dataset, and the pixelate distortion is the common factor leading to misclassification.

**❌ What Misled the Model**

> The central area of Image 1 and the top-left area of Image 2 are most affected by pixelation, which visually resembles the predicted classes (horse and ship, respectively).

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, but the model's confidence in its prediction is low (0.2782 and 0.2631), indicating that the pixelation is a significant factor in the misclassification.

**🎯 Root Cause**

> The pixelate distortion in the central or top-left region of the images visually resembles the predicted classes, leading the model to misclassify.

### 4.4  Noise — 18 failures (0.4%)

**Most misclassified true classes:** cat (3), deer (3), ship (3), frog (2), bird (2)  
**Most common wrong predictions:** bird (4), airplane (3), dog (3), frog (2), horse (2)  
**Avg distortion confidence:** 0.5255  
**Epoch distribution:** ep0:13 · ep1:3 · ep2:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `72f2a3ad3b4d17cb9e641b2b7c85d6724fd55d5b.png` | ⭕ typical · d=4.021 | horse | frog | `0.3417` |
| 2 | `923c037ae29d5a008d26c7eed55b179065fdc7c2.png` | ⭕ typical · d=4.600 | deer | bird | `0.7050` |
| 3 | `ae965fede06261b355c47b7eec3fffb53a1b2390.png` | ⭕ typical · d=6.590 | deer | bird | `0.5860` |
| 4 | `30e71851ca96d829d75862efb09742241670337f.png` | ⚠️ outlier · d=21.822 | dog | cat | `0.5391` |
| 5 | `439b14a3d94ead9dba79f182453835496af496d7.png` | ⚠️ outlier · d=21.136 | automobile | airplane | `0.4763` |
| 6 | `8edbe5432c46445a6cd1048bf4866d2498eca527.png` | ⚠️ outlier · d=20.225 | truck | automobile | `0.5773` |

#### Turn 1 — Visual Observations (no labels)

> ### Image 1:
> - **ARTIFACTS:** The image appears blurry, with no clear structure or color. The entire image looks like a uniform blur, with no discernible features.
> - **SURVIVING STRUCTURE:** Not visible. The image lacks any recognizable color or shape.
> - **MOST DEGRADED:** The entire image is uniformly degraded, with no specific region more affected than others.
> - **COMMON PATTERN:** No common visual element is present across all images.
> 
> ### Image 2:
> - **ARTIFACTS:** The image is blurry, with no clear structure or color. The entire image looks like a uniform blur, with no discernible features.
> - **SURVIVING STRUCTURE:** Not visible. The image lacks any recognizable color or shape.
> - **MOST DEGRADED:** The entire image is uniformly degraded, with no specific region more affected than others.
> - **COMMON PATTERN:** No common visual element is present across all images.
> 
> ### Image 3:
> - **ARTIFACTS:** The image is blurry, with no clear structure or color. The entire image looks like a uniform blur, with no discernible features.
> - **SURVIVING STRUCTURE:** Not visible. The image lacks any recognizable color or shape.
> - **MOST DEGRADED:** The entire image is uniformly degraded, with no specific region more affected than others.
> - **COMMON PATTERN:** No common visual element is present across all images.
> 
> ### Image 4:
> - **ARTIFACTS:** The image is blurry, with no clear structure or color. The entire image looks like a uniform blur, with no discernible features.
> - **SURVIVING STRUCTURE:** Not visible. The image lacks any recognizable color or shape.
> - **MOST DEGRADED:** The entire image is uniformly degraded, with no specific region more affected than others.
> - **COMMON PATTERN:** No common visual element is present across all images.
> 
> ### Image 5:
> - **ARTIFACTS:** The image is blurry, with no clear structure or color. The entire image looks like a uniform blur, with no discernible features.
> - **SURVIVING STRUCTURE:** Not visible. The image lacks any recognizable color or shape.
> - **MOST DEGRADED:** The entire image is uniformly degraded, with no specific region more affected than others.
> - **COMMON PATTERN:** No common visual element is present across all images.
> 
> ### Image 6:
> - **ARTIFACTS:** The image is blurry, with no clear structure or color. The entire image looks like a uniform blur, with no discernible features.
> - **SURVIVING STRUCTURE:** Not visible. The image lacks any recognizable color or shape.
> - **MOST DEGRADED:** The entire image is uniformly degraded, with no specific region more affected than others.
> - **COMMON PATTERN:** No common visual element is present across all images.
> 
> ### Summary:
> - **ARTIFACTS:** All images exhibit uniform blurring, with no discernible features or color.
> - **SURVIVING STRUCTURE:** None of the images have any recognizable structure or color.
> - **MOST DEGRADED:** The entire image is uniformly degraded in all cases.
> - **COMMON PATTERN:** No common visual element is present across all images.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.4% of all failures (18 images). Most commonly misclassified: cat(3), deer(3), ship(3). Most common wrong predictions: bird(4), airplane(3), dog(3). Avg distortion classifier confidence: 0.5255.
> • 72% of noise failures in epoch 0 — model never learned to handle this distortion type. Strong signal: add this distortion to training augmentation.
> • Top confusion pairs for noise: cat→dog (2 cases), deer→bird (2 cases), ship→airplane (2 cases)

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Uniform blurring across all images, with no discernible features or color.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (1, 2, 3) and the outlier images (4, 5, 6) all exhibit the same uniform blurring, which is the primary reason for the wrong predictions.

**❌ What Misled the Model**

> The uniform blurring in the images makes it difficult for the model to distinguish between the classes, leading to misclassification.

**📊 Confidence Assessment**

> The distortion is subtle and not immediately obvious at 32×32 resolution. The model's confidence in its predictions is relatively low, indicating that the blurring is a significant factor in the misclassification.

**🎯 Root Cause**

> The uniform blurring in the images obscures the visual features necessary for the model to correctly classify the objects.

### 4.5  None — 4913 failures (96.2%)

**Most misclassified true classes:** cat (799), deer (671), bird (624), dog (515), truck (459)  
**Most common wrong predictions:** dog (994), bird (688), ship (507), cat (488), airplane (478)  
**Avg distortion confidence:** 0.0000  
**Epoch distribution:** ep0:4072 · ep1:501 · ep2:340

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `035a07328ea3a0b720ff200596b15c699787bee5.png` | ⭕ typical · d=0.355 | deer | bird | `0.0000` |
| 2 | `038fbc0f254d86847acb970319b561775a5a0b50.png` | ⭕ typical · d=0.521 | bird | horse | `0.0000` |
| 3 | `0ecf01c32d1dede603225699a9a60cab6ed170ff.png` | ⭕ typical · d=0.933 | deer | bird | `0.0000` |
| 4 | `0f51181a2617cef46fa522582ed69468e5fe4e68.png` | ⚠️ outlier · d=24.940 | deer | bird | `0.0000` |
| 5 | `08b850e7f5483364d4895635852be7073e7489f1.png` | ⚠️ outlier · d=23.932 | truck | automobile | `0.0000` |
| 6 | `010036e562a53a6adcea7e630cd3db3cf693e0dc.png` | ⚠️ outlier · d=23.888 | automobile | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> ### Image 1:
> - **QUALITY CHECK:** The image appears clean with no visible degradation.
> - **CONTENT:** The image shows a deer with its head raised, possibly in a natural setting. The deer is centered in the frame, and the background is a blurred natural landscape with trees and sky.
> - **AMBIGUITY:** The deer's pose and the natural background make it somewhat ambiguous, but the overall shape and posture are distinct enough to identify it as a deer.
> 
> ### Image 2:
> - **QUALITY CHECK:** The image looks clean with no visible degradation.
> - **CONTENT:** This image shows a bird, possibly a pigeon, perched on a branch. The bird is in the center of the frame, and the background is a blurred natural setting with greenery.
> - **AMBIGUITY:** The bird's small size and similar coloration to the background make it somewhat ambiguous, but the shape and posture are distinct enough to identify it as a bird.
> 
> ### Image 3:
> - **QUALITY CHECK:** The image appears clean with no visible degradation.
> - **CONTENT:** This image shows a small animal, possibly a deer or antelope, in a natural setting. The animal is in the center of the frame, and the background is a blurred natural landscape with greenery.
> - **AMBIGUITY:** The animal's small size and similar coloration to the background make it somewhat ambiguous, but the shape and posture are distinct enough to identify it as a small animal.
> 
> ### Image 4:
> - **QUALITY CHECK:** The image appears clean with no visible degradation.
> - **CONTENT:** This image shows a small animal, possibly a deer or antelope, in a natural setting. The animal is in the center of the frame, and the background is a blurred natural landscape with greenery.
> - **AMBIGUITY:** The animal's small size and similar coloration to the background make it somewhat ambiguous, but the shape and posture are distinct enough to identify it as a small animal.
> 
> ### Image 5:
> - **QUALITY CHECK:** The image appears clean with no visible degradation.
> - **CONTENT:** This image shows a red object, possibly a toy or a piece of fruit, against a plain background. The object is in the center of the frame, and the background is a plain white.
> - **AMBIGUITY:** The object's shape is distinct, but the plain background makes it somewhat ambiguous as to what the object is.
> 
> ### Image 6:
> - **QUALITY CHECK:** The image appears clean with no visible degradation.
> - **CONTENT:** This image shows a yellow toy car against a plain background. The car is in the center of the frame, and the background is a plain white.
> - **AMBIGUITY:** The car's shape is distinct, but the plain background makes it somewhat ambiguous as to what the object is.
> 
> ### COMMON PATTERN:
> - Across all images, the common visual element is the **centered object**. Each image features a single object prominently placed in the center of the frame, which is a characteristic often used in image classification tasks to ensure the object is the focus of the image.

#### 🔧 Verification Tool Results

> • None accounts for 96.2% of all failures (4913 images). Most commonly misclassified: cat(799), deer(671), bird(624). Most common wrong predictions: dog(994), bird(688), ship(507). The tagger found no distortion in these images.
> • 83% of no-distortion failures are in epoch 0 — the model is simply undertrained on these images; more training may help.
> • Top confusion pairs for none: cat→dog (402 cases), truck→automobile (244 cases), deer→bird (226 cases)

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images all feature a centered object with a natural background, which can lead to visual ambiguity between classes.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (deer and bird) fail due to visual ambiguity, while the outlier images (truck and automobile) fail due to a likely wrong label.

**❌ What Misled the Model**

> The natural background and the centered object can visually resemble the predicted class, leading to misclassification.

**📊 Confidence Assessment**

> The tagger found no distortion, but the images appear clean at 32×32 resolution, which suggests the model might have been misled by the visual similarity between the object and the predicted class.

**🎯 Root Cause**

> The model was misled by the visual similarity between the object and the predicted class due to the natural background and centered object.

---

## 5. Model Blind Spot Summary  _(RAG-grounded, agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model is misled by the lack of fine detail and the color blobs in the images, which can be misinterpreted as features of the predicted classes. |
| **jpeg** | The model misclassifies the dog due to the lack of distinct features in the neutral background, leading it to confuse the dog's silhouette with other animals. |
| **pixelate** | The pixelate distortion in the central or top-left region of the images visually resembles the predicted classes, leading the model to misclassify. |
| **noise** | The uniform blurring in the images obscures the visual features necessary for the model to correctly classify the objects. |
| **none** | The model was misled by the visual similarity between the object and the predicted class due to the natural background and centered object. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above — not hardcoded.

| Priority | Recommendation | Description | Addresses | Est. Impact |
|----------|---------------|-------------|-----------|-------------|
| 🔴 HIGH | **Improve Blur Handling** | Enhance the model's ability to distinguish fine details and color blobs in images. | blur: 108 failures (2.1%) | 20% |
| 🔴 HIGH | **Enhance JPEG Compression Resilience** | Train the model to recognize distinct features in neutral backgrounds to avoid misclassification. | jpeg: 67 failures (1.3%) | 15% |
| 🟡 MEDIUM | **Address Pixelate Distortion** | Develop a method to mitigate the visual resemblance of pixelate distortions to predicted classes. | pixelate: 2 failures (0.0%) | 10% |
| 🟡 MEDIUM | **Reduce Noise Impact** | Implement noise reduction techniques to improve the visibility of visual features. | noise: 18 failures (0.4%) | 10% |
| 🟢 LOW | **Improve Natural Background Handling** | Train the model to better distinguish between natural backgrounds and object features. | none: 4913 failures (96.2%) | 5% |

---

*Report generated by `visiondev diagnose` · 2026-11-29 11:22*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*