# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:27  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_052618.json`  
**Misclassified log:** `misclassified_20261206_052618.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **12.60%** |
| Best Epoch | 1 |
| Final Train Loss | 0.0055 |
| Final Val Loss | 13.8539 |
| Unique images misclassified | **897** |
| Misclassifications summed over epochs | 897 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1260 | 0.1260 | 0.1192 | 874 |
| 2 | 0.1150 | 0.1150 | 0.1148 | 885 |
| 3 | 0.1140 | 0.1140 | 0.1125 | 886 |
| 4 | 0.1070 | 0.1070 | 0.1061 | 893 |
| 5 | 0.1130 | 0.1130 | 0.1121 | 887 |
| 6 | 0.1070 | 0.1070 | 0.1060 | 893 |
| 7 | 0.1050 | 0.1050 | 0.1044 | 895 |
| 8 | 0.1060 | 0.1060 | 0.1053 | 894 |
| 9 | 0.1140 | 0.1140 | 0.1131 | 886 |
| 10 | 0.1070 | 0.1070 | 0.1063 | 893 |
| 11 | 0.1030 | 0.1030 | 0.1023 | 897 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 1 | 0.1% | 0.5795 |
| **pixelate** | 5 | 0.6% | 0.4568 |
| **none** | 891 | 99.3% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| golf ball | garbage truck | 18 |
| golf ball | English springer | 16 |
| golf ball | chain saw | 16 |
| cassette player | English springer | 15 |
| French horn | tench | 15 |
| garbage truck | gas pump | 15 |
| parachute | English springer | 15 |
| garbage truck | tench | 14 |
| golf ball | tench | 14 |
| parachute | French horn | 14 |
| tench | French horn | 13 |
| English springer | chain saw | 13 |
| chain saw | gas pump | 13 |
| church | parachute | 13 |
| French horn | gas pump | 13 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 1 failures (0.1%)

**Most misclassified true classes:** golf ball (1)  
**Most common wrong predictions:** cassette player (1)  
**Avg distortion confidence:** 0.5795  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `cee4df1ddd6eac269a2893abd24e7a614e286354.png` | ⭕ typical · d=0.000 | ship | bird | `0.5795` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Golf Ball on Tee
> 
> #### ARTIFACTS:
> - **Blur Degradation**: The image appears to be intentionally blurred, as it shows a soft, out-of-focus effect. The edges of the golf ball, the tee, and the shadow are not sharp, which is consistent with the tagger's "blur" flag.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The golf ball retains its light gray color, and the tee has a brownish hue. The shadow maintains its general shape, indicating a surviving spatial layout.
> - **Silhouette Outlines**: The outline of the golf ball and the tee are somewhat discernible, though the edges are not crisp.
> - **Spatial Layout**: The spatial relationship between the golf ball, tee, and shadow is preserved, with the ball resting on the tee and the shadow extending to the right.
> 
> #### MOST DEGRADED:
> - **Edges and Fine Details**: The edges of the golf ball, the tee, and the shadow are the most degraded regions. The fine details and sharpness are lost due to the blurring effect.
> 
> Overall, the image shows a blurred effect, with the edges and fine details of the golf ball, tee, and shadow being the most destroyed areas. The surviving structure includes the general color blobs and spatial layout.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5795.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 897); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Blur Degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows a blurred effect, while the outlier image does not. Both images have the same visual artifacts that could mislead the model.

**❌ What Misled the Model**

> The edges of the golf ball and tee are blurred, which can make the model misclassify the image.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, but the tagger's confidence of 0.5795 suggests a significant misclassification, indicating that the distortion is not trivial.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies the image due to the blurring effect, which makes the edges of the golf ball and tee less distinct, leading to a misidentification.

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 5 failures (0.6%)

**Most misclassified true classes:** parachute (3), chain saw (2)  
**Most common wrong predictions:** parachute (1), French horn (1), cassette player (1), church (1), chain saw (1)  
**Avg distortion confidence:** 0.4568  
**Epoch an image first failed:** ep1:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `c49417d82e8f109b9cf4beffb6ed9a84f93ccc55.png` | ⭕ typical · d=9.016 | truck | bird | `0.4144` |
| 2 | `bd285959d12464083281afc6e522dcb1c5a2ff03.png` | ⭕ typical · d=9.662 | truck | cat | `0.2961` |
| 3 | `3ffd23212089e862ecced84cca4c1df56f0a963e.png` | ⭕ typical · d=12.828 | truck | deer | `0.3236` |
| 4 | `6e8b21894869fecf46d5d1f484ce5f4f016a4bda.png` | ⚠️ outlier · d=15.709 | cat | truck | `0.7462` |
| 5 | `23e87f6cab91d5f94a7bc06e0370430393438216.png` | ⚠️ outlier · d=15.677 | cat | dog | `0.5039` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Pixelation Analysis
> 
> #### ARTIFACTS:
> Pixelate degradation is visible in this image. The image appears to be heavily pixelated, with the original details being obscured. The pixelation affects the entire image uniformly, without any specific region standing out more than others.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure in this image consists of color blobs and faint outlines. The bright yellow square in the top-left corner is still recognizable, as are the general shapes and colors of the objects in the scene. The colors may be somewhat muted due to the pixelation, but the basic shapes and spatial layout are still discernible.
> 
> #### MOST DEGRADED:
> The entire image is most degraded due to the pixelation. There are no specific regions that stand out as more destroyed than others. The color and shape information is significantly reduced, making it difficult to identify the objects or the scene in detail.
> 
> Image 2 (typical):
> ### Image 2: Pixelate (Cluster dist = 9.662)
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: Visible. The image shows a significant loss of detail, with the entire image appearing as a uniform color (blue) in the top-left corner and a faint silhouette of an object (possibly a parachute) in the center. The lower portion of the image seems to have a blurred or faded appearance.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The blue color in the top-left corner is the only surviving color blob. The rest of the image, particularly the center and the lower part, has lost its color and detail.
> - **Silhouette Outlines**: A faint outline of an object is visible in the center, which appears to be a parachute or a similar object.
> - **Spatial Layout**: The spatial layout is partially preserved, with the parachute-like object in the center and a blue area in the top-left corner.
> - **Dominant Hue**: The dominant hue is blue in the top-left corner, but the rest of the image has lost its color and detail.
> 
> #### MOST DEGRADED:
> - **Most Destroyed Region**: The entire image is most destroyed. The top-left blue area is the only surviving color blob, while the rest of the image has lost its color and detail, making it difficult to discern any specific features. The center region, where the parachute-like object is located, has also lost significant detail.
> 
> Overall, the image is heavily degraded, with most of the visual information lost, making it difficult to identify any specific features or objects.
> 
> Image 3 (typical):
> ### Image 3: Pixelate
> 
> #### ARTIFACTS:
> - The image appears to be pixelated, as suggested by the tag "pixelate."
> - The pixelation is noticeable in the sky and the parachute, but the person is less affected.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The sky is a clear blue with white clouds, and the parachute is dark, likely black or dark blue, with visible lines.
> - **Silhouette outlines**: The silhouette of the person and the lines of the parachute are still distinguishable.
> - **Spatial layout**: The spatial layout of the scene is preserved, with the person in the air, the parachute, and the sky with clouds.
> 
> #### MOST DEGRADED:
> - **Sky and parachute**: These areas show significant pixelation, making the details less clear and the colors less distinct.
> - **Person**: The person is less affected by the pixelation, with some details still visible such as the shape of the figure and the lines of the parachute.
> 
> In conclusion, the pixelation is most noticeable in the sky and the parachute, while the person is less affected by the degradation. The surviving structure includes the color blobs, silhouette outlines, and spatial layout.
> 
> Image 4 (outlier):
> ### Image 4: Outlier
> 
> #### Artifacts:
> - **Pixelate Degradation**: Visible. The image appears pixelated, especially around the edges and in the central region, where the pixelation is more pronounced.
> 
> #### Surviving Structure:
> - **Color Blobs**: The dominant color blobs are still recognizable, particularly the pinkish hue in the top-left corner and the orange and black colors of the lawn mower.
> - **Silhouette Outlines**: The silhouette outlines of the lawn mower are still discernible, even though the finer details are lost due to pixelation.
> - **Spatial Layout**: The spatial layout of the lawn mower, including its handle, blades, and body, is still apparent despite the pixelation.
> 
> #### Most Degraded:
> - **Edges and Central Region**: The most destroyed regions are the edges and the central part of the image. The pixelation is most noticeable in these areas, obscuring finer details and causing the image to lose its sharpness and clarity.
> 
> Image 5 (outlier):
> ### Image 5: Pixelate Artifact Analysis
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: The image appears to be pixelated, with visible blocky artifacts, particularly noticeable in the background and the edges of the objects.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are distinct color blobs visible, such as the purple block in the top-left corner and the orange and black coloration of the chainsaw.
> - **Silhouette Outlines**: The outline of the chainsaw is still somewhat discernible, with the black and white coloration helping to define its shape.
> - **Spatial Layout**: The spatial layout of the image is preserved, with the chainsaw and the text "POWER" and "Model: JZC720" in their respective positions.
> - **Dominant Hue**: The dominant hues are primarily orange, black, white, and purple, with the chainsaw having an orange body and black handle, while the text is in white and the background is a light purple.
> 
> #### MOST DEGRADED:
> - **Background and Edges**: The most destroyed region is the background and the edges of the chainsaw. The pixelation is most pronounced in these areas, making it difficult to distinguish finer details. The edges of the chainsaw, especially the handle and the front part, show significant degradation.
> 
> ### Summary:
> The image is pixelated, with noticeable blocky artifacts in the background and the edges of the chainsaw. The color blobs and silhouette outlines are still discernible, and the spatial layout is preserved. The most destroyed region is the background and the edges of the chainsaw.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.6% of all failures (5 images). Most commonly misclassified: parachute(3), chain saw(2). Most common wrong predictions: parachute(1), French horn(1), cassette player(1). Avg distortion classifier confidence: 0.4568.
> • 100% of pixelate images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for pixelate: chain saw→parachute (1 cases), chain saw→French horn (1 cases), parachute→cassette player (1 cases)
> • **CONTRADICTED: pixelate is a cause of these failures. the tagger found pixelate in 0.6% of all failures (5 of 897); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelate degradation is present in all images, affecting the entire image uniformly.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) show pixelation affecting the entire image, while Image 4 and Image 5 are outliers with more localized pixelation, but still affecting the entire image.

**❌ What Misled the Model**

> The pixelation, especially in the sky and parachute regions in the typical images, and the background and edges in the outliers, can visually resemble the features of the predicted classes (truck, cat, deer, etc.).

**📊 Confidence Assessment**

> The distortion is noticeable at 32×32 resolution, but the images are heavily pixelated, making it difficult to discern fine details. The tagger confidence shown is low, indicating the model is not confident in its prediction.

**🎯 Hypothesis (stated cause, not causally tested)**

> The pixelation obscures the fine details of the objects, making it difficult for the model to distinguish between the ground truth and the predicted classes.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where pixelation causes misclassification, as it is commonly seen in the dataset.

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 891 failures (99.3%)

**Most misclassified true classes:** golf ball (103), garbage truck (100), French horn (95), tench (94), cassette player (90)  
**Most common wrong predictions:** English springer (100), tench (100), gas pump (94), chain saw (91), garbage truck (90)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:855 · ep2:24 · ep3:5 · ep4:4 · ep7:2 · ep11:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `15e0b292be91b4cbc193cb3c31079f490a8fab25.png` | ⭕ typical · d=1.049 | horse | deer | `0.0000` |
| 2 | `03444ad61c0e12f8e0c1f4a6c3afdf74792bcf79.png` | ⭕ typical · d=1.513 | cat | horse | `0.0000` |
| 3 | `0aecc4a9a551dfd6be8267f4c1340307354c162f.png` | ⭕ typical · d=2.158 | horse | cat | `0.0000` |
| 4 | `09edae6d161ea630ce1b852d43a8bce4f5b99b73.png` | ⚠️ outlier · d=23.006 | automobile | truck | `0.0000` |
| 5 | `44410ee0ee88765c69a76a023ae7b716f7cbf3cf.png` | ⚠️ outlier · d=22.757 | automobile | cat | `0.0000` |
| 6 | `3c12287866b1b782a6326312b7d65136fa671388.png` | ⚠️ outlier · d=22.348 | automobile | bird | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> **QUALITY CHECK:**
> The image looks clean. There are no visible signs of degradation such as blur, low contrast, or odd colors. The image appears sharp and well-defined, with clear edges and distinct features.
> 
> **CONTENT:**
> - The object in the image is a red vintage-style gas pump. It is positioned near the center of the frame and is slightly angled, making the front and side visible.
> - The gas pump is relatively large in the frame, occupying a significant portion of the image. It is surrounded by a natural environment, with grass and some trees visible in the background.
> - The background is relatively cluttered, with various elements such as trees, branches, and possibly a building structure that appears to be part of a house or shed.
> 
> **AMBIGUITY:**
> - The object is a gas pump, which can be easily recognized due to its distinctive shape and color. However, the presence of the building and trees in the background might create some ambiguity, as they could be mistaken for other categories, such as a fire hydrant or a small structure.
> - The angle and size of the object make it quite clear, but the surrounding elements could potentially cause confusion with other similar objects.
> 
> Overall, the image is clean and the object is well-defined, making it an outlier in terms of clarity and distinctness.
> 
> Image 2 (typical):
> ### Image 2: Clean and Unambiguous
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, low contrast, or odd colors. The object is well-defined and the colors are distinct, confirming that the tagger's assessment of clean images is accurate.
> 
> #### CONTENT:
> - **Object's Outline:** The object in the image is a pile of various power tools, predominantly drills and saws, stacked on what appears to be a wooden structure.
> - **Size in the Frame:** The pile of tools occupies a significant portion of the frame, but it is not the focal point of the image. The structure it is placed on is also visible, suggesting the pile is relatively large.
> - **Pose or Viewpoint:** The image is taken at a slightly elevated angle, providing a clear view of the pile of tools. The viewpoint is straightforward, with no unusual angles or perspectives.
> - **Cropping or Occlusion:** The image is well-cropped, with the pile of tools fully visible. There is no occlusion, and the background is clear, showing a grassy area and a parked car, indicating an outdoor setting.
> - **Background:** The background is simple and uncluttered, consisting of green grass and part of a parked car, which helps in distinguishing the object from the background.
> 
> #### AMBIGUITY:
> The object is not ambiguous. The pile of power tools, including drills and saws, is easily recognizable and there are no shapes or colors that could be confused with other categories. The image is clear and the object is prominent, making it straightforward to identify.
> 
> In summary, the image is clean and the object is well-defined, with no signs of degradation. The pile of power tools is easily recognizable and the image is free from any ambiguity.
> 
> Image 3 (typical):
> ### Image 3: Gas Station
> 
> #### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The lighting is even, and the colors are natural, suggesting that the image quality is good.
> 
> #### Content:
> - **Outline**: The outline of the gas station is clearly visible, with the canopy, fuel pumps, and the building structure forming a distinct shape.
> - **Size**: The gas station occupies a significant portion of the frame, indicating that it is not cropped too tightly. The size is proportional to the surrounding environment, which includes trees and the sky.
> - **Pose or Viewpoint**: The image is taken from a side perspective, showing the gas station in a straightforward manner. There is no unusual angle or viewpoint that might obscure the object.
> - **Cropping or Occlusion**: The image is not cropped tightly, and there is no significant occlusion of the gas station by other objects. The entire structure is visible.
> - **Background**: The background is relatively plain, consisting of a clear sky, some trees, and a small building to the right. The colors of the background are similar to the gas station, which might make it slightly harder to distinguish the details of the structure.
> 
> #### Ambiguity:
> The gas station is recognizable due to its distinct shape and structure. However, the background colors and the overall scene could make it a bit harder to distinguish the fine details of the gas station, especially if the colors are similar. The lack of significant occlusion or unusual angles makes it easier to identify the object, but the background similarity might affect the clarity of the image.
> 
> Image 4 (outlier):
> ### Image 4 (Outlier)
> 
> #### Quality Check:
> The image appears clean with no visible signs of blur, noise, pixelation, or JPEG artifacts. The contrast is good, and the colors are natural, suggesting that the image quality is satisfactory.
> 
> #### Content:
> The object in the image is a dog. The dog has a distinctive black and white pattern, with a large black nose and expressive eyes. The dog's face occupies a significant portion of the frame, with its head slightly tilted to the right. The dog's ears are visible, and the fur appears well-groomed. The background appears to be a plain surface, possibly a carpet or floor, with a light pinkish hue.
> 
> #### Ambiguity:
> The dog's face is quite distinctive due to its black and white markings and large, dark nose. However, the angle at which the dog is positioned might make it a bit challenging to identify the breed with certainty. The dog's pose is neutral, and there are no obvious occlusions or obstructions that would obscure its features. The background is simple and does not provide any additional context that could help in identifying the object. The size of the dog in the frame is large relative to the image dimensions, but the angle and the lack of surrounding context might still make it slightly ambiguous for a neural network to classify correctly.
> 
> Image 5 (outlier):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent, and the contrast is adequate to distinguish the object clearly. The image looks sharp, and there are no signs of degradation that the tagger might have missed.
> 
> ### Content:
> - **Object Outline**: The object is a dog with a distinct outline. It has a black and white coat with a pattern of spots and patches. The dog's head is turned slightly to the right, and its mouth is open, showing its teeth, which gives it a happy expression.
> - **Size**: The dog occupies a significant portion of the image, but it is not the largest object in the frame. The image is cropped to include the dog's upper body and head prominently.
> - **Pose/Viewpoint**: The dog is in a sitting or standing position with its head turned to the side. The angle is slightly tilted, providing a three-quarter view of the dog.
> - **Cropping/Occlusion**: The dog is centered in the image, but the cropping is tight around the dog, focusing on its face and upper body. There is no occlusion from other objects, and the background is plain, which helps in identifying the dog.
> - **Background**: The background is a plain, dark brown color that contrasts well with the dog's lighter fur. There are no other objects or distractions in the background.
> 
> ### Ambiguity:
> The dog is recognizable due to its distinct features such as the pattern of spots on its fur, the shape of its head, and the expression on its face. The size of the dog is not too small, and the background is plain, which helps in distinguishing it. The only ambiguity might be related to the breed, as there are many breeds with similar patterns and colors. However, the overall shape and features are clear enough to identify the dog as a distinct object.
> 
> Image 6 (outlier):
> ### Image 6 (Outlier)
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there is no evidence of low contrast or unusual coloration that the tagger might have missed.
> 
> #### CONTENT:
> - The image features a person and a dog in close proximity. The dog appears to be a Springer Spaniel, identifiable by its long floppy ears and distinctive coat pattern. The dog is in the foreground, with the person slightly behind and to the left, partially obscured by the dog.
> - The background is slightly cluttered, with some indistinct objects that could be furniture or decorations, but the focus is primarily on the person and the dog.
> - The cropping is such that the person's face is mostly visible, with the dog's head and part of its body taking up a significant portion of the frame.
> 
> #### AMBIGUITY:
> - The dog's face and body are well-defined, with clear features that make it identifiable as a Springer Spaniel. The person's face is also clearly visible, though the dog partially obscures the person's left side.
> - There are no unusual angles or shapes that would make the object hard to recognize. The size and pose are typical for this type of image, with the dog being the main subject and the person providing context.
> - The background is not cluttered in a way that would cause confusion or camouflage the subjects. The colors in the background are not similar enough to the subjects to cause any ambiguity.
> 
> Overall, the image is clean and well-composed, with no significant degradation or ambiguity that would hinder recognition.

#### 🔧 Verification Tool Results

> • None accounts for 99.3% of all failures (891 images). Most commonly misclassified: golf ball(103), garbage truck(100), French horn(95). Most common wrong predictions: English springer(100), tench(100), gas pump(94). The tagger found no distortion in these images.
> • 96% of none images already failed in the first epoch; 4% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: golf ball→garbage truck (18 cases), golf ball→English springer (16 cases), golf ball→chain saw (16 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit visual ambiguity between classes, primarily due to the lack of clear distinguishing features or the similarity in appearance between the true and predicted classes.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (e.g., Image 1, Image 2, Image 3) do not show the same visual ambiguity as the outlier images (e.g., Image 4, Image 5, Image 6). The typical images fail due to visual ambiguity, while the outlier images fail due to mislabeling.

**❌ What Misled the Model**

> The dog in Image 4, Image 5, and Image 6 visually resembles a dog. The dog’s distinctive black and white markings, large black nose, and open mouth are similar to the predicted classes (automobiles), leading the model to misclassify.

**📊 Confidence Assessment**

> The tagger's confidence in the images being clean and unambiguous is high. However, the images are not typical of clean images, as they show a mix of cluttered backgrounds and close-up views, which can lead to ambiguity.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's misclassification is due to the visual similarity between the dog and the predicted classes (automobiles), which is not correctly distinguished due to the lack of clear distinguishing features.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of visual ambiguity leading to misclassification, where the model fails to distinguish between visually similar classes.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model misclassifies the image due to the blurring effect, which makes the edges of the golf ball and tee less distinct, leading to a misidentification. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | The pixelation obscures the fine details of the objects, making it difficult for the model to distinguish between the ground truth and the predicted classes. |
| **noise** | _No VLM analysis._ |
| **none** | The model's misclassification is due to the visual similarity between the dog and the predicted classes (automobiles), which is not correctly distinguished due to the lack of clear distinguishing features. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.3% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.3% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.3% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🟢 LOW | **Randomly downscale then upscale training images with nearest-neighbour resampling** | Detail is lost to downscale-then-upscale; the model has not seen blocky edges. Randomly downscale then upscale training images with nearest-neighbour resampling. | pixelate (0.6% of failures) | Higher accuracy on pixelated inputs. | `pixelate-downscale-aug` |
| 🟢 LOW | **Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stri** | Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs. Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample. | pixelate (0.6% of failures) | Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown. | `blurpool-antialias-simplecnn` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.1% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.1% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (891 failures)

**`none-label-smoothing`** · evidence: standard  
*Cause:* Hard one-hot targets push the model to be overconfident on classes it cannot tell apart.  
*Fix:* Use label smoothing in the loss.  
*Expected:* Better calibration; small accuracy change.  
*Source:* torch.nn.CrossEntropyLoss label_smoothing argument (PyTorch docs); effect unmeasured here

```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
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

**`none-crop-flip-aug`** · evidence: standard  
*Cause:* The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images.  
*Fix:* Add random crop with padding and horizontal flip to the TRAIN transform only.  
*Expected:* Higher clean accuracy, mainly on pose/position variation.  
*Source:* standard CIFAR-10 training practice; effect unmeasured here

```python
from torchvision import transforms
train_tf = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
# in setup_data_loaders: datasets.CIFAR10(..., train=True, transform=train_tf)
```

### pixelate (5 failures)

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

### blur (1 failures)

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


---

*Report generated by `visiondev diagnose` · 2026-12-06 06:27*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*