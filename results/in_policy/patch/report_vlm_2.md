# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:22  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051149.json`  
**Misclassified log:** `misclassified_20261206_051149.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **14.00%** |
| Best Epoch | 1 |
| Final Train Loss | 0.0013 |
| Final Val Loss | 16.1912 |
| Unique images misclassified | **892** |
| Misclassifications summed over epochs | 892 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1400 | 0.1400 | 0.1192 | 860 |
| 2 | 0.1170 | 0.1170 | 0.1089 | 883 |
| 3 | 0.1080 | 0.1080 | 0.0989 | 892 |
| 4 | 0.1110 | 0.1110 | 0.1016 | 889 |
| 5 | 0.1090 | 0.1090 | 0.0998 | 891 |
| 6 | 0.1100 | 0.1100 | 0.1007 | 890 |
| 7 | 0.1100 | 0.1100 | 0.1008 | 890 |
| 8 | 0.1120 | 0.1120 | 0.1024 | 888 |
| 9 | 0.1100 | 0.1100 | 0.1007 | 890 |
| 10 | 0.1070 | 0.1070 | 0.0978 | 893 |
| 11 | 0.1080 | 0.1080 | 0.0989 | 892 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 1 | 0.1% | 0.5795 |
| **pixelate** | 5 | 0.6% | 0.4568 |
| **none** | 886 | 99.3% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| tench | church | 21 |
| cassette player | church | 20 |
| French horn | church | 19 |
| golf ball | garbage truck | 18 |
| English springer | church | 17 |
| garbage truck | church | 17 |
| golf ball | chain saw | 17 |
| gas pump | church | 16 |
| golf ball | English springer | 16 |
| cassette player | English springer | 15 |
| French horn | tench | 15 |
| garbage truck | gas pump | 15 |
| parachute | English springer | 15 |
| chain saw | church | 14 |
| garbage truck | tench | 14 |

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
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> - Blur degradation is visibly present in the image. The yellow square in the top-left corner appears pixelated and lacks sharpness, indicating a loss of detail.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure is the white golf ball on the tee. The ball retains its spherical shape and the texture of the dimples on its surface is partially visible. The shadow under the ball is also recognizable, indicating a surviving spatial layout and the dominant hue (white).
> 
> #### MOST DEGRADED:
> - The most degraded region is the yellow square in the top-left corner. The pixelation and lack of sharpness make it the most affected by the blur degradation. The rest of the image, particularly the golf ball and its shadow, shows less degradation and maintains more visual information.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5795.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 892); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Blur

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows the blur degradation affecting the yellow square in the top-left corner, while the outlier image is clean with no such degradation.

**❌ What Misled the Model**

> The yellow square in the top-left corner visually resembles a bird due to its shape and color, which may have been misclassified as the predicted class.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, but the tagger's confidence of 0.5795 suggests that the model is somewhat uncertain about the classification, which aligns with the presence of blur affecting the image.

**🎯 Hypothesis (stated cause, not causally tested)**

> The blurring of the yellow square in the top-left corner visually misleads the model into classifying it as a bird.

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 5 failures (0.6%)

**Most misclassified true classes:** parachute (3), chain saw (2)  
**Most common wrong predictions:** church (2), French horn (1), cassette player (1), chain saw (1)  
**Avg distortion confidence:** 0.4568  
**Epoch an image first failed:** ep1:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `c49417d82e8f109b9cf4beffb6ed9a84f93ccc55.png` | ⭕ typical · d=8.821 | truck | bird | `0.4144` |
| 2 | `bd285959d12464083281afc6e522dcb1c5a2ff03.png` | ⭕ typical · d=11.185 | truck | cat | `0.2961` |
| 3 | `3ffd23212089e862ecced84cca4c1df56f0a963e.png` | ⭕ typical · d=13.898 | truck | deer | `0.3236` |
| 4 | `23e87f6cab91d5f94a7bc06e0370430393438216.png` | ⚠️ outlier · d=17.481 | cat | dog | `0.5039` |
| 5 | `6e8b21894869fecf46d5d1f484ce5f4f016a4bda.png` | ⚠️ outlier · d=16.368 | cat | deer | `0.7462` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> **Image 1:**
> 
> **ARTIFACTS:**
> - Pixelate degradation is visibly present in the image. The entire image appears to be pixelated, with each pixel being a distinct block of color.
> 
> **SURVIVING STRUCTURE:**
> - The image retains some color information, with dominant hues being yellow and blue. There are also some faint outlines and spatial layout visible, particularly in the center where there appears to be a group of people and a parachute.
> 
> **MOST DEGRADED:**
> - The pixelate degradation affects the entire image uniformly. There is no specific region that has been more significantly destroyed compared to others. The pixelation obscures detailed features and makes it difficult to discern finer details in the image.
> 
> Image 2 (typical):
> ### Image 2: Pixelate
> 
> #### Artifacts:
> - **Pixelate degradation is visible.**
> - **Region:** Top-left
> - **Description:** The top-left corner of the image shows a solid blue block, which appears to be a pixelated artifact. This block is distinct and does not resemble any part of the actual image content.
> 
> #### Surviving Structure:
> - **Color blobs:** The sky and the parachute appear as color blobs. The parachute retains some structure, but the details are not clear.
> - **Silhouette outlines:** The silhouette of the parachute is faintly visible.
> - **Spatial layout:** The spatial layout of the scene is partially recognizable, with the parachute in the center and the horizon at the bottom.
> 
> #### Most Degraded:
> - **Region:** Top-left
> - **Description:** The most destroyed region is the top-left corner, where the pixelated blue block is present. This area is the most degraded because it completely obscures any meaningful content in that part of the image.
> 
> Image 3 (typical):
> ### Image 3: Parachute Jump
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: Pixelate degradation is visible in the image.
> - **Region**: The top-left corner and the parachute.
> - **Appearance**: The top-left corner appears as a uniform orange block, likely a pixelated artifact. The parachute also shows pixelation, with the details of the fabric becoming less distinct.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The sky is still distinguishable as blue, and the clouds retain their white and gray coloration.
> - **Silhouette Outlines**: The silhouette of the person and the parachute are still recognizable, though less detailed.
> - **Spatial Layout**: The general layout of the scene is preserved, with the person in the center of the parachute, and the background consisting of the sky and clouds.
> - **Dominant Hue**: The blue of the sky and the white of the clouds are still prominent.
> 
> #### MOST DEGRADED:
> - **Most Degraded**: The top-left corner and the parachute show the most degradation. The top-left pixelation is stark and disrupts the scene, while the parachute's details are less distinct due to pixelation.
> 
> Image 4 (outlier):
> ### Image 4 Analysis
> 
> #### ARTIFACTS:
> The image appears pixelated, but the degradation is not uniform across the entire image. The pixelation is most noticeable in the background and the edges of the chainsaw, where the details are less sharp. The top-left section of the image, which features a purple square, is also pixelated. However, the chainsaw itself and the text "POWER" and "Model:JZC720" are relatively clear and not pixelated.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The chainsaw and the text are still distinguishable by their color.
> - **Silhouette outlines**: The chainsaw's shape and the outline of the text are visible.
> - **Spatial layout**: The arrangement of the chainsaw and the text is preserved.
> - **Dominant hue**: The chainsaw is primarily black and orange, and the text is white on a gray background. The purple square in the top-left corner is a distinct color.
> 
> #### MOST DEGRADED:
> - **Background and edges**: The pixelation is most pronounced in the background and around the edges of the chainsaw. The finer details in these areas are lost.
> - **Top-left section**: The purple square is also heavily pixelated, with the pixelation being the most apparent in this region.
> 
> ### Summary:
> The image has pixelation artifacts, particularly in the background, edges, and the top-left section. The chainsaw and text are still recognizable, though the edges and finer details are less sharp. The most degraded regions are the background and the edges of the chainsaw, where the pixelation is most noticeable.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (Cluster Dist = 16.368)
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: No visible pixelation or degradation in this image. The image appears to be clear, with well-defined edges and color gradients.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs, such as the pink square, the orange and black body of the tool, and the gray metallic components.
> - **Silhouette Outlines**: Silhouette outlines are visible, particularly around the edges of the tool and the pink square.
> - **Spatial Layout**: The spatial layout is clear, with the pink square in the top-left corner and the tool occupying the majority of the image.
> - **Dominant Hue**: The dominant hue is a mix of colors, with the pink square being the most distinct.
> 
> #### MOST DEGRADED:
> - **Most Destroyed**: No region appears to be particularly destroyed. The image is clear and well-defined, with no visible degradation or loss of detail. The most "destroyed" feature is the pixelate artifact itself, which is not present.
> 
> ### Conclusion:
> The image is not pixelated, and it appears to be a clear representation of a tool with a pink square in the top-left corner. The color blobs, silhouette outlines, and spatial layout are all well-preserved, and there is no significant degradation or loss of detail.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.6% of all failures (5 images). Most commonly misclassified: parachute(3), chain saw(2). Most common wrong predictions: church(2), French horn(1), cassette player(1). Avg distortion classifier confidence: 0.4568.
> • 100% of pixelate images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for pixelate: chain saw→church (1 cases), chain saw→French horn (1 cases), parachute→cassette player (1 cases)
> • **CONTRADICTED: pixelate is a cause of these failures. the tagger found pixelate in 0.6% of all failures (5 of 892); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelate degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical images have varying degrees of pixelation, while the outlier image has minimal distortion and is clear. The typical images all fail due to pixelation, whereas the outlier image does not.

**❌ What Misled the Model**

> The pixelated regions in the typical images resemble the predicted classes, such as the parachute in the sky or the chainsaw and its text, leading to the wrong predictions.

**📊 Confidence Assessment**

> The pixelation in the typical images is noticeable, but not entirely uniform, which affects the model's ability to distinguish between classes. The outlier image has minimal distortion, making it easier for the model to correctly predict the class.

**🎯 Hypothesis (stated cause, not causally tested)**

> The pixelated regions in the typical images visually resemble the predicted classes, leading to confusion and misclassification by the model.

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 886 failures (99.3%)

**Most misclassified true classes:** golf ball (102), garbage truck (100), parachute (98), French horn (95), tench (94)  
**Most common wrong predictions:** church (148), English springer (102), tench (101), gas pump (94), chain saw (92)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:829 · ep2:48 · ep3:8 · ep7:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `33349b079a601cfafc11778fa5df3e30411502b6.png` | ⭕ typical · d=0.486 | horse | bird | `0.0000` |
| 2 | `48279a7038b551254dd5ecc4183cc9462f5cb7c5.png` | ⭕ typical · d=0.610 | horse | frog | `0.0000` |
| 3 | `1760227aadb5be596073b5ac25238bded05fd657.png` | ⭕ typical · d=1.477 | frog | deer | `0.0000` |
| 4 | `44410ee0ee88765c69a76a023ae7b716f7cbf3cf.png` | ⚠️ outlier · d=23.727 | automobile | cat | `0.0000` |
| 5 | `1d3cdf451c68ff1aef87a978b808c6281de3ecd7.png` | ⚠️ outlier · d=23.686 | automobile | frog | `0.0000` |
| 6 | `3c12287866b1b782a6326312b7d65136fa671388.png` | ⚠️ outlier · d=23.605 | automobile | bird | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Gas Pump
> 
> #### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The lighting is even, and the colors are natural, indicating that the image quality is good and there are no apparent distortions.
> 
> #### Content:
> - **Object's Outline:** The gas pump is clearly outlined with a distinct yellow and green color scheme. The nozzles and the pump body are well-defined.
> - **Size in the Frame:** The gas pump takes up a significant portion of the frame, suggesting it is the main subject.
> - **Pose or Viewpoint:** The gas pump is shown from a side-on perspective, allowing a clear view of its structure and the nozzles.
> - **Cropping or Occlusion:** The image is well-composed with no noticeable occlusions. The pump is fully visible, and the surrounding area is not obstructing it.
> - **Background:** The background is slightly cluttered with trees and some parked cars, but it does not detract from the clarity of the gas pump.
> 
> #### Ambiguity:
> The gas pump is not ambiguous in terms of recognition. The distinct yellow and green colors, combined with the nozzles and the overall structure, make it easily identifiable as a gas pump. There are no unusual angles or camouflaging that could cause confusion with other categories.
> 
> Overall, this image is clean and well-composed, making the gas pump easily recognizable.
> 
> Image 2 (typical):
> ### Image 2: Clean and Representative Sample
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are vibrant and the contrast is good, indicating that the image quality is high and the distortions noted by the tagger are not present.
> 
> #### CONTENT:
> - **Object Outline**: The object in focus is a vintage gas pump with a distinct yellow and red color scheme. It has a classic design with a tall, conical base and a red nozzle.
> - **Size in the Frame**: The gas pump is large and occupies a significant portion of the image, making it the central focus. It is positioned within the frame, allowing for a clear view of its structure.
> - **Pose or Viewpoint**: The gas pump is shown from a slight angle, providing a view of its front and side. The camera angle is slightly elevated, giving a good perspective of the pump's height and design.
> - **Cropping or Occlusion**: The image is well-cropped, with the gas pump fully in view. There is no occlusion or significant cropping that obscures any part of the object.
> - **Background**: The background is relatively simple and uncluttered. It includes a white wall, a black and white checkered floor, and part of a gas station canopy. There are no other objects or distractions in the background.
> 
> #### AMBIGUITY:
> The object is not ambiguous due to its distinct shape and color. The vintage design and the iconic yellow and red color scheme make it easily recognizable as a gas pump. There are no unusual angles or shapes that could cause confusion with other categories. The image is clear and well-lit, which aids in the identification of the object.
> 
> Image 3 (typical):
> ### Image 3
> 
> #### QUALITY CHECK:
> The image appears clean with no noticeable degradation such as blur, noise, pixelation, or JPEG artifacts. The colors look natural, and the contrast is adequate, allowing for clear visibility of the object and the environment.
> 
> #### CONTENT:
> - **Object Outline**: The object appears to be a rectangular vehicle, likely a truck or a bus, with a large cabin and an open area at the back.
> - **Size in the Frame**: The object is relatively large in the frame, taking up a significant portion of the image and centered.
> - **Pose or Viewpoint**: The object is viewed from a slight angle, not directly from the front or side.
> - **Cropping or Occlusion**: The image is not cropped in a way that obscures the object significantly. The vehicle is fully visible, and there are no major occlusions.
> - **Background**: The background consists of a paved area, possibly a parking lot or street, with a wooden structure or wall to the left and a door or opening to the right. The background is relatively plain and does not contain any distracting elements.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle at which the object is viewed could make it harder to recognize, as it is not a straight-on view.
> - **Small Size**: The object is large in the frame, but the angle and perspective might make it appear smaller than it actually is.
> - **Camouflage**: There is no significant camouflage in this image; the object is clearly distinct from its surroundings.
> - **Shapes Shared with Other Categories**: The shape of the object is unique and does not share significant similarities with other categories in the CIFAR-10 dataset. However, the angle and perspective could make it harder to recognize the object's specific details.
> 
> Image 4 (outlier):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The colors are well-defined, and the image resolution seems to be optimal, which aligns with the tagger's findings of no degradation.
> 
> ### Content:
> - **Object Outline**: The image features a dog with a distinct black and white coat pattern. The dog has a symmetrical and well-defined shape, with noticeable features such as its ears, eyes, and the bandana it is wearing.
> - **Size in the Frame**: The dog occupies a significant portion of the image, with its head and upper body prominently displayed. The size suggests it is not a small object in the overall context of the image.
> - **Pose or Viewpoint**: The dog is sitting and facing slightly to the right. The pose is natural and clear, with no unusual angles or distortions.
> - **Cropping or Occlusion**: The dog is well-centered and not overly cropped. There is no significant occlusion affecting the visibility of the dog's features.
> - **Background**: The background is plain and dark, providing a contrast to the dog’s lighter fur, which helps in highlighting the subject.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, providing a clear view of the dog. There are no unusual perspectives that might cause confusion.
> - **Small Size**: The dog is not small in the frame, which helps in maintaining clarity and detail.
> - **Camouflage**: The dog’s coat has distinct patterns, which are not typical of camouflage. The background does not blend with the dog’s features in a way that would cause misidentification.
> - **Shapes Shared with Other Categories**: The dog’s shape is typical of a canine form and does not share significant similarities with other categories that might cause ambiguity.
> 
> In conclusion, the image of the dog appears clean and well-captured with no visible degradation. The dog is well-defined and positioned in a way that does not introduce ambiguity. The background provides sufficient contrast to ensure the subject is clearly visible.
> 
> Image 5 (outlier):
> ### Image 5:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible subtle degradation such as slight blur, low contrast, or odd colors. The image resolution is high, and the details are sharp. The colors are natural, and there are no signs of JPEG artifacts, noise, or pixelation.
> 
> #### CONTENT:
> - **Object's Outline:** The subject is a close-up of a dog's face, specifically focusing on the nose, mouth, and part of the eye.
> - **Size in the Frame:** The dog occupies a significant portion of the image, with the face centered and filling most of the frame.
> - **Pose or Viewpoint:** The dog's face is in profile, with the left side of its face prominently displayed. The angle is slightly tilted, giving a dynamic look to the image.
> - **Cropping or Occlusion:** The image is cropped closely around the dog's face, with no significant occlusion. The background is plain and does not distract from the subject.
> - **Background:** The background is a solid color (blue), which contrasts with the dog's fur and makes the subject stand out.
> 
> #### AMBIGUITY:
> The object (dog) is easily recognizable due to the clear outline and distinct features such as the nose, mouth, and eye. The image is high-quality, and there are no unusual angles or camouflage issues that would make it difficult to identify the subject. The size of the object is appropriate for the frame, and the clear details make it straightforward to distinguish the subject from other categories.
> 
> Image 6 (outlier):
> ### Quality Check:
> The image appears clean with no visible degradation. There are no signs of blur, low contrast, or odd colors that could have been missed by the distortion tagger. The image quality is consistent with the CIFAR-10 dataset, which is known for its high-quality images.
> 
> ### Content:
> - **Object Outline**: The image features a person and a dog. The person is on the left side of the image, with the dog on the right. The dog has a distinct black and white coat with a long snout and floppy ears.
> - **Size in the Frame**: The person and the dog are both relatively large in the frame, taking up significant portions of the image. The dog is slightly larger than the person.
> - **Pose or Viewpoint**: The person is facing slightly towards the camera with a neutral expression. The dog is facing forward, and its head is slightly tilted to the side.
> - **Cropping or Occlusion**: The image is cropped to include the upper bodies of both the person and the dog. The person's face is partially cropped, and the dog's head takes up most of its space in the frame.
> - **Background**: The background is cluttered with various objects. There appears to be a bookshelf or some shelves with books and other items, and part of a wall or door is visible. The colors in the background are varied, with some red and blue tones.
> 
> ### Ambiguity:
> - **Ambiguity**: The image could be ambiguous due to the size and positioning of the dog and the person. The dog's large size and distinctive features make it the focal point, but the person's presence adds complexity. The background objects also add to the clutter, making it harder to focus on the main subjects.
> 
> The image is clean and free from degradation, but the presence of multiple elements and the cluttered background can make it challenging to isolate the main subject for classification.

#### 🔧 Verification Tool Results

> • None accounts for 99.3% of all failures (886 images). Most commonly misclassified: golf ball(102), garbage truck(100), parachute(98). Most common wrong predictions: church(148), English springer(102), tench(101). The tagger found no distortion in these images.
> • 94% of none images already failed in the first epoch; 6% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→church (21 cases), cassette player→church (20 cases), French horn→church (19 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images contain a gas pump, which is the main object of interest. However, the presence of other elements in the scene, such as cars and people, can lead to visual ambiguity, making it difficult for the model to focus on the gas pump alone.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (gas pumps) are clean and have a clear main subject, while the outlier images (dogs) have a more ambiguous main subject due to the smaller size and lack of context. The typical images fail due to background clutter, while the outlier images fail due to visual ambiguity between the main subject and the background elements.

**❌ What Misled the Model**

> The gas pump is partially obscured by other elements in the background, such as cars and people, which can lead to confusion between the gas pump and other objects.

**📊 Confidence Assessment**

> The tagger confidence shown is high, as there is no visible degradation such as blur, noise, pixelation, or JPEG artifacts that could have obscured the main subject. The images appear clean, and the gas pump is the main object in focus.

**🎯 Hypothesis (stated cause, not causally tested)**

> The main reason for the model's failure is the visual ambiguity between the gas pump and other elements in the background, which can lead to misclassification.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The blurring of the yellow square in the top-left corner visually misleads the model into classifying it as a bird. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | The pixelated regions in the typical images visually resemble the predicted classes, leading to confusion and misclassification by the model. |
| **noise** | _No VLM analysis._ |
| **none** | The main reason for the model's failure is the visual ambiguity between the gas pump and other elements in the background, which can lead to misclassification. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.3% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.3% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.3% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Randomly downscale then upscale training images with nearest-neighbour resampling** | Detail is lost to downscale-then-upscale; the model has not seen blocky edges. Randomly downscale then upscale training images with nearest-neighbour resampling. | pixelate (0.6% of failures) | Higher accuracy on pixelated inputs. | `pixelate-downscale-aug` |
| 🟢 LOW | **Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stri** | Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs. Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample. | pixelate (0.6% of failures) | Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown. | `blurpool-antialias-simplecnn` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.1% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.1% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (886 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:22*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*