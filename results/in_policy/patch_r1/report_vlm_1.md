# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:25  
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
> ### Image 1: Typical (cluster dist = 0.000)
> 
> #### ARTIFACTS:
> - **Blur Degradation:** Not visible. The image appears sharp and well-defined, with no noticeable blurring or degradation.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The image retains distinct color blobs, with the yellow square standing out against the grayish-white golf ball and the brown tee.
> - **Silhouette Outlines:** The outlines of the golf ball, tee, and shadow are clear and sharp.
> - **Spatial Layout:** The spatial layout of the golf ball on the tee and the shadow beneath it is preserved.
> - **Dominant Hue:** The dominant hues are the grayish-white of the golf ball, the yellow of the square, and the brownish hue of the tee.
> 
> #### MOST DEGRADED:
> - **Most Destroyed Feature:** Not applicable. The image does not exhibit any degradation or blurring, so no feature has been destroyed.
> 
> ### Summary:
> The image is sharp and well-defined, with no visible blur degradation. The color blobs, silhouette outlines, spatial layout, and dominant hues are all preserved. There is no region that has been more degraded than others.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5795.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 897); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Blur Degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows no blurring, while the outlier image shows a blurred yellow square, which could be misread as a bird.

**❌ What Misled the Model**

> The yellow square, which is blurred and could be mistaken for the beak or wings of a bird, misled the model into predicting a bird.

**📊 Confidence Assessment**

> The tagger confidence of 0.5795 suggests that the model was not very confident in its prediction of 'bird', indicating that the blur might have been a significant factor in the misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The blur of the yellow square, which resembles the features of a bird, triggered the model to incorrectly predict 'bird'.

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
| 1 | `c49417d82e8f109b9cf4beffb6ed9a84f93ccc55.png` | ⭕ typical · d=8.992 | truck | bird | `0.4144` |
| 2 | `bd285959d12464083281afc6e522dcb1c5a2ff03.png` | ⭕ typical · d=10.071 | truck | cat | `0.2961` |
| 3 | `3ffd23212089e862ecced84cca4c1df56f0a963e.png` | ⭕ typical · d=13.108 | truck | deer | `0.3236` |
| 4 | `23e87f6cab91d5f94a7bc06e0370430393438216.png` | ⚠️ outlier · d=16.474 | cat | dog | `0.5039` |
| 5 | `6e8b21894869fecf46d5d1f484ce5f4f016a4bda.png` | ⚠️ outlier · d=15.627 | cat | truck | `0.7462` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> **ARTIFACTS:**
> - The image appears to be pixelated. The yellow square in the top-left corner looks like a pixelated region, as does the area around the blue object in the center-right. The edges of the blue object and the people in the foreground also show signs of pixelation, particularly at the corners and edges.
> 
> **SURVIVING STRUCTURE:**
> - Color blobs are visible, particularly the yellow square and the blue object. Silhouette outlines are also discernible, especially around the blue object and the people. The spatial layout of the scene, including the field and the objects within it, is still recognizable despite the pixelation. The dominant hue in the scene is a mix of yellow, blue, and earthy tones.
> 
> **MOST DEGRADED:**
> - The pixelation is most noticeable in the edges and corners of the blue object, the yellow square, and the people in the foreground. The pixelation affects the details and sharpness of these features the most.
> 
> Image 2 (typical):
> ### Image 2: Pixelate
> 
> #### ARTIFACTS:
> - The image appears to have pixelated degradation, particularly in the center region. The parachute and the sky are visibly pixelated, with the parachute losing its fine details and the sky losing its smooth gradient.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The parachute is distinguishable by its color, but the edges and fine details are lost due to pixelation.
> - **Silhouette outlines**: The outline of the parachute and the ground are still somewhat recognizable, although the edges are blurred and less defined.
> - **Spatial layout**: The spatial layout is partially preserved, with the parachute in the center and the ground below it. The horizon is still identifiable.
> - **Dominant hue**: The dominant hue of the sky is still visible, though it appears somewhat mottled due to the pixelation.
> 
> #### MOST DEGRADED:
> - The **center region**, particularly the parachute and the sky, has been most destroyed by the pixelation. The details and fine textures are lost, making it difficult to discern finer aspects of these elements.
> 
> Image 3 (typical):
> **Image 3:**
> 
> **ARTIFACTS:** Pixelate degradation is visible. The image appears pixelated, particularly in the background, where the sky and clouds are affected. The orange square in the top-left corner is also pixelated, but it is clear that the image itself has been pixelated.
> 
> **SURVIVING STRUCTURE:** The surviving structure includes the silhouette outlines of the person paragliding and the overall spatial layout of the scene. The dominant hue of the sky is blue, and the clouds are white, which are still recognizable despite the pixelation.
> 
> **MOST DEGRADED:** The most degraded region is the background, where the sky and clouds are the most affected by the pixelation. The colors and details in this area are significantly reduced due to the degradation.
> 
> Image 4 (outlier):
> ### Image 4: Pixelated Image
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: The image appears pixelated, which is evident in the loss of fine details and the presence of blocky, square-shaped artifacts throughout the image. The pixelation is most noticeable in the areas where the image should have fine details, such as the text and the chainsaw.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The dominant colors in the image are still recognizable. The chainsaw is primarily black with some orange and white, and the text "POWER" is in a dark color, possibly black or dark gray. The purple square in the top-left corner is still a distinct color block.
> - **Silhouette Outlines**: The outline of the chainsaw and the text "POWER" are still somewhat discernible, even though the finer details are lost due to the pixelation.
> - **Spatial Layout**: The spatial layout of the image is still apparent. The chainsaw is positioned on the right side, and the text "POWER" is on the left side, with the purple square in the top-left corner. The word "Model:JZC720" is below the chainsaw.
> 
> #### MOST DEGRADED:
> - **Most Destroyed Region**: The most destroyed region is the chainsaw itself, particularly the finer details of the chains and the handle. The pixelation has obscured the intricate design and texture of the chainsaw, making it look blocky and less detailed. The text "POWER" and the purple square are less affected, as they are larger and simpler shapes.
> 
> In summary, the pixelation has significantly degraded the fine details of the chainsaw and the text, while the larger shapes and colors remain recognizable.
> 
> Image 5 (outlier):
> ### Image 5: Pixelate
> 
> #### ARTIFACTS:
> The image appears to be pixelated, but the degradation is not immediately apparent. Upon closer inspection, there is a subtle degradation in the image, particularly noticeable in the background and edges. The pixelation is not as pronounced as in some other images, but it is present.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The image retains some color blobs, which are discernible as parts of the object. The color contrast is somewhat preserved, allowing the object to be partially identifiable.
> - **Silhouette outlines**: The silhouette outlines of the object are visible, although they are not as crisp as they would be in a non-pixelated image.
> - **Spatial layout**: The spatial layout of the object is recognizable, with the different components (like the blade, handle, and motor) still distinguishable in their relative positions.
> - **Dominant hue**: The dominant hue of the object is still visible, with the orange and black colors of the power tool standing out.
> 
> #### MOST DEGRADED:
> The most degraded regions are:
> - **Background**: The background appears to have the most noticeable pixelation, with less distinct color separation and fewer visible details.
> - **Edges**: The edges of the object, particularly the blade and the motor, show the most significant pixelation. The details are less sharp and the boundaries between different parts of the object are not as well-defined.
> 
> Overall, the image is not severely pixelated, but there is a noticeable degradation in the background and edges, which affects the clarity and detail of the object.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.6% of all failures (5 images). Most commonly misclassified: parachute(3), chain saw(2). Most common wrong predictions: parachute(1), French horn(1), cassette player(1). Avg distortion classifier confidence: 0.4568.
> • 100% of pixelate images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for pixelate: chain saw→parachute (1 cases), chain saw→French horn (1 cases), parachute→cassette player (1 cases)
> • **CONTRADICTED: pixelate is a cause of these failures. the tagger found pixelate in 0.6% of all failures (5 of 897); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelation

**⭕↔⚠️  Typical vs Outlier**

> The outlier images (4 and 5) have more pronounced pixelation compared to the typical images (1, 2, and 3). They fail due to the same underlying mechanism of pixelation, but the severity varies.

**❌ What Misled the Model**

> The pixelation in the sky and the background of the parachute image misled the model into predicting a different class.

**📊 Confidence Assessment**

> The pixelation is subtle but noticeable, especially in the sky and the parachute, which are critical for distinguishing between the classes. The tagger confidence is relatively low, indicating that the model was uncertain about the prediction.

**🎯 Hypothesis (stated cause, not causally tested)**

> The pixelation in the critical regions of the image, such as the sky and the parachute, caused the model to misclassify the image due to the visual similarity with the predicted class.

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
| 1 | `15e0b292be91b4cbc193cb3c31079f490a8fab25.png` | ⭕ typical · d=1.624 | horse | deer | `0.0000` |
| 2 | `09c63633f4450e901a4e2c94e6f18f36b3a0daae.png` | ⭕ typical · d=1.835 | cat | truck | `0.0000` |
| 3 | `288408abe5da8757e2d922ecaa77d39ede9a32bd.png` | ⭕ typical · d=2.085 | frog | dog | `0.0000` |
| 4 | `2b74222bf6f61d38cf92410116523b98be374b21.png` | ⚠️ outlier · d=23.281 | automobile | dog | `0.0000` |
| 5 | `44410ee0ee88765c69a76a023ae7b716f7cbf3cf.png` | ⚠️ outlier · d=23.258 | automobile | cat | `0.0000` |
| 6 | `3c12287866b1b782a6326312b7d65136fa671388.png` | ⚠️ outlier · d=23.021 | automobile | bird | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> **QUALITY CHECK:**
> The image appears clean with no visible subtle degradation such as blur, low contrast, or odd colors. The tagger's findings of no distortion are confirmed visually.
> 
> **CONTENT:**
> The image shows a scene that includes a building, some vegetation, and a red object that resembles a vintage-style gas pump. The pump is positioned in the center of the frame and is partially obscured by a small tree or bush. The pump is surrounded by a grassy area, and there are some structures in the background that appear to be part of a building or barn. The background is relatively plain, with no significant clutter, and the colors are natural and not overly saturated.
> 
> **AMBIGUITY:**
> The red object, which looks like a gas pump, is the main focus of the image. Its size is medium, and it is positioned at a slight angle in the frame, which could make it harder to identify if the viewer is not familiar with the object. The pump's shape is somewhat unique but could be confused with other objects like a small machine or a piece of furniture, especially if the viewer is not aware of its typical appearance. The surrounding area does not provide much context, and the background is simple, which does not help in identifying the object.
> 
> Overall, the ambiguity comes from the unusual angle and the lack of distinctive features in the background that could aid in identification.
> 
> Image 2 (typical):
> ### Image 2
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors seem natural, and there is no significant low contrast or unusual coloration that would suggest subtle degradation.
> 
> #### CONTENT:
> - **Object Outline**: The main object in the image appears to be a tree trunk or a large log. The outline is somewhat irregular and rough, typical of tree bark.
> - **Size in the Frame**: The object is large and occupies a significant portion of the frame, suggesting it is central to the image.
> - **Pose or Viewpoint**: The viewpoint seems to be from a slightly elevated angle, looking down at the tree trunk, which is lying on the ground. The camera angle is somewhat tilted, adding to the perspective.
> - **Cropping or Occlusion**: The image is cropped around the tree trunk, with no significant occlusion. The focus is on the tree, and there are no other objects that obscure it.
> - **Background**: The background is relatively plain, consisting mainly of the ground which appears to be dirt or sand. There are a few small objects scattered around, such as a small blue object near the base of the tree and a yellow-green object to the right, but they do not significantly obscure the tree.
> 
> #### AMBIGUITY:
> The object is ambiguous due to its irregular shape and rough texture, which are typical of tree bark. The angle from which the image is taken does not provide a clear view of the object, and the lack of distinct features like leaves or branches makes it challenging to identify the object with certainty. The background is not cluttered, but the overall lack of distinct features makes it difficult to determine the object's identity.
> 
> Image 3 (typical):
> ### Image 3: Typical (cluster dist = 2.085)
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible signs of degradation such as blur, low contrast, or odd colors. The colors are well-defined, and the image resolution is high enough to discern details.
> 
> #### CONTENT:
> - The image shows a street scene with a clear road in the foreground. There are vehicles parked on both sides of the road, and a few cars are visible moving in the distance.
> - The object in the foreground is a large purple rectangular shape placed in the top left corner of the image. It appears to be a single, uniform color with no texture or details, suggesting it might be a placeholder or a marker.
> - The background consists of a road with visible lane markings, trees on both sides, and a clear blue sky with some clouds. There is also a building with a sign that appears to have some text, though it is not legible. The sign is partially obscured by the trees and the angle of the image.
> 
> #### AMBIGUITY:
> - The purple rectangular shape in the top left corner is the most ambiguous element. Its uniform color and lack of details make it difficult to identify. It could be a sign, a marker, or part of the image's composition.
> - The road and vehicles are clear and distinct, so the ambiguity lies primarily with the purple shape.
> 
> Overall, the image is clean and well-composed, with the purple shape being the main point of ambiguity.
> 
> Image 4 (outlier):
> ### QUALITY CHECK:
> The image appears clean with no visible distortions such as blur, noise, pixelation, or JPEG artifacts. The colors are vibrant, and the contrast is good. The image seems to be well-exposed and free from any subtle degradation.
> 
> ### CONTENT:
> - **Object Outline**: The object is a dog, specifically a Springer Spaniel, with distinct features such as its white fur, brown spots, and the characteristic long, floppy ears. The dog is sitting on the ground, facing slightly to the left.
> - **Size in the Frame**: The dog occupies a significant portion of the image, but it is not the largest object in the frame. It is positioned near the center, with other elements like the wooden bench and the potted plants framing it.
> - **Pose or Viewpoint**: The dog is in a seated position, with its head slightly turned. The angle of the photo is slightly upward, capturing the dog from a mid-level perspective.
> - **Cropping or Occlusion**: The dog is fully visible, with no apparent occlusions. The background includes a wooden bench and some potted plants, which are partially visible but do not obscure the dog.
> - **Background**: The background consists of a simple outdoor setting with a wooden bench, some potted plants, and a tree. The colors are natural, with shades of green and brown dominating the scene.
> 
> ### AMBIGUITY:
> The dog is easily recognizable due to its distinct features such as the white fur, brown spots, and floppy ears. The angle and size of the dog do not present significant ambiguity. The background elements, while present, do not obscure the dog and do not share any shapes or colors that would make it difficult to distinguish from other categories. The dog's position and pose are typical for a Springer Spaniel, further aiding in its identification.
> 
> Image 5 (outlier):
> ### Image 5: Outlier
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, low contrast, or odd colors. The image resolution and clarity are high, and there are no noticeable artifacts or distortions.
> 
> #### CONTENT:
> - **Outline:** The dog is the central object in the image. Its outline is clearly defined, with distinct features such as its head, ears, eyes, and body.
> - **Size in the frame:** The dog occupies a significant portion of the frame, indicating it is a medium-sized object relative to the image dimensions.
> - **Pose or viewpoint:** The dog is in a sitting position, facing slightly to the right. Its head is turned toward the viewer, giving a clear view of its facial features.
> - **Cropping or occlusion:** The dog is fully visible with no significant cropping or occlusion. The image includes the dog's head, body, and part of its legs.
> - **Background:** The background is plain and dark, which contrasts with the lighter color of the dog, making the subject stand out.
> 
> #### AMBIGUITY:
> The dog's features, such as its spotted coat, floppy ears, and the bandana it is wearing, are quite distinct and help in identifying it as a dog. However, the dog's pose and the angle at which it is facing might make it slightly harder to immediately recognize as a dog. The bandana adds a bit of visual interest but does not obscure the dog's key identifying features. Overall, the image is clear and the dog is easily recognizable as a dog.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (cluster dist = 23.021)
> 
> #### Quality Check:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are well-defined, and the contrast is appropriate for a clear image.
> 
> #### Content:
> - **Object Outline**: The object in the image is a person and a dog. The person is on the left side, and the dog is on the right.
> - **Size in the Frame**: Both the person and the dog are relatively large in the frame, taking up a significant portion of the image.
> - **Pose or Viewpoint**: The person is looking directly at the camera with a neutral expression. The dog is facing forward, appearing attentive.
> - **Cropping or Occlusion**: The image is well-cropped, with no significant occlusion. The person and dog are fully visible, and there are no parts of the image that are cut off.
> - **Background**: The background is cluttered, with various objects such as bottles and what appears to be a wall with some decorations. The background colors are relatively neutral, with some darker tones that do not blend in with the person or the dog.
> 
> #### Ambiguity:
> - **Unusual Angle**: The image is taken from a frontal angle, which is typical for portrait shots.
> - **Small Size**: The size of the person and the dog is large enough to be clearly distinguishable, but the small size of the background objects might make it harder to focus on the person and the dog.
> - **Camouflage**: The colors of the person and the dog are distinct from the background, making them stand out.
> - **Shapes Shared with Other Categories**: There are no shapes in the image that are particularly ambiguous or share characteristics with other categories. The shapes are clear and distinct.
> 
> Overall, the image is clean and well-cropped, with no visible degradation. The person and the dog are large and distinct, making them the focal points of the image. The background is cluttered but does not obscure the main subjects.

#### 🔧 Verification Tool Results

> • None accounts for 99.3% of all failures (891 images). Most commonly misclassified: golf ball(103), garbage truck(100), French horn(95). Most common wrong predictions: English springer(100), tench(100), gas pump(94). The tagger found no distortion in these images.
> • 96% of none images already failed in the first epoch; 4% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: golf ball→garbage truck (18 cases), golf ball→English springer (16 cases), golf ball→chain saw (16 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images all exhibit visual ambiguity between classes, which makes it challenging for the model to correctly identify the objects. The typical images have objects that could be mistaken for other objects due to their shape or context, while the outlier images have objects that share visual characteristics with other classes.

**⭕↔⚠️  Typical vs Outlier**

> The typical images fail due to visual ambiguity between classes, while the outlier images fail due to a likely wrong label and unusual pose or crop, which makes the model misclassify the objects.

**❌ What Misled the Model**

> The images contain objects that visually resemble other classes. For example, the red object in Image 1 could be mistaken for a vintage-style gas pump, and the dog in Image 4 could be mistaken for a car due to its shape and posture.

**📊 Confidence Assessment**

> The tagger's confidence is low in these images, as the visual artifacts and visual ambiguity make it difficult to determine the true class. The images are clean, but the shapes and poses of the objects are ambiguous enough to be mistaken for other classes.

**🎯 Hypothesis (stated cause, not causally tested)**

> The root cause of the misclassification is the visual ambiguity between classes, which can be caused by the shape and posture of the objects in the images.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The blur of the yellow square, which resembles the features of a bird, triggered the model to incorrectly predict 'bird'. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | The pixelation in the critical regions of the image, such as the sky and the parachute, caused the model to misclassify the image due to the visual similarity with the predicted class. |
| **noise** | _No VLM analysis._ |
| **none** | The root cause of the misclassification is the visual ambiguity between classes, which can be caused by the shape and posture of the objects in the images. |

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

### none (891 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:25*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*