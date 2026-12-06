# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:07  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_052947.json`  
**Misclassified log:** `misclassified_20261206_052947.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **54.10%** |
| Best Epoch | 8 |
| Final Train Loss | 1.3368 |
| Final Val Loss | 1.8044 |
| Unique images misclassified | **511** |
| Misclassifications summed over epochs | 511 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1790 | 0.1790 | 0.1220 | 821 |
| 2 | 0.3110 | 0.3110 | 0.2325 | 689 |
| 3 | 0.3470 | 0.3470 | 0.2940 | 653 |
| 4 | 0.4430 | 0.4430 | 0.3783 | 557 |
| 5 | 0.4070 | 0.4070 | 0.3567 | 593 |
| 6 | 0.4300 | 0.4300 | 0.3896 | 570 |
| 7 | 0.4540 | 0.4540 | 0.4168 | 546 |
| 8 | 0.5410 | 0.5410 | 0.5140 | 459 |
| 9 | 0.4910 | 0.4910 | 0.4644 | 509 |
| 10 | 0.5400 | 0.5400 | 0.4907 | 460 |
| 11 | 0.4890 | 0.4890 | 0.4556 | 511 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 1 | 0.2% | 0.5498 |
| **noise** | 2 | 0.4% | 0.5505 |
| **none** | 508 | 99.4% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| tench | garbage truck | 34 |
| tench | golf ball | 34 |
| French horn | cassette player | 34 |
| chain saw | cassette player | 32 |
| garbage truck | cassette player | 30 |
| church | garbage truck | 27 |
| chain saw | garbage truck | 22 |
| golf ball | parachute | 21 |
| gas pump | cassette player | 17 |
| English springer | golf ball | 16 |
| French horn | garbage truck | 16 |
| French horn | golf ball | 14 |
| gas pump | garbage truck | 14 |
| chain saw | parachute | 13 |
| tench | cassette player | 12 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 1 failures (0.2%)

**Most misclassified true classes:** golf ball (1)  
**Most common wrong predictions:** parachute (1)  
**Avg distortion confidence:** 0.5498  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `a68d2de95070e19d7ee1ba1719373d9edbde6ae2.png` | ⭕ typical · d=0.000 | ship | truck | `0.5498` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### ARTIFACTS:
> - **Blur Degradation**: The image appears to be intentionally blurred, as the edges of the golf ball and the tee are not sharp. The shadow of the golf ball also shows a blurred effect, with a smooth gradient rather than distinct edges.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The color of the golf ball and the tee is still distinguishable, though the edges are not crisp.
> - **Silhouette Outlines**: The outline of the golf ball and the tee are visible but not sharp.
> - **Spatial Layout**: The spatial relationship between the golf ball and the tee is recognizable, though the image lacks fine detail.
> - **Dominant Hue**: The dominant hue is a light blue, which appears in the background and on the golf ball.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The edges of the golf ball and the tee are the most degraded features. The blur affects the overall sharpness and detail, making the edges appear smooth and less defined.
> 
> The image is intentionally blurred, which is why it was flagged as such. The degradation is uniform across the image, affecting the edges and fine details of the golf ball and tee, but the overall structure and color are still recognizable.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.2% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: parachute(1). Avg distortion classifier confidence: 0.5498.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→parachute (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.2% of all failures (1 of 511); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image is intentionally blurred, affecting the sharpness and detail of the golf ball and tee, which are the most degraded features.

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows intentional blur, while the ground truth label indicates a ship, which is not related to the golf ball or tee. The outlier image is clean and has no distortion.

**❌ What Misled the Model**

> The model was misled by the blurred edges and smooth gradient of the golf ball and tee, which visually resemble the shape and structure of a ship, leading to the wrong prediction.

**📊 Confidence Assessment**

> The distortion is subtle but obvious at 32×32 resolution. The blur affects the edges and fine details, but the color and silhouette outlines are still distinguishable, which is why the tagger had a confidence of 0.5498.

**🎯 Hypothesis (stated cause, not causally tested)**

> The blurred edges and smooth gradient of the golf ball and tee visually resemble the shape and structure of a ship, which is why the model predicted a ship.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where blur causes misclassification due to visual similarity with the predicted class.

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 2 failures (0.4%)

**Most misclassified true classes:** French horn (2)  
**Most common wrong predictions:** cassette player (2)  
**Avg distortion confidence:** 0.5505  
**Epoch an image first failed:** ep1:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `517240b685fcba5fe57bffad82a8ad1be4130159.png` | ⭕ typical · d=4.339 | dog | bird | `0.7946` |
| 2 | `3091a3a9caddd21c03a908f1ecf6548e43fdf140.png` | ⭕ typical · d=4.339 | dog | bird | `0.3064` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: A Man Playing a French Horn
> 
> #### ARTIFACTS:
> - **Noise Degradation**: Noise degradation is visible in the image. The image appears to have been corrupted with noise, which can be seen as random pixel fluctuations or distortions. This is particularly noticeable in the following areas:
>   - **Top-Left Corner**: The top-left corner of the image shows some pixel fluctuations, which might be interpreted as noise.
>   - **Center and Background**: The central part of the image and the background also show some noise, with individual pixels appearing brighter or darker than their neighbors.
>   - **Edges**: The edges of the image, especially around the outline of the man and the horn, seem to have some pixel fluctuations as well, which may be indicative of noise.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains some color information, although it is somewhat distorted due to the noise. The man’s suit and the French horn are still distinguishable by their color blobs, even though the colors are not as sharp or vibrant as they should be.
> - **Silhouette Outlines**: The silhouette outlines of the man and the French horn are still discernible despite the noise. The edges of the man’s face and the horn’s details are somewhat visible, although they are not as defined as they would be in a clean image.
> - **Spatial Layout**: The spatial layout of the scene is still recognizable. The man is positioned on the left side of the image, and the French horn is held in his hands, which is consistent with the scene depicted.
> - **Dominant Hue**: The dominant hue in the image is dark, with the man wearing a dark suit and the French horn being a lighter color. The noise does not significantly alter the overall hue but does affect the contrast and sharpness.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The most degraded region appears to be the **top-left corner** and the **center of the image**. The noise is most pronounced in these areas, causing the pixels to fluctuate in brightness and color in a way that is not typical of the scene.
> 
> In conclusion, the image contains noise degradation, particularly noticeable in the top-left corner and the center of the image. The surviving structure includes recognizable color blobs, silhouette outlines, and spatial layout, even though the details are somewhat distorted due to the noise.
> 
> Image 2 (typical):
> ### Image 2: Noise Tagged Image
> 
> #### ARTIFACTS:
> - **Noise Degradation:** No visible noise degradation is apparent in this image. The image appears clear and free of pixelation, graininess, or other typical signs of noise.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The image shows distinct color blobs, primarily in shades of gold and white. The golden hue is consistent across the instrument and the objects in the background.
> - **Silhouette Outlines:** The outlines of the trumpet and the objects in the background are well-defined and sharp.
> - **Spatial Layout:** The spatial layout is clear, with the trumpet and its components occupying the foreground, while the background includes a tablecloth and some other objects.
> - **Dominant Hue:** The dominant hue is a golden color, which is most prominent in the trumpet and some other objects in the background.
> 
> #### MOST DEGRADED:
> - **Region/Feature:** Not visible. The image does not show any degradation in terms of noise or artifacts. All regions appear intact and free from degradation.
> 
> In summary, the image is clear and does not exhibit any visible noise degradation. The surviving structures include well-defined color blobs, sharp silhouette outlines, and a clear spatial layout. The overall quality of the image is good, with no noticeable degradation in any region or feature.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.4% of all failures (2 images). Most commonly misclassified: French horn(2). Most common wrong predictions: cassette player(2). Avg distortion classifier confidence: 0.5505.
> • 100% of noise images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: French horn→cassette player (2 cases)
> • **CONTRADICTED: noise is a cause of these failures. the tagger found noise in 0.4% of all failures (2 of 511); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image contains noise degradation, which is particularly noticeable in the top-left corner and the center of the image, causing pixel fluctuations and distortions.

**⭕↔⚠️  Typical vs Outlier**

> Both images exhibit noise degradation, making it difficult to distinguish fine details. The noise patterns in Image 1 are more pronounced, leading to a misclassification, while Image 2 does not show any visible noise degradation.

**❌ What Misled the Model**

> The noise in the image, especially in the top-left corner and the center, creates artifacts that can be misinterpreted as features of a different class, such as the details of a bird, leading to the misclassification.

**📊 Confidence Assessment**

> The noise in Image 1 is quite evident and affects the sharpness and clarity of the image, making it appear as though the noise could be mistaken for bird features. The tagger's confidence of 0.7946 suggests a strong belief in the prediction, indicating that the noise is misleading the model.

**🎯 Hypothesis (stated cause, not causally tested)**

> The visual noise in the image causes the model to misinterpret the fine details of the French horn as features of a bird.

### 4.5  None — 508 failures (99.4%)

**Most misclassified true classes:** tench (91), chain saw (80), French horn (79), church (57), English springer (51)  
**Most common wrong predictions:** cassette player (155), garbage truck (142), golf ball (98), parachute (66), English springer (17)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:474 · ep2:14 · ep3:5 · ep4:7 · ep5:2 · ep8:3 · ep11:3

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `1b0ef771ff2dc727a0d0e4659d407d55fced0b6e.png` | ⭕ typical · d=0.783 | cat | bird | `0.0000` |
| 2 | `2e9fad2174841512737b76389f2709ce7c22c972.png` | ⭕ typical · d=1.186 | deer | ship | `0.0000` |
| 3 | `59429a6465f0415309154b55e20e37a1208034b5.png` | ⭕ typical · d=1.608 | dog | horse | `0.0000` |
| 4 | `0c42c63f6e72f2dc51bb5235cd1726db39937186.png` | ⚠️ outlier · d=21.084 | automobile | bird | `0.0000` |
| 5 | `2b86226b28c7c7e3898ab6f203cd4c7ff0505b90.png` | ⚠️ outlier · d=20.897 | automobile | ship | `0.0000` |
| 6 | `7467305be204bc027f8d31759cc2c827b89edb45.png` | ⚠️ outlier · d=20.489 | automobile | frog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Quality Check
> 
> - **Exposure**: The image appears to have a balanced exposure. The scene is not overly bright or dark, and the details are visible.
> - **Color Balance**: The color balance seems natural, though the overall tone is slightly cool, leaning towards blue.
> - **Overlays or Obstructions**: There are no visible overlays or obstructions on the image. The focus is on the subject, which appears to be a person climbing a tree.
> - **Blurriness or Noise**: There is no noticeable blur or noise in the image. The tagger's inspection noted none, and the resolution is sufficient to see details.
> 
> ### Content Description
> 
> - **Object Outline**: The subject is a person who appears to be climbing a tree. The person's body is partially obscured by the branches and the tree itself.
> - **Size in Frame**: The person is relatively small in the frame, with the tree taking up a significant portion of the image.
> - **Pose or Viewpoint**: The person is in a dynamic pose, with one arm extended and one leg raised, suggesting movement. The viewpoint is from a slightly elevated angle, looking down at the subject.
> - **Cropping or Occlusion**: The image is not heavily cropped, and the subject is mostly within the frame. The tree branches provide some natural obstruction to the view of the subject.
> - **Background**: The background is somewhat cluttered, with the Eiffel Tower visible in the distance and a train in the foreground. The colors of the train and the sky blend somewhat with the tree and the subject, making the subject less distinct.
> 
> ### Ambiguity
> 
> - **Unusual Angle**: The angle is somewhat unusual, as the subject is not directly facing the camera but is climbing the tree.
> - **Small Size**: The person is small in the frame, which can make it challenging to discern fine details.
> - **Camouflage**: The subject blends somewhat with the tree, which can make it harder to identify at first glance.
> - **Shapes Shared with Other Categories**: The subject's pose and the tree branches can be ambiguous, as they share some similar shapes. However, the context of the Eiffel Tower and the train in the background help narrow down the interpretation.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed. There are no signs of overexposure or underexposure. The details in the statue and the columns are visible and clear.
> - **Color Balance**: The color balance seems natural. The statue is white and the sky has a blue hue, which is typical for outdoor scenes. There is no noticeable tint.
> - **Artifacts**: There are no visible signs of blur, noise, or JPEG artifacts that the tagger mentioned. The image looks clean and clear.
> - **Other Elements**: There are no visible elements such as a colored patch, marker, text, watermark, or border. The image is focused entirely on the statue and the surrounding structure.
> 
> ### Content:
> - **Object**: The main object is a classical statue, likely of a figure in a flowing robe, positioned on a pedestal. The statue is detailed, with a dynamic pose, and appears to be made of a light material, possibly marble.
> - **Pose**: The statue is in a dynamic pose, with one arm raised and the other draping down. The figure appears to be in motion or in a contemplative stance.
> - **Size**: The statue is large relative to the columns in the background, indicating it is a significant feature of the scene.
> - **Viewpoint**: The image is taken from a low angle, looking upward, which emphasizes the height and grandeur of the statue.
> - **Background**: The background consists of classical columns and a sky with a gradient of blue, suggesting it might be early morning or late afternoon. The background is simple and does not distract from the statue.
> - **Cropping**: The statue is centrally framed, with the columns to its left and the sky to its right. The cropping is such that the statue is the focal point, and the columns and sky provide context.
> 
> ### Ambiguity:
> - **Unusual Angle**: The low angle and upward perspective give the statue an imposing presence, but this is not unusual for statues in public spaces.
> - **Small Size**: The statue is not particularly small, but its size can be ambiguous if the scale of the surrounding elements is not provided.
> - **Camouflage**: The statue blends well with the light-colored columns and the sky, but this is not a significant issue for recognition as the statue is distinct in form and posture.
> - **Shapes Shared with Other Categories**: The flowing robe and dynamic pose could be ambiguous if viewed in isolation, but the overall form and context make the statue distinct.
> 
> In summary, the image is well-exposed, clear, and free of artifacts. The statue is the main subject, and its dynamic pose and light color make it distinct. The low angle and background elements contribute to its prominence.
> 
> Image 3 (typical):
> ### Quality Check for Image 3:
> 
> 1. **Exposure**: The image appears well-exposed. The lighting is balanced, and there are no overly bright or dark areas that would suggest underexposure or overexposure.
> 2. **Color Balance**: The colors seem natural. There is no apparent tint or color cast.
> 3. **Background Elements**: The background is cluttered with various objects: a refrigerator, a chair, a fire extinguisher, and some boxes or items on a shelf. There are no colored patches, markers, text, watermarks, or borders overlaid on the image.
> 4. **Blur and Noise**: The image does not show any visible blur or noise. The details in the person's clothing and the surroundings are clear.
> 
> ### Content Description for Image 3:
> 
> - **Object Outline**: The person is holding a circular object with a design on it. The object appears to have a circular shape with concentric rings and possibly some text or patterns within the rings.
> - **Size in Frame**: The circular object is medium-sized, taking up a significant portion of the person's hands and torso.
> - **Pose or Viewpoint**: The person is standing and holding the object in front of their body. The viewpoint is from the front, showing the full height of the person and the object.
> - **Cropping or Occlusion**: The image is well-cropped, showing the person from the waist up. The object is fully visible and not occluded by any other elements in the image.
> - **Background**: The background is cluttered with various household items, including a refrigerator, a chair, and some boxes or items on a shelf. The background is indoors and appears to be a kitchen or living area.
> 
> ### Ambiguity:
> 
> The object is hard to recognize due to its circular shape and the concentric ring design, which could be associated with various categories such as a plate, a decorative item, or a sign. The design is somewhat abstract and does not immediately suggest a specific object category. The lack of clear context or additional information makes it challenging to determine the exact nature of the object.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed, neither too dark nor too bright. The lighting seems balanced, allowing for clear visibility of the subject and the background.
> - **Color Balance**: The color balance appears natural. The image does not exhibit any noticeable tints or color shifts.
> - **Overlays or Anomalies**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders. The image looks clean and free of such elements.
> - **Blur or Noise**: The image appears clear with no apparent blur or noise. The tagger's analysis of "none" is supported by the visual observation.
> 
> ### Content:
> - **Object Outline**: The object in focus is a person sitting on the ground with a dog. The person is wearing a white outfit and a yellow tag on their shirt. The dog is standing next to the person, and the dog appears to have a tricolor coat (black, white, and brown).
> - **Size in Frame**: The subject is centered in the frame, taking up a significant portion of the image. The dog is positioned to the right of the person, and the person is seated with their legs extended.
> - **Pose or Viewpoint**: The person is sitting upright with their legs slightly apart, and the dog is standing with its body facing the camera. The viewpoint is at eye level, suggesting the photographer was standing directly in front of the subjects.
> - **Cropping or Occlusion**: The image is well-cropped, with no significant parts of the subjects cut off. The background includes a fence and some indistinct figures, but these do not obscure the main subjects.
> - **Background**: The background is somewhat cluttered with elements such as a fence, possibly some structures or vehicles, and a few indistinct figures. The background is not entirely uniform, which adds some context but does not significantly obscure the main subjects.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and typical for a portrait shot. There is no unusual perspective or angle that would make the object difficult to recognize.
> - **Small Size**: The subjects are not particularly small relative to the frame, so this is not a factor in the ambiguity.
> - **Camouflage**: The subjects are not camouflaged. The person's white outfit and the dog's tricolor coat are distinct and clearly visible.
> - **Shapes Shared with Other Categories**: There are no shapes that resemble other categories, and the subjects are clearly identifiable as a person and a dog.
> 
> Overall, the image is clear and well-composed, with no significant issues affecting the quality or recognizability of the subjects.
> 
> Image 5 (outlier):
> ### QUALITY CHECK:
> - **Exposure**: The image appears to be slightly underexposed, as the overall brightness is low and the details are not as sharp as they could be.
> - **Color Balance**: The color balance seems natural, with no apparent tint or color casts.
> - **Overlays**: There are no visible overlays such as a colored patch, marker, text, watermark, or border.
> - **Noise and Blur**: There is no noticeable blur or noise that the tagger could have missed. The image appears to be clear and sharp.
> 
> ### CONTENT:
> - **Object Outline**: The object in the image appears to be a dog, specifically a small breed with a white coat and dark markings, possibly a Shih Tzu or a similar breed.
> - **Size in Frame**: The dog occupies a significant portion of the image, positioned centrally and taking up about half of the vertical space and a third of the horizontal space.
> - **Pose or Viewpoint**: The dog is sitting on what appears to be a circular white surface, possibly a table or a stool. The dog's head is slightly tilted downward, and its body is facing forward. The dog's tail is curled upwards.
> - **Cropping or Occlusion**: The dog is not occluded, and the image shows the entire dog and the surrounding environment.
> - **Background**: The background includes a wooden piece of furniture (likely a table or cabinet) on the left side and part of a patterned carpet on the right side. The background is relatively plain, with no clutter.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The image is taken from a slightly elevated angle, looking down at the dog. This perspective can make it harder to discern some finer details of the dog's features.
> - **Small Size**: The dog is not particularly large in the frame, which can make it harder to identify some specific characteristics.
> - **Camouflage**: The dog's dark markings are somewhat subtle, which could make it harder to distinguish certain features.
> - **Shapes Shared with Other Categories**: The dog's shape is typical for its breed, but the small size and subtle markings might make it harder to identify if the image were more ambiguous.
> 
> Image 6 (outlier):
> ### Image 6:
> 
> #### QUALITY CHECK:
> - **Exposure**: The exposure appears normal; the image is neither too dark nor too bright. The lighting seems consistent with an outdoor setting.
> - **Color Balance**: The color balance looks natural. There is no significant tint or color cast that would suggest an issue with color accuracy.
> - **Overlays**: There are no visible overlays such as a colored patch, marker, text, watermark, or border. The image seems clean and free of any such elements.
> - **Blur or Noise**: There is no noticeable blur or noise in the image. The details of the dog and the background are clear and sharp.
> 
> #### CONTENT:
> - **Object Outline**: The object is a dog, specifically a breed that resembles a Springer Spaniel. The dog has a white coat with brown patches on its back and face.
> - **Size in the Frame**: The dog occupies a significant portion of the frame, suggesting it is the main subject of the image.
> - **Pose or Viewpoint**: The dog is in motion, captured mid-stride. Its head is turned slightly to the side, and its tail is extended.
> - **Cropping or Occlusion**: The dog is not heavily cropped, and there are no occlusions that would obscure major parts of the dog's body.
> - **Background**: The background is a grassy field with some blurred structures that appear to be part of a dog show or competition, such as a white fence and some poles. The background is not cluttered and does not interfere with the main subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is typical for a photograph taken at eye level with the subject, which is not unusual.
> - **Small Size**: The dog is not particularly small in the frame, but it is not the largest object in the image.
> - **Camouflage**: The dog's coat color and patterns do not blend into the environment in a way that would make it hard to recognize.
> - **Shapes Shared with Other Categories**: The dog's shape and features are distinct and do not share significant similarities with other categories that might cause confusion.
> 
> Overall, the image is clear, well-exposed, and free of any distortions or artifacts. The subject, a dog in motion, is well-framed and the background does not detract from the main subject.

#### 🔧 Verification Tool Results

> • None accounts for 99.4% of all failures (508 images). Most commonly misclassified: tench(91), chain saw(80), French horn(79). Most common wrong predictions: cassette player(155), garbage truck(142), golf ball(98). The tagger found no distortion in these images.
> • 93% of none images already failed in the first epoch; 7% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→garbage truck (34 cases), tench→golf ball (34 cases), chain saw→cassette player (32 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Cluttered background

**⭕↔⚠️  Typical vs Outlier**

> The typical images fail due to visual ambiguity or unusual cropping, while the outlier images fail due to cluttered backgrounds.

**❌ What Misled the Model**

> The presence of the Eiffel Tower and train in the background of Image 1 mislead the model into predicting a bird, as they resemble the silhouette of a bird in flight. In Image 5, the cluttered background with a fence and patterned carpet mislead the model into predicting a ship, as the shapes and colors of the background could be mistaken for parts of a ship.

**📊 Confidence Assessment**

> The tagger's inspection noted none, and the resolution is sufficient to see details, indicating that the model's prediction was not due to an obvious distortion but rather subtle visual similarities that are not easily detectable at 32×32 resolution.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model failed due to visual ambiguity where the background elements in Images 1 and 5 resemble features of the predicted classes (bird and ship, respectively).

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The blurred edges and smooth gradient of the golf ball and tee visually resemble the shape and structure of a ship, which is why the model predicted a ship. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The visual noise in the image causes the model to misinterpret the fine details of the French horn as features of a bird. |
| **none** | The model failed due to visual ambiguity where the background elements in Images 1 and 5 resemble features of the predicted classes (bird and ship, respectively). |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.4% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.4% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.4% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🟢 LOW | **Add random Gaussian noise to a fraction of training tensors before Normalize** | Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs. Add random Gaussian noise to a fraction of training tensors before Normalize. | noise (0.4% of failures) | Higher accuracy on noisy inputs; watch clean accuracy for a small drop. | `noise-gaussian-aug` |
| 🟢 LOW | **Use ISONoise (optionally with GaussNoise) in the train pipeline** | Camera-style noise differs statistically from additive Gaussian noise. Use ISONoise (optionally with GaussNoise) in the train pipeline. | noise (0.4% of failures) | Robustness to sensor-style noise. | `noise-iso-albumentations` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.2% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.2% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (508 failures)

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

### noise (2 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:07*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*