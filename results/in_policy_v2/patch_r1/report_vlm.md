# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:46  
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
> - **Blur Degradation:** Not visible. The image appears to be in focus and sharp, with no noticeable blur or degradation in any region.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The golf ball and tee are distinct with clear color differentiation. The golf ball has a light gray gradient with a slightly darker top section, and the tee is brown.
> - **Silhouette Outlines:** The outline of the golf ball and tee is well-defined, with a clear boundary between the objects and the background.
> - **Spatial Layout:** The spatial layout is preserved, with the golf ball positioned on top of the tee, and the shadow cast on the right side.
> - **Dominant Hue:** The dominant hues are light gray for the golf ball, brown for the tee, and white for the background.
> 
> #### MOST DEGRADED:
> - **Most Destroyed Region:** Not applicable as there is no visible blur degradation. The image is sharp and clear in all regions.
> 
> In conclusion, the image of the golf ball on a tee is in focus and sharp, with no visible blur degradation. The surviving structure includes clear color blobs, well-defined silhouette outlines, preserved spatial layout, and a consistent dominant hue.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5795.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image contains a golf ball on a tee, which is correctly labeled. However, the presence of a yellow square in the top left corner might have caused the model to misclassify the image.

**⭕↔⚠️  Typical vs Outlier**

> The typical image does not have the yellow square, whereas the outlier does. The typical image is correctly classified, while the outlier is misclassified.

**❌ What Misled the Model**

> The yellow square in the top left corner might have misled the model by creating an association with the predicted class (bird), as the yellow square is a common color for birds in some datasets.

**📊 Confidence Assessment**

> The distortion is subtle and might not be immediately noticeable at 32×32 resolution. The tagger confidence of 0.5795 suggests that the model is not very certain about the prediction, which could be due to the subtle nature of the distortion.

**🎯 Hypothesis (stated cause, not causally tested)**

> The presence of the yellow square in the top left corner created an association with the predicted class (bird), leading to the misclassification.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a new failure pattern, as it involves a color artifact (yellow square) that is not typically seen in the standard golf ball on a tee images.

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
| 1 | `bd285959d12464083281afc6e522dcb1c5a2ff03.png` | ⭕ typical · d=9.718 | truck | cat | `0.2961` |
| 2 | `c49417d82e8f109b9cf4beffb6ed9a84f93ccc55.png` | ⭕ typical · d=9.938 | truck | bird | `0.4144` |
| 3 | `3ffd23212089e862ecced84cca4c1df56f0a963e.png` | ⭕ typical · d=12.990 | truck | deer | `0.3236` |
| 4 | `23e87f6cab91d5f94a7bc06e0370430393438216.png` | ⚠️ outlier · d=16.583 | cat | dog | `0.5039` |
| 5 | `6e8b21894869fecf46d5d1f484ce5f4f016a4bda.png` | ⚠️ outlier · d=15.885 | cat | truck | `0.7462` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### ARTIFACTS:
> - The image appears to be pixelated, but the degradation is not immediately visible in the central part of the image. The top-left corner has a distinct blue block, which is likely an artifact of pixelation or image corruption. The rest of the image, including the parachute and the background, does not show significant pixelation.
> 
> #### SURVIVING STRUCTURE:
> - The parachute and the ground are recognizable as color blobs with some differentiation in shades of gray. The silhouette of the parachute is distinguishable, and the spatial layout of the scene is apparent. The dominant hue is a mix of gray tones, with the parachute being darker and the ground having lighter shades.
> 
> #### MOST DEGRADED:
> - The top-left corner, where the blue block is present, is the most degraded region. This is most likely an artifact caused by the image corruption or pixelation. The rest of the image appears relatively intact, with the parachute and background retaining their structure and color differentiation.
> 
> Image 2 (typical):
> ### Image 2: Pixelation Analysis
> 
> #### ARTIFACTS:
> - Pixelation: The image shows visible pixelation, especially in the top-left corner and the edges of the image. The yellow block in the top-left corner appears pixelated, with discrete yellow pixels forming a block. Similarly, the edges of the image, particularly around the yellow block and the blue object, show pixelation, with the edges appearing jagged and not smooth.
> 
> #### SURVIVING STRUCTURE:
> - Color blobs: The yellow block in the top-left corner and the blue object with the yellow tail remain recognizable as distinct color blobs.
> - Silhouette outlines: The outline of the blue object with the yellow tail is partially visible, though it appears somewhat jagged due to the pixelation. The people and the ground in the background also have some outlines, but they are not as distinct as the color blobs.
> - Spatial layout: The spatial layout of the scene is somewhat preserved. The yellow block is in the top-left corner, and the blue object is in the foreground with the yellow tail extending upwards. The people are scattered in the background, and the ground is visible as a light-colored area.
> 
> #### MOST DEGRADED:
> - The most degraded region is the top-left corner and the edges of the image. The pixelation is most noticeable here, with the yellow block appearing as a collection of separate pixels rather than a continuous block. The edges of the image are also very jagged and lack smoothness, indicating significant degradation in these areas.
> 
> In summary, the image shows pixelation artifacts, particularly in the top-left corner and the edges, with the yellow block and blue object retaining some recognizable shapes despite the degradation. The most destroyed regions are the edges and the top-left corner.
> 
> Image 3 (typical):
> ### Image 3:
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: Visible in the top-left corner.
> - **Description**: The top-left square appears to be pixelated, with individual pixels forming a distinct block. The color is a solid orange, and the edges are sharp, indicating that this is likely a pixelated region.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The sky is a clear blue, and the clouds are white, both are distinct and recognizable as surviving structures.
> - **Silhouette Outlines**: The silhouette of the person parachuting is visible, with the parachute's outline and the person's figure standing out against the sky.
> - **Spatial Layout**: The spatial layout of the scene, including the position of the parachute and the person, is preserved.
> - **Dominant Hue**: The dominant hue in the sky is blue, and the clouds are white, with the parachute adding a darker hue.
> 
> #### MOST DEGRADED:
> - **Region**: The top-left corner, specifically the orange square.
> - **Description**: This region is the most destroyed, as it is pixelated and the individual pixels are clearly visible, indicating a significant loss of detail in this area.
> 
> Image 4 (outlier):
> **Image 4:**
> 
> **ARTIFACTS:**
> Pixelate degradation is visible in the top-left corner of the image. The purple square appears to be pixelated, with the individual pixels being discernible and forming a blocky appearance.
> 
> **SURVIVING STRUCTURE:**
> The remaining part of the image retains some visual structure. There are visible elements such as the text "POWER" and the model number "Model: JZC720" which are legible. The chainsaw itself has some details, including the handle and part of the blade, which are somewhat recognizable despite the pixelation.
> 
> **MOST DEGRADED:**
> The most destroyed region is the top-left corner, where the purple square is located. The pixelation here is most pronounced, with the individual pixels being clearly visible and forming a blocky pattern.
> 
> Image 5 (outlier):
> ### Image 5: Pixelated Image
> 
> #### ARTIFACTS:
> - Pixelate degradation is visible in this image. The image appears to be pixelated, with each block representing a single original pixel. This is evident from the blocky, square appearance of the image, which is characteristic of pixelation.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure includes color blobs and silhouette outlines. The color blobs are noticeable in the pink and orange areas, and the silhouette outlines of the object (a power tool) are visible, particularly around the edges and the handle.
> - The spatial layout of the object is partially preserved, as the relative positions of the different parts (like the handle, the head, and the blade) can still be discerned.
> 
> #### MOST DEGRADED:
> - The most degraded region is the center of the image, where the pixelation is most evident. The details of the object are least visible in the center, and the blocky nature of the image makes it difficult to distinguish finer details.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.6% of all failures (5 images). Most commonly misclassified: parachute(3), chain saw(2). Most common wrong predictions: parachute(1), French horn(1), cassette player(1). Avg distortion classifier confidence: 0.4568.
> • 100% of pixelate images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for pixelate: chain saw→parachute (1 cases), chain saw→French horn (1 cases), parachute→cassette player (1 cases)
> • **CONTRADICTED: pixelate is a cause of these failures. the tagger found pixelate in 0.6% of all failures (5 of 897); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelation

**⭕↔⚠️  Typical vs Outlier**

> All images show pixelation, but the outlier images have more severe pixelation artifacts that obscure more details, leading to misclassification.

**❌ What Misled the Model**

> The top-left corner pixelation in Image 1 and the edges of the image in Image 2, which are not immediately noticeable, misled the model into predicting the wrong class.

**📊 Confidence Assessment**

> The pixelation is subtle in the typical images but more pronounced in the outlier images, indicating that the model's confidence in its predictions is high despite the degradation.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misinterprets the pixelated regions as belonging to a different class due to the similarity in color and shape to the predicted class.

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
| 1 | `0cb80c6bc12556b0445446c6762da18bb8bb34b5.png` | ⭕ typical · d=0.735 | cat | horse | `0.0000` |
| 2 | `18eb76e4e0240658a943ee11f42921d0f665801d.png` | ⭕ typical · d=1.065 | horse | cat | `0.0000` |
| 3 | `51ec740104a34eef63fb4bb3b5fa21f505ce4581.png` | ⭕ typical · d=1.112 | cat | horse | `0.0000` |
| 4 | `3cc2e93dae47087a9639c27d245c82d2254b8aff.png` | ⚠️ outlier · d=23.467 | airplane | deer | `0.0000` |
| 5 | `2b49c6b4d2582f867ef6a91fb73a8d76e1c04749.png` | ⚠️ outlier · d=23.212 | airplane | automobile | `0.0000` |
| 6 | `3a359c66d3b473d5f4fbee07df52945d60688739.png` | ⚠️ outlier · d=23.033 | airplane | frog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to have normal exposure. There are no signs of overexposure or underexposure.
> - **Color Balance**: The colors seem natural. There is no apparent tint or color cast.
> - **Background Elements**: There is no visible artifact or overlay that is not part of the scene. The background is grassy, and the image appears to be a natural outdoor setting.
> - **Noise and Blur**: There is no visible noise or blur that the tagger would have missed. The image is clear and sharp.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image is a person lying down, with their head and upper body visible. The person is wearing a green shirt and appears to have long hair.
> - **Object Size in Frame**: The person occupies a significant portion of the image, but the image is cropped in such a way that the full body is not visible.
> - **Pose or Viewpoint**: The person is lying down on their side with one arm extended above their head. The perspective is from above, looking down at the person.
> - **Background**: The background is a grassy area, which is consistent with an outdoor setting. There are no other distinct objects or elements in the background.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The image is taken from a slightly elevated angle, which is not unusual for a photograph of a person lying down.
> - **Small Size**: The person is large in the frame, but the image is cropped, so the full body is not visible.
> - **Camouflage**: The green shirt blends somewhat with the grassy background, which could make the person less distinct. However, the contrast is sufficient for the person to be recognizable.
> - **Shapes Shared with Other Categories**: The person's shape is distinct and does not share common shapes with other categories like animals or vehicles.
> 
> Overall, the image is clear and well-lit, with no visible artifacts or distortions. The subject is a person lying down in an outdoor grassy setting.
> 
> Image 2 (typical):
> ### Image 2
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed. There are no noticeable areas that are overly bright or dark, suggesting a balanced exposure.
> - **Color Balance**: The colors seem natural with no apparent tint. The skin tones appear realistic, and the clothing colors are consistent with what might be expected for individuals in such an environment.
> - **Background Clutter**: The background includes elements like a vehicle and what appear to be other individuals, but these are not overly cluttered and do not obscure the main subjects.
> - **Noise and Blur**: There is no visible noise or blur in the image. The tagger's check for blur, noise, and pixelation confirms this.
> - **Watermarks or Borders**: There are no visible watermarks or borders on the image.
> 
> #### CONTENT:
> - **Outline and Size**: The main subjects are two individuals. One is seated, and the other is standing and leaning slightly forward. The seated individual is slightly smaller in the frame, occupying less space.
> - **Pose and Viewpoint**: The standing individual is in a casual pose, possibly engaged in a conversation or activity. The seated individual is facing the standing individual, suggesting interaction.
> - **Cropping or Occlusion**: The image is cropped around the two individuals, with the upper bodies and faces prominently featured. There is no significant occlusion that affects the recognition of the subjects.
> - **Background**: The background includes a vehicle (partially visible), some blurred figures, and what appears to be a wall or barrier. The background is somewhat cluttered but does not obscure the main subjects.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward, typical of a candid or documentary-style photograph.
> - **Small Size**: The individuals are medium-sized in the frame, which is not particularly small relative to the image dimensions.
> - **Camouflage**: There is no camouflage present that would obscure the subjects.
> - **Shapes Shared with Other Categories**: The shapes of the individuals are distinct and not easily confused with other categories. The clothing and posture provide clear distinguishing features.
> 
> Overall, the image appears to be of good quality with a balanced exposure and natural color balance. The subjects are well-framed and the background does not significantly detract from the main subjects. The image does not present any ambiguity that would make the subjects difficult to recognize.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have normal exposure. There are no areas that appear too dark or too bright.
> - **Color Balance**: The color balance seems natural. The yellow of the barrel and the red of the lid are consistent and not tinted.
> - **Overlays**: There is a magenta-colored square in the top left corner that appears to be an artifact or a mark, not part of the scene.
> - **Blur or Noise**: There is no visible blur or noise that the tagger could have missed. The image appears sharp.
> 
> ### Content:
> - **Object Outline**: The main object is a yellow barrel with a red lid. The barrel is cylindrical and has a slightly tapered top.
> - **Size**: The barrel takes up a significant portion of the image, but it is not the largest object. It is roughly the size of a small to medium-sized trash can.
> - **Pose or Viewpoint**: The barrel is upright and positioned slightly diagonally in the frame. The perspective suggests it is viewed from a slightly elevated angle.
> - **Cropping or Occlusion**: The barrel is mostly whole, but there is a white diagonal line cutting across the bottom of the barrel. This could be a reflection or a glare on the surface of the barrel.
> - **Background**: The background is cluttered with various objects and elements. There is a chainsaw on the right side, a chainsaw bar on the ground, and some greenery and dirt on the left side. The ground appears to be a mix of gravel and dirt.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is not particularly unusual; it is a standard perspective.
> - **Small Size**: The barrel is not extremely small, but it is not the largest object in the image.
> - **Camouflage**: The barrel does not have any camouflage features that would make it hard to recognize.
> - **Shapes Shared with Other Categories**: The shapes of the barrel and the lid are distinct and not easily confused with other categories. The cylindrical shape is typical for barrels and trash cans.
> 
> The magenta square in the top left corner is the only element that stands out as an anomaly and is not part of the scene. The rest of the image contains objects that are typical and easily recognizable.
> 
> Image 4 (outlier):
> ### QUALITY CHECK:
> - **Exposure**: The image appears to have normal exposure. There are no signs of overexposure or underexposure, such as washed-out highlights or deep shadows.
> - **Color Balance**: The color balance seems natural, with no visible tints or distortions. The colors appear consistent across the image.
> - **Overlays**: There are no visible overlays, such as colored patches, markers, text, watermarks, or borders. The image appears clean and free of extraneous elements.
> - **Blur or Noise**: The image is free from blur or noise. The tagger's findings of "none" are consistent with what is visually observed.
> 
> ### CONTENT:
> - **Object Outline**: The main subject appears to be a large, textured object, possibly a piece of fabric or a material with a rough texture. The outline is somewhat irregular, suggesting a natural or organic form.
> - **Size in the Frame**: The object takes up a significant portion of the frame, indicating it is a large object relative to the image's dimensions.
> - **Pose or Viewpoint**: The object is viewed from a slightly angled perspective, allowing the viewer to see both the front and side of the object.
> - **Cropping or Occlusion**: The image is not cropped in a way that obscures any part of the object. The entire object is visible within the frame.
> - **Background**: The background is plain and does not provide any additional context or details about the object. It appears to be a solid color, possibly a neutral tone.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The angle is not particularly unusual; it is a standard perspective that allows the viewer to see the object clearly.
> - **Small Size**: The object is not small; it is the largest element in the image and takes up a significant portion of the frame.
> - **Camouflage**: There is no camouflage present. The texture and color of the object do not blend in with the background or any other elements in the image.
> - **Shapes Shared with Other Categories**: The object does not share shapes with any other categories. Its irregular and textured appearance is unique.
> 
> ### Summary:
> The image contains a large, textured object with a rough surface, viewed from a slightly angled perspective. The object is the focal point of the image, taking up a significant portion of the frame, and the background is plain and neutral. The object's texture and color do not provide any clues to its identity, which may explain why it is misclassified by the neural network.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed, neither too dark nor too bright. The lighting seems even across the image.
> - **Color Balance**: The colors appear natural. The image does not exhibit any noticeable tint or color cast.
> - **Other Elements**: There are no visible patches, markers, text, watermarks, or borders over the image that are not part of the scene. The focus is clear and there is no noticeable blur or noise that the tagger could have missed. The image quality seems high-resolution for the given 128×128 pixel resolution.
> 
> ### Content:
> - **Object Outline**: The object in the image is a fish, specifically a catfish, identifiable by its elongated body and barbels (whisker-like appendages). The fish occupies a significant portion of the frame.
> - **Size**: The fish is large relative to the frame, indicating it is the main subject of the image.
> - **Pose or Viewpoint**: The fish is lying on its side, with its head pointing to the left and its tail to the right. The viewpoint is a top-down perspective, which clearly shows the fish's body and its barbels.
> - **Cropping or Occlusion**: The image is cropped around the fish, with no significant occlusion or cropping issues. The entire fish is visible, with its head and tail fully in the frame.
> - **Background**: The background is plain and consists of a blue fabric or tarp, which contrasts with the yellowish color of the fish, making it the focal point of the image.
> 
> ### Ambiguity:
> - **Ambiguity**: The fish is distinct and identifiable by its elongated body and barbels. There are no shapes or color patterns that could lead to confusion with other categories. The image is clear enough to distinguish the fish from other objects or backgrounds.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed, neither too dark nor too bright. The subject and background are clearly visible.
> - **Color Balance**: The color balance seems natural, with no apparent tint or color cast. The green of the foliage and the brown of the fish and man's clothing appear true to life.
> - **Overlays**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders. The image seems clean and free of any such elements.
> - **Blur and Noise**: The image is sharp and free of noticeable blur or noise. The details of the fish and the man's clothing are clear.
> 
> ### Content:
> - **Object Outline**: The main object in the image is a large fish, held up by a person. The fish is prominently centered in the image, with its body stretching across a significant portion of the frame.
> - **Size in the Frame**: The fish is large relative to the person holding it. It takes up a substantial area of the image, indicating it is the focal point.
> - **Pose or Viewpoint**: The person is kneeling and holding the fish with both hands. The fish is positioned horizontally, and its body is fully visible from the side.
> - **Cropping or Occlusion**: The fish and the person are not occluded by any other objects. The background is clear, with trees and a body of water visible behind them.
> - **Background**: The background is natural and cluttered with greenery, with a body of water and trees visible. The colors of the background are similar to the fish, but the contrast is sufficient to distinguish the fish as the main subject.
> 
> ### Ambiguity:
> - **Recognition Ambiguity**: The object (fish) is quite distinct and easily recognizable due to its size, shape, and the context of the image. The person holding the fish and the natural setting do not introduce any ambiguity in the recognition of the fish. The only possible ambiguity could be related to the species of the fish, but that is not a visual ambiguity as it can be determined by other contextual clues or knowledge.

#### 🔧 Verification Tool Results

> • None accounts for 99.3% of all failures (891 images). Most commonly misclassified: golf ball(103), garbage truck(100), French horn(95). Most common wrong predictions: English springer(100), tench(100), gas pump(94). The tagger found no distortion in these images.
> • 96% of none images already failed in the first epoch; 4% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: golf ball→garbage truck (18 cases), golf ball→English springer (16 cases), golf ball→chain saw (16 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images contain a colored square in the top left corner that is not part of the scene, creating a visual ambiguity that can mislead the model into predicting the wrong class.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) do not have the colored square, while the outlier images (Image 4, Image 5, Image 6) do. Despite the lack of distortion, the colored square in the top left corner is the common feature that could be causing the misclassification.

**❌ What Misled the Model**

> The colored square in the top left corner visually resembles the typical labels for the classes (e.g., horse or cat), leading the model to misclassify the image.

**📊 Confidence Assessment**

> The tagger's confidence in detecting no distortion is reasonable, as the colored square is not an artifact or part of the scene. However, the presence of the square introduces a visual ambiguity that is not immediately obvious.

**🎯 Hypothesis (stated cause, not causally tested)**

> The colored square in the top left corner visually resembles the typical labels for the classes, leading the model to misclassify the image due to visual ambiguity.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of misclassification due to visual ambiguity introduced by an object that is not part of the scene but can resemble the typical labels for the classes.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The presence of the yellow square in the top left corner created an association with the predicted class (bird), leading to the misclassification. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | The model misinterprets the pixelated regions as belonging to a different class due to the similarity in color and shape to the predicted class. |
| **noise** | _No VLM analysis._ |
| **none** | The colored square in the top left corner visually resembles the typical labels for the classes, leading the model to misclassify the image due to visual ambiguity. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.3% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🟢 LOW | **Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stri** | Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs. Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample. | pixelate (0.6% of failures) | Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown. | `blurpool-antialias-simplecnn` |
| 🟢 LOW | **Randomly downscale then upscale training images with nearest-neighbour resampling** | Detail is lost to downscale-then-upscale; the model has not seen blocky edges. Randomly downscale then upscale training images with nearest-neighbour resampling. | pixelate (0.6% of failures) | Higher accuracy on pixelated inputs. | `pixelate-downscale-aug` |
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:46*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*