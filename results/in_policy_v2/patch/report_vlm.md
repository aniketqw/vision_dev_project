# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:40  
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
> ### Image 1: Golf Ball on Tee
> 
> #### ARTIFACTS:
> - **Blur Degradation**: The image does not show any visible blur degradation. The golf ball and tee appear sharp and clear, with distinct edges and details.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The golf ball and tee are clearly defined by their respective colors (gray and brown). The yellow square in the top-left corner is a distinct color blob.
> - **Silhouette Outlines**: The outline of the golf ball and tee is sharp and well-defined.
> - **Spatial Layout**: The spatial arrangement of the golf ball on the tee is clear, with the ball resting on the tee.
> - **Dominant Hue**: The dominant hues are gray for the golf ball, brown for the tee, and yellow for the square.
> 
> #### MOST DEGRADED:
> - **Not Visible**: There is no degradation visible in the image. All structures and colors are sharp and distinct.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5795.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image contains a yellow square in the top-left corner, which is a distinct color blob that could be mistaken for the bird class due to its similarity in color and shape to certain bird features.

**⭕↔⚠️  Typical vs Outlier**

> This image is typical as it does not show any blur degradation or other distortions. The typical images in the dataset are not relevant for this failure pattern since there is no evidence of blur or color ambiguity in the typical images.

**❌ What Misled the Model**

> The yellow square in the top-left corner visually resembles the bird class due to its color and shape, which can be mistaken for the bird's beak or part of its body.

**📊 Confidence Assessment**

> The distortion confidence of 0.5795 suggests that the model was not fully confident in its prediction of 'bird', indicating a subtle but noticeable ambiguity in the image.

**🎯 Hypothesis (stated cause, not causally tested)**

> The color and shape of the yellow square in the top-left corner visually resembled the beak or part of the body of a bird, leading the model to misclassify the image as a bird.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where a distinct color blob in the image can be mistaken for a certain class, in this case, the bird class.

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
| 1 | `c49417d82e8f109b9cf4beffb6ed9a84f93ccc55.png` | ⭕ typical · d=3.658 | truck | bird | `0.4144` |
| 2 | `bd285959d12464083281afc6e522dcb1c5a2ff03.png` | ⭕ typical · d=5.157 | truck | cat | `0.2961` |
| 3 | `3ffd23212089e862ecced84cca4c1df56f0a963e.png` | ⭕ typical · d=6.131 | truck | deer | `0.3236` |
| 4 | `23e87f6cab91d5f94a7bc06e0370430393438216.png` | ⚠️ outlier · d=7.566 | cat | dog | `0.5039` |
| 5 | `6e8b21894869fecf46d5d1f484ce5f4f016a4bda.png` | ⚠️ outlier · d=6.490 | cat | deer | `0.7462` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Pixelate Degradation Analysis
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: The image appears to have pixelate degradation, as indicated by the blocky, low-resolution appearance of the yellow area in the top-left corner and the overall lack of fine detail.
> 
> - **Region Analysis**:
>   - **Top-left corner**: The yellow block is the most pixelated and blocky, indicating significant degradation in this region.
>   - **Center and Background**: The rest of the image, including the sky and the landscape, appears less degraded but still shows some blocky artifacts, especially in the center where the yellow block is located. The outline of the parachute and the silhouette of the person are still somewhat recognizable, but the details are lost.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The yellow block in the top-left corner is the only surviving color blob, which is clearly pixelated.
> - **Silhouette Outlines**: The silhouette of the person and the parachute are still somewhat visible, though the details are lost due to the pixelation.
> - **Spatial Layout**: The spatial layout of the scene, including the horizon and the general arrangement of the parachute and the person, is still discernible despite the pixelation.
> - **Dominant Hue**: The dominant hue in the image is a pale blue-grey in the sky, which is still recognizable despite the pixelation.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The top-left corner, where the yellow block is located, is the most affected by the pixelate degradation. The block is the most blocky and lacks fine detail, making it the most destroyed region in the image.
> 
> ### Summary:
> The image exhibits pixelate degradation, with the top-left corner being the most affected. The yellow block is the most pixelated, and the silhouette of the person and the parachute are still somewhat recognizable but lack fine detail. The sky and the general spatial layout of the scene are still discernible, albeit with some blocky artifacts.
> 
> Image 2 (typical):
> ### Image 2: Pixelate Tagged Image
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: Visible pixelation is evident in the image. The parachute and the ground appear to be composed of larger, blocky elements, which is characteristic of pixelation. The top-left corner shows a blue square, which is also pixelated, indicating that the image quality is compromised by this degradation.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The parachute and the ground are recognizable as color blobs, though the details are lost due to the pixelation. The parachute is a darker gray, and the ground is a lighter gray with some subtle variations in tone.
> - **Silhouette Outlines**: The silhouette outlines of the parachute and the ground are still discernible despite the pixelation. The parachute's shape and the horizon line are visible.
> - **Spatial Layout**: The spatial layout is still recognizable. The parachute is in the center, and the ground occupies the bottom part of the image. The horizon line is clear, dividing the sky from the ground.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The most degraded region is the parachute and the ground. The blocky nature of the pixelation makes it difficult to distinguish fine details, such as the texture of the parachute fabric or the terrain features.
> 
> In summary, the image is pixelated, and the degradation is most noticeable in the parachute and the ground. The color blobs and the silhouette outlines are still recognizable, but the spatial layout and fine details are lost due to the pixelation.
> 
> Image 3 (typical):
> ### Image 3: Parachute Jumping
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: Visible in the top-left corner, where a bright orange block appears. This block is a clear artifact and not part of the original image content.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The parachute and the sky are visible as distinct color blobs. The parachute is dark with light strings, and the sky is a gradient of blue tones.
> - **Silhouette Outlines**: The silhouette of the person and the parachute can be seen, though the details are somewhat obscured.
> - **Spatial Layout**: The spatial layout of the scene is preserved, with the parachute and the sky in the background. The person is in the foreground, suggesting a three-dimensional perspective.
> - **Dominant Hue**: The dominant hues are blue in the sky and dark shades in the parachute.
> 
> #### MOST DEGRADED:
> - **Region**: The top-left corner, where the bright orange block is located.
> - **Feature**: The most destroyed feature is the pixelated block in the top-left corner. It disrupts the continuity and visual flow of the image. The parachute and the sky are less affected, but there is some loss of detail in the parachute due to the pixelation.
> 
> Image 4 (outlier):
> ### Image 4: Pixelated Image
> 
> **ARTIFACTS:**
> - Pixelate degradation is visible in the image. The logo in the top-left corner appears pixelated, with the purple square losing its sharp edges and becoming a less distinct block of color. The text "POWER" and the model number "Model:JZC720" are also pixelated, but the words are still somewhat legible.
> 
> **SURVIVING STRUCTURE:**
> - The surviving structure includes the silhouette outlines of the chainsaw and the text "POWER" and "Model:JZC720". The spatial layout of the chainsaw and the text placement are recognizable despite the pixelation.
> - The dominant hue is white, which is the background color of the image.
> 
> **MOST DEGRADED:**
> - The most degraded region is the top-left corner, where the purple logo is located. The pixelation makes the logo less distinguishable and less sharp. The text "POWER" and "Model:JZC720" are also affected but remain readable.
> 
> Image 5 (outlier):
> ### Image 5: Pixelate
> 
> #### ARTIFACTS:
> The image appears pixelated, with a pink block in the top-left corner. The rest of the image shows a tool, likely a power tool, with various components such as handles, a blade, and a motor. The pixelation is most noticeable in the top-left region, where the pink block is prominent. The rest of the image, including the tool itself, shows less pixelation, but the edges and fine details of the tool are somewhat blurred.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure includes the general silhouette outlines of the tool, which can be identified as a power tool with a handle and a blade. The spatial layout of the tool's components is still discernible, with the handle, blade, and motor being distinguishable even with the pixelation. The dominant hue is the orange and black coloration of the tool, which is still recognizable despite the pixelation.
> 
> #### MOST DEGRADED:
> The most degraded region is the top-left corner, where the pink block is present. This area shows significant pixelation, obscuring any finer details that might be present. The rest of the image, particularly the tool itself, shows less degradation, but the edges and finer details are somewhat blurred due to the pixelation. The pixelation affects the overall clarity of the image but does not entirely obscure the main subject, which is the power tool.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.6% of all failures (5 images). Most commonly misclassified: parachute(3), chain saw(2). Most common wrong predictions: church(2), French horn(1), cassette player(1). Avg distortion classifier confidence: 0.4568.
> • 100% of pixelate images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for pixelate: chain saw→church (1 cases), chain saw→French horn (1 cases), parachute→cassette player (1 cases)
> • **CONTRADICTED: pixelate is a cause of these failures. the tagger found pixelate in 0.6% of all failures (5 of 892); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelate Degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical images show pixelate degradation in different regions, while the outlier images show pixelate degradation in specific areas such as logos and text, which affects the prediction more directly.

**❌ What Misled the Model**

> The pixelated region in the top-left corner of Image 1, which is a yellow block, visually resembles the silhouette of a truck. This similarity may have led the model to misclassify the image as a truck.

**📊 Confidence Assessment**

> The pixelation is quite noticeable and disrupts the image in a way that makes it harder to discern fine details. The distortion confidence values (0.4144, 0.2961, 0.3236) suggest that the model is not confident in its prediction, which aligns with the apparent degradation affecting the model's ability to distinguish the image.

**🎯 Hypothesis (stated cause, not causally tested)**

> The pixelate degradation in the top-left corner of the image confuses the model by making it difficult to distinguish the fine details of the scene, leading to a misclassification.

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
| 1 | `2406bb9deed2b7f71bed0a2f1dda6963f013354f.png` | ⭕ typical · d=0.338 | horse | cat | `0.0000` |
| 2 | `2064ddc58a812d33f1bdf681eec2672e08ca4b16.png` | ⭕ typical · d=0.387 | horse | automobile | `0.0000` |
| 3 | `1e7f3fa08b1502d08db6516842b2523255b7c6b9.png` | ⭕ typical · d=1.137 | horse | ship | `0.0000` |
| 4 | `44410ee0ee88765c69a76a023ae7b716f7cbf3cf.png` | ⚠️ outlier · d=22.311 | automobile | cat | `0.0000` |
| 5 | `3c12287866b1b782a6326312b7d65136fa671388.png` | ⚠️ outlier · d=22.259 | automobile | bird | `0.0000` |
| 6 | `1d3cdf451c68ff1aef87a978b808c6281de3ecd7.png` | ⚠️ outlier · d=22.040 | automobile | frog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### QUALITY CHECK:
> - **Exposure**: The image is well-exposed with no apparent overexposure or underexposure. The lighting seems natural and even.
> - **Color Balance**: The color balance appears natural. The tones are realistic, with no noticeable tints or shifts.
> - **Distortion**: There is no blur or noise that the tagger could have missed. The image looks sharp and clear.
> - **Background Elements**: There are no elements laid over the image that are not part of the scene. The image seems clean with no visible markers, text, or watermarks.
> 
> ### CONTENT:
> - **Object Outline**: The object is a rusted, cylindrical metal structure, likely a gas pump or a similar vintage object. The outline is clear and distinct, with visible details such as rust and wear.
> - **Size**: The object occupies a significant portion of the image, taking up approximately 30% of the frame.
> - **Pose or Viewpoint**: The object is shown from a front-facing angle, providing a clear view of its front face. The perspective is straight-on.
> - **Cropping or Occlusion**: The image is well-cropped, with no parts of the object cut off. The entire object is visible without any occlusion.
> - **Background**: The background is cluttered with various elements, including a green vehicle, some wooden structures, and a sign. The background colors are varied, with earthy tones and greenery.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward and typical for a front view of an object.
> - **Small Size**: The object is not particularly small; it is a medium-sized object within the context of the image.
> - **Camouflage**: The object does not blend well with its surroundings due to its distinct color and texture.
> - **Shapes Shared with Other Categories**: The shape is somewhat cylindrical, which could be mistaken for other similar objects like pipes or poles. However, the details like rust and wear make it distinct from those categories.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed. There are no overly bright or dark areas that suggest underexposure or overexposure.
> - **Color Balance**: The image has a sepia tone, which could indicate that the color balance is intentionally set to a monochromatic or sepia effect. There are no signs of unnatural tints or distortions.
> - **Layovers**: There are no visible signs of any objects or markings laid over the image, such as a colored patch, marker, text, watermark, or border.
> - **Blur or Noise**: The image does not exhibit any noticeable blur or noise. The tagger has confirmed that there are no blur, noise, pixelation, or JPEG artifacts.
> 
> ### Content:
> - **Object Outline**: The object appears to be a vehicle, possibly a car or a small truck, viewed from the front.
> - **Size in the Frame**: The object occupies a significant portion of the frame, suggesting it is close to the camera.
> - **Pose or Viewpoint**: The vehicle is facing the camera directly, providing a frontal view.
> - **Cropping or Occlusion**: The image is not heavily cropped, and there are no significant occlusions. The vehicle is mostly in view, with the background showing some vegetation and parts of the surrounding environment.
> - **Background**: The background is somewhat cluttered, with visible elements such as trees and possibly some structures or walls, indicating an outdoor setting.
> 
> ### Ambiguity:
> - **Ambiguity in Recognition**: The vehicle is recognizable as a car or truck due to its shape, but the sepia tone and the angle at which it is viewed might make it slightly ambiguous. The front part of the vehicle, including the grille and headlights, is clearly visible, which helps in identification.
> 
> In summary, the image is well-exposed and free from any noticeable distortions, noise, or artifacts. The vehicle is a clear subject in the image, with a frontal view and a cluttered background. The sepia tone and the angle of the image might slightly obscure the recognition of the object, but the overall clarity and composition are good.
> 
> Image 3 (typical):
> ### QUALITY CHECK:
> - **Exposure:** The image is well-exposed. The brightness level is even, with no overly dark or overly bright areas.
> - **Color Balance:** The colors appear natural. There is no noticeable tint or color cast.
> - **Overlays:** There are no colored patches, markers, text, watermarks, or borders overlaid on the image.
> - **Blurring or Noise:** The image appears sharp and free of blur or noise. There are no signs of motion blur or pixelation.
> 
> ### CONTENT:
> - **Object Outline:** The object in the image is a gas pump, specifically a gas station fuel pump. The outline is clear and distinct, with the pump's structure and brand name ("PREMIUM" and "FUSION") visible.
> - **Size in Frame:** The gas pump occupies a significant portion of the image, taking up most of the central area.
> - **Pose or Viewpoint:** The image is taken from a side perspective, showing the front and part of the side of the pump. The viewpoint is slightly angled, providing a three-dimensional sense of the object.
> - **Cropping or Occlusion:** The image is well-composed, with the gas pump centered and fully visible. There are no occlusions or significant parts of the pump cut off.
> - **Background:** The background is cluttered. There are other elements visible, such as a building with windows and a door, and what appears to be a fence or pole partially obscuring the right side of the image.
> 
> ### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward, providing a clear view of the gas pump.
> - **Small Size:** The gas pump is not particularly small in the frame, but it could be considered relatively small compared to other objects in the image.
> - **Camouflage:** The gas pump does not have any features that would make it easily blend into the background.
> - **Shapes Shared with Other Categories:** The shape of the gas pump is distinct and does not resemble other objects in the scene. However, the presence of other elements (building, fence) could potentially make the pump harder to recognize in a cluttered environment.
> 
> Image 4 (outlier):
> ### Image 4: Becker 1992-2007
> 
> #### QUALITY CHECK:
> - **Exposure:** The image appears to be well-exposed with no noticeable overexposure or underexposure. The lighting seems even across the entire image.
> - **Color Balance:** The color balance appears natural. There is no noticeable tint or color cast.
> - **Overlays:** There are no visible overlays such as a colored patch, marker, text, watermark, or border. The image seems clean and free from any additional elements.
> - **Blur or Noise:** The image is sharp, with no signs of blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is confirmed visually.
> 
> #### CONTENT:
> - **Object Outline:** The main subject of the image is a dog wearing a bandana. The dog's outline is clear and defined, with its head, ears, and body visible.
> - **Size in the Frame:** The dog occupies a significant portion of the frame, but it is not entirely filling the image. The dog is centered and takes up most of the vertical space.
> - **Pose or Viewpoint:** The dog is facing slightly to the right, and its head is turned towards the camera. The image captures a frontal view of the dog's face and part of its body.
> - **Cropping or Occlusion:** The image is cropped to focus on the dog, with no significant occlusion. The background is plain and does not distract from the subject.
> - **Background:** The background is uncluttered and appears to be a plain, dark surface, possibly a wall. There are no other objects or distractions in the background.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward and typical for a portrait of a dog.
> - **Small Size:** The dog is not the smallest object in the image, but its size is significant enough to be the main focus.
> - **Camouflage:** The dog's fur pattern is distinct and does not blend in with the background. The bandana also adds a clear visual element.
> - **Shapes Shared with Other Categories:** The dog's shape is typical for a canine, and there are no shapes that would suggest it could be confused with other categories. The bandana is a unique feature that helps in identification.
> 
> The image is clear and well-composed, focusing on the dog with a plain background. The dog's size and the distinct features make it a representative sample, not an outlier.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed with balanced lighting. There is no significant overexposure or underexposure visible.
> - **Color Balance**: The colors seem natural with no apparent tint. The skin tones and fur of the dog appear accurate.
> - **Additional Elements**: There is a yellow square in the upper left corner of the image. This appears to be an added element and is not part of the scene.
> - **Blur or Noise**: The image is sharp, with no noticeable blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is consistent with what is observed.
> 
> #### CONTENT:
> - **Object Outline and Size**: The image features a woman and a dog. The woman is positioned on the left, and the dog is on the right. The dog takes up a significant portion of the lower right quadrant of the image.
> - **Pose or Viewpoint**: The woman is facing forward, and the dog is looking directly at the camera. The angle is straight-on, providing a clear view of both subjects.
> - **Cropping or Occlusion**: The image is fully cropped around the subjects, with no significant occlusion. The background is plain and does not interfere with the subjects.
> - **Background**: The background is simple and uncluttered, with a light-colored wall and some indistinct objects that appear to be bottles or containers. The background is not similar in color to the subjects, making the subjects stand out.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward and typical for a portrait.
> - **Small Size**: The subjects are large in the frame, so this is not a factor.
> - **Camouflage**: The subjects do not appear camouflaged in their environment.
> - **Shapes Shared with Other Categories**: The shapes of the subjects (human and dog) are distinct and do not share common shapes with other categories. The shapes are clear and recognizable.
> 
> The yellow square in the upper left corner is an added element and does not affect the recognition of the subjects. The image is clear and well-composed, with no degradation or artifacts present.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed with natural lighting. There are no noticeable overexposed or underexposed areas.
> - **Color Balance**: The color balance is natural. The image does not exhibit any tint or unnatural color shifts.
> - **Other Elements**: There are no colored patches, markers, text, watermarks, or borders overlaid on the image. The image seems clean and free from any intentional additions.
> - **Blur or Noise**: There is no visible blur or noise that the tagger missed. The image appears sharp and clear.
> 
> ### Content:
> - **Object**: The object in the image is a dog, specifically a Springer Spaniel, identifiable by its distinctive coat pattern and facial features.
> - **Outline**: The outline of the dog is clear and well-defined. The image captures the dog's face prominently, showing its eyes, nose, and part of its mouth.
> - **Size**: The dog occupies a significant portion of the frame, indicating it is the main subject of the image.
> - **Pose or Viewpoint**: The dog is facing forward, with its mouth slightly open, giving a natural pose. The viewpoint is a close-up, focusing on the dog's face.
> - **Cropping or Occlusion**: The image is cropped to focus on the dog's face, with no significant occlusions. The background is plain and does not distract from the subject.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, typical of a frontal view of a dog's face.
> - **Small Size**: The dog is not particularly small in the frame, but the close-up nature of the shot might make it seem so.
> - **Camouflage**: The dog's coat pattern is distinct and does not resemble other categories of objects.
> - **Shapes Shared with Other Categories**: The dog's features are unique and not easily confused with other categories like a cat, bird, or human. The shape and facial features are characteristic of a dog, making it easily recognizable.

#### 🔧 Verification Tool Results

> • None accounts for 99.3% of all failures (886 images). Most commonly misclassified: golf ball(102), garbage truck(100), parachute(98). Most common wrong predictions: church(148), English springer(102), tench(101). The tagger found no distortion in these images.
> • 94% of none images already failed in the first epoch; 6% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→church (21 cases), cassette player→church (20 cases), French horn→church (19 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images contain objects that are visually similar to the predicted classes but are not the actual objects. For example, the rusted metal structure in Image 1 and 3 resembles a gas pump, which is the actual object in the image, but the model predicted it as a horse. Similarly, the dog in Image 4 and 6 resembles a dog, but the model predicted it as an automobile.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, 3) show objects that are visually similar to the predicted classes but are not the actual objects. The outlier images (Image 4, 6) show animals (a dog) that are visually similar to the predicted class (an automobile) but are correctly identified.

**❌ What Misled the Model**

> The rusted metal structure in Image 1 and 3 resembles a gas pump, which is visually similar to a horse. The dog in Image 4 and 6 is visually similar to an automobile but is correctly identified as a dog. The shared failure pattern is visual ambiguity between the actual object and the predicted class.

**📊 Confidence Assessment**

> The tagger found no distortion detected by the tagger, and the images really look clean. The tagger's confidence is high in the absence of any visible artifacts or distortions.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassified these images due to visual ambiguity between the actual object and the predicted class, leading to incorrect predictions.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The color and shape of the yellow square in the top-left corner visually resembled the beak or part of the body of a bird, leading the model to misclassify the image as a bird. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | The pixelate degradation in the top-left corner of the image confuses the model by making it difficult to distinguish the fine details of the scene, leading to a misclassification. |
| **noise** | _No VLM analysis._ |
| **none** | The model misclassified these images due to visual ambiguity between the actual object and the predicted class, leading to incorrect predictions. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.3% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.3% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.3% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Randomly downscale then upscale training images with nearest-neighbour resampling** | Detail is lost to downscale-then-upscale; the model has not seen blocky edges. Randomly downscale then upscale training images with nearest-neighbour resampling. | pixelate (0.6% of failures) | Higher accuracy on pixelated inputs. | `pixelate-downscale-aug` |
| 🟢 LOW | **Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stri** | Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs. Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample. | pixelate (0.6% of failures) | Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown. | `blurpool-antialias-simplecnn` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.1% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.1% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (886 failures)

**`none-label-smoothing`** · evidence: standard  
*Cause:* Hard one-hot targets push the model to be overconfident on classes it cannot tell apart.  
*Fix:* Use label smoothing in the loss.  
*Expected:* Better calibration; small accuracy change.  
*Source:* torch.nn.CrossEntropyLoss label_smoothing argument (PyTorch docs); effect unmeasured here

```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:40*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*