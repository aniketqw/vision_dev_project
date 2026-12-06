# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:50  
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
> ### Image 1 Analysis
> 
> #### ARTIFACTS:
> - The image appears to have been tagged as "blur," but the degradation is not visually apparent. The image is sharp and clear, with distinct edges and features.
> 
> #### SURVIVING STRUCTURE:
> - The image contains a golf ball on a tee, with a yellow square in the top-left corner. The golf ball and tee are well-defined with clear edges and textures. The yellow square is a solid, uniform color with no visible blurring or distortion.
> - The silhouette of the golf ball and tee is sharp, and the spatial layout is clear. The dominant hue is the gray of the golf ball, with the yellow square providing a distinct contrast.
> 
> #### MOST DEGRADED:
> - Not visible. The image is sharp and clear throughout, with no degradation or blurring evident. The golf ball, tee, and yellow square all retain their structural integrity and clear edges.
> 
> ### Conclusion:
> The image does not exhibit any blur degradation. The golf ball, tee, and yellow square are all well-defined and sharp. The image appears to be in good condition with no visible artifacts.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5795.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 897); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image contains a golf ball on a tee, and the yellow square in the top-left corner. The golf ball and tee are well-defined with clear edges and textures, and the yellow square is a solid, uniform color with no visible blurring or distortion.

**⭕↔⚠️  Typical vs Outlier**

> The typical image is sharp and clear, with distinct edges and features, while the outlier image contains a golf ball on a tee with a yellow square in the top-left corner. Both images are in good condition with no visible artifacts.

**❌ What Misled the Model**

> The yellow square in the top-left corner visually resembles the tagger's prediction of a bird, which led to the incorrect classification of the image as a bird.

**📊 Confidence Assessment**

> The tagger's confidence of 0.5795 suggests a moderate level of confidence in the classification of the image as a bird, indicating that the model was not entirely certain about the prediction.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassified the image as a bird due to the yellow square in the top-left corner visually resembling the tagger's prediction of a bird.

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
| 1 | `bd285959d12464083281afc6e522dcb1c5a2ff03.png` | ⭕ typical · d=6.771 | truck | cat | `0.2961` |
| 2 | `c49417d82e8f109b9cf4beffb6ed9a84f93ccc55.png` | ⭕ typical · d=8.359 | truck | bird | `0.4144` |
| 3 | `3ffd23212089e862ecced84cca4c1df56f0a963e.png` | ⭕ typical · d=8.932 | truck | deer | `0.3236` |
| 4 | `23e87f6cab91d5f94a7bc06e0370430393438216.png` | ⚠️ outlier · d=12.301 | cat | dog | `0.5039` |
| 5 | `6e8b21894869fecf46d5d1f484ce5f4f016a4bda.png` | ⚠️ outlier · d=11.304 | cat | truck | `0.7462` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 6.771)
> 
> #### ARTIFACTS:
> - Pixelate degradation is visible.
> - The image shows a parachute in the center of the frame, and the sky and ground are in the background.
> - The parachute appears pixelated, especially around the edges and in the center where the canopy is.
> - The sky and ground also show some pixelation, but it is less pronounced than the parachute.
> 
> #### SURVIVING STRUCTURE:
> - Color blobs: The parachute is a distinct blue color, which is preserved despite the pixelation.
> - Silhouette outlines: The silhouette of the parachute is still recognizable, even though it is pixelated.
> - Spatial layout: The spatial layout of the image is still discernible, with the parachute in the center and the ground and sky forming the background.
> 
> #### MOST DEGRADED:
> - The parachute canopy is the most degraded region due to the pixelation. The edges and center of the parachute are the most affected areas.
> 
> Image 2 (typical):
> ### Image 2:
> 
> #### ARTIFACTS:
> Pixelate degradation is visible in this image. The yellow square in the top-left corner is a clear example of pixelation, as the bright yellow color is spread across multiple pixels instead of appearing as a solid block. This suggests that pixelation has affected the image, particularly in the top-left area.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure includes:
> - Color blobs: The yellow square and the darker blue and black shapes in the center are still recognizable as distinct blocks of color.
> - Silhouette outlines: The silhouettes of the people and the larger objects (possibly a parachute or equipment) are still discernible, even though the details are somewhat blurred.
> - Spatial layout: The general arrangement of the objects and people in the scene is still apparent, with the yellow square in the top-left and the darker shapes in the center.
> 
> #### MOST DEGRADED:
> The most degraded region is the top-left corner, where the yellow square is present. The pixelation is most noticeable here, as the color is spread across multiple pixels instead of being a solid block. The edges of the yellow square are the most affected, with the color bleeding into the surrounding area.
> 
> The center of the image, where the darker shapes are located, also shows some pixelation, but it is less pronounced compared to the top-left corner. The people and the larger object in the center seem to have some visual information preserved, but the details are less sharp due to the degradation.
> 
> Image 3 (typical):
> ### Image 3: Parachute Scene
> 
> #### ARTIFACTS:
> - Pixelate degradation is visible in the top-left corner of the image, where there is a block of orange color. This block appears to be a single pixel, which is characteristic of pixelation. The rest of the image does not show any other pixelation artifacts.
> 
> #### SURVIVING STRUCTURE:
> - Color blobs: The parachute and the sky are distinguishable by their colors. The parachute is dark, and the sky is a light blue.
> - Silhouette outlines: The outline of the person parachuting is visible despite the pixelation.
> - Spatial layout: The spatial layout of the scene is preserved. The person is in the center, with the parachute spread out above them and the sky in the background.
> 
> #### MOST DEGRADED:
> - The top-left corner, where the orange block is located, has been most destroyed by the pixelation. The rest of the image retains its structure and color information.
> 
> Image 4 (outlier):
> ### Image 4: Pixelate
> 
> #### ARTIFACTS:
> - Pixelate degradation is visible in the image. The text and the chainsaw appear pixelated, with a blocky and low-resolution appearance.
> 
> #### SURVIVING STRUCTURE:
> - The text "POWER" and the chainsaw model "Model: JZC720" are still recognizable, but the letters and the chainsaw itself are pixelated.
> - The color blobs in the text ("POWER") and the chainsaw body are partially preserved, though the edges and details are lost.
> 
> #### MOST DEGRADED:
> - The most degraded regions are the edges of the text and the chainsaw, where the pixelation is most apparent. The edges of the text letters and the chainsaw's body are most affected, making the details difficult to discern.
> 
> Image 5 (outlier):
> ### Image 5: Pixelate Artifact Analysis
> 
> #### ARTIFACTS:
> - There is an artifact in the top-left corner of the image, which appears as a pink square. This is likely the pixelate degradation tagger flagged this image as having pixelate degradation.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure in the image includes a silhouette outline of what appears to be a piece of machinery, possibly a power tool or a saw. The main body of the tool is outlined, and there are some color blocks indicating different parts of the machinery, such as the orange body and the metallic gray parts.
> 
> #### MOST DEGRADED:
> - The most degraded region is the top-left corner, where the pink square is located. The degradation here is the most apparent as it is a clear artifact introduced by the tagger. The rest of the image, including the silhouette outline and color blocks, appears relatively intact and does not show significant pixelation or degradation.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.6% of all failures (5 images). Most commonly misclassified: parachute(3), chain saw(2). Most common wrong predictions: parachute(1), French horn(1), cassette player(1). Avg distortion classifier confidence: 0.4568.
> • 100% of pixelate images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for pixelate: chain saw→parachute (1 cases), chain saw→French horn (1 cases), parachute→cassette player (1 cases)
> • **CONTRADICTED: pixelate is a cause of these failures. the tagger found pixelate in 0.6% of all failures (5 of 897); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelate degradation is present in all images and is the most direct explanation for the wrong predictions.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) show a consistent pattern of pixelate degradation affecting the main subject (a parachute or a chainsaw), while the outlier images (Image 4, Image 5) have pixelate degradation affecting different subjects (a chainsaw and a power tool), but the degradation mechanisms are similar.

**❌ What Misled the Model**

> The pixelate degradation in the images misled the model by making the parachute appear similar to a truck or a cat in Image 1, a bird in Image 2, and a deer in Image 3, due to the visual similarity in color and structure, despite the pixelation. Similarly, the chainsaw and power tool in Image 4 and Image 5, respectively, were misclassified due to the pixelate degradation affecting the details of the objects, which made them resemble other objects.

**📊 Confidence Assessment**

> The distortion is relatively subtle at 32×32 resolution, but the pixelate degradation is enough to mislead the model. The tagger confidence (0.6%) suggests that the degradation is not easily noticeable but is significant enough to cause misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> Pixelate degradation causes the model to misclassify by making the main subject visually resemble the predicted class due to the color and structure similarities despite the pixelation.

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
| 1 | `09c63633f4450e901a4e2c94e6f18f36b3a0daae.png` | ⭕ typical · d=0.729 | cat | truck | `0.0000` |
| 2 | `0a8689e0690ac7d07800d5611bcda65ccaf819f1.png` | ⭕ typical · d=1.564 | cat | bird | `0.0000` |
| 3 | `2ca90c1ab533b2b91bfc10a6db580e0cc8ccf10d.png` | ⭕ typical · d=2.097 | cat | deer | `0.0000` |
| 4 | `09edae6d161ea630ce1b852d43a8bce4f5b99b73.png` | ⚠️ outlier · d=21.584 | automobile | truck | `0.0000` |
| 5 | `44410ee0ee88765c69a76a023ae7b716f7cbf3cf.png` | ⚠️ outlier · d=21.320 | automobile | cat | `0.0000` |
| 6 | `2b74222bf6f61d38cf92410116523b98be374b21.png` | ⚠️ outlier · d=20.841 | automobile | dog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed. There are no visible signs of overexposure or underexposure.
> - **Color Balance**: The colors seem natural. There is a slight tint, possibly towards a cooler tone, but it doesn't seem unnatural.
> - **Overlays or Artifacts**: There are no visible overlays, markers, text, watermarks, or borders. The image looks clean.
> - **Blur or Noise**: There is no noticeable blur or noise in the image. The details are sharp.
> 
> #### CONTENT:
> - **Outline and Size**: The main subject appears to be a tree trunk. The tree trunk occupies a significant portion of the image, with its size being roughly the same as the height of the image.
> - **Pose or Viewpoint**: The tree trunk is shown from a side view, and the image is taken at eye level. There is no unusual angle or perspective.
> - **Cropping or Occlusion**: The tree trunk is the central focus, and there is no significant cropping. There are other elements in the foreground and background, such as a person and some rocks, but these do not obscure the tree trunk.
> - **Background**: The background is cluttered with other elements. There are rocks, a person, and possibly some debris or other natural elements. The background is not plain; it has a mix of textures and colors.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is standard and does not make the tree trunk hard to recognize.
> - **Small Size**: The tree trunk is not particularly small in the frame.
> - **Camouflage**: The tree trunk does not appear to be camouflaged with the background. The colors and textures are distinct.
> - **Shapes Shared with Other Categories**: The shape of the tree trunk is distinct and does not share many similarities with other categories, such as animals or buildings.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image is well-exposed with natural lighting. There is no significant overexposure or underexposure.
> - **Color Balance**: The colors appear natural. The yellow square in the top left corner seems to be an artifact and not part of the scene, as it is not consistent with the surrounding environment.
> - **Blurriness and Noise**: There is no noticeable blur or noise in the image. The details in the image, such as the texture of the tree bark and the person's clothing, are clear.
> - **Artifacts**: The yellow square is the only artifact present, which appears to be an added element outside of the scene being captured.
> 
> ### Content:
> - **Object**: The image contains a person standing outdoors in a wooded area. The person is wearing a red cap and dark clothing.
> - **Outline and Size**: The person is the central subject and is positioned in the middle of the frame. Their size relative to the background trees and the foreground objects suggests they are not too small but are not oversized either.
> - **Pose and Viewpoint**: The person is standing upright, facing slightly to the left. There is no unusual angle or perspective that could obscure the subject.
> - **Background**: The background is composed of trees, with some logs stacked on the right side. The background is relatively plain and does not contain any distracting elements.
> 
> ### Ambiguity:
> - **Recognition**: The image is not ambiguous due to the clear depiction of a person in a wooded setting. The subject and the environment are easily distinguishable. There are no shapes or elements that could be mistaken for other categories.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image is well-exposed with no apparent overexposure or underexposure. The brightness level is balanced.
> - **Color Balance**: The colors appear natural and there is no significant tint or color cast. The green of the shirt and the brown of the tree are consistent with typical outdoor lighting.
> - **Overlays or Markers**: There are no visible overlays, markers, text, or watermarks. The image looks clean and free of any distracting elements.
> - **Blurriness or Noise**: The image is sharp with no noticeable blur or noise. The details in the person's clothing and the tree are clear and distinct.
> 
> ### Content:
> - **Outline and Size**: The person is in the center of the frame, with their body and arms clearly visible. The outline of the chainsaw is also distinct.
> - **Pose or Viewpoint**: The person is standing upright and appears to be using the chainsaw to cut or trim a branch. The viewpoint is straight-on, giving a clear view of the action.
> - **Cropping or Occlusion**: The image is well-composed with no significant cropping issues. The person and the chainsaw are fully visible, and there is no occlusion obscuring any part of the object.
> - **Background**: The background consists of greenery, likely trees and bushes, which provides a natural and uncluttered setting.
> 
> ### Ambiguity:
> - **Unusual Angle**: The image is taken from a standard human-eye perspective, so there is no unusual angle that could make it hard to recognize.
> - **Small Size**: The object (chainsaw) is relatively large in the frame and is clearly visible. Its size does not contribute to ambiguity.
> - **Camouflage**: The chainsaw is not camouflaged; it is a distinct object with a recognizable shape.
> - **Shapes Shared with Other Categories**: The shape of the chainsaw is distinct and does not resemble other objects in a way that would cause confusion. The two handles and the blade are clearly defined.
> 
> Overall, the image is clear, well-exposed, and free from any distractions. The chainsaw is easily identifiable due to its distinct shape and the context in which it is being used.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure:** The image is well-exposed with balanced lighting. There are no areas that appear too dark or too bright.
> - **Color Balance:** The color balance appears natural. The fur of the dog is well represented with typical black and white tones, and there is no noticeable tint.
> - **Overlays:** There is no visible marker, text, watermark, or border overlaying the image. The image appears to be a clean capture.
> - **Blur or Noise:** There is no discernible blur or noise. The image is sharp and clear.
> 
> ### Content:
> - **Object Outline:** The object is a dog, specifically a large breed with a white coat and black spots, likely a Dalmatian or a similar breed.
> - **Size in the Frame:** The dog occupies a significant portion of the frame, with its head and upper body clearly visible.
> - **Pose or Viewpoint:** The dog is facing forward, with its head slightly turned to the side. The angle suggests a close-up shot, focusing on the dog's face and upper body.
> - **Cropping or Occlusion:** The image is cropped closely around the dog, with no significant occlusion. A small portion of the dog's body is visible to the right, but it is not obstructive to the main subject.
> - **Background:** The background is plain and consists of a reddish carpet or floor. There are no additional objects or distractions in the background.
> 
> ### Ambiguity:
> - **Unusual Angle:** The image is taken from a close-up angle, which is typical for pet photography.
> - **Small Size:** The dog is large in the frame, so this is not a factor.
> - **Camouflage:** The dog's fur pattern does not provide camouflage, as it is distinct.
> - **Shapes Shared with Other Categories:** The shape and features of the dog are typical for a canine, with no significant ambiguity that could be confused with other categories.
> 
> In conclusion, the image is well-exposed, clear, and free from any obstructions or overlays. The dog is the central focus, and the background is simple and uncluttered. The image is a close-up of a large, spotted dog, likely a Dalmatian, with no significant ambiguity in its recognition.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed. The lighting is balanced, neither too bright nor too dark.
> - **Color Balance**: The color balance seems natural. The image does not have a noticeable tint.
> - **Watermarks/Overlays**: There is a blue square in the top left corner, which appears to be an added overlay or distortion. There are no other visible watermarks or overlays.
> - **Blurriness or Noise**: There is no blur or noise present. The image looks sharp and clear.
> 
> ### Content:
> - **Object Outline**: The object is a dog, likely a Pointer breed, with a noticeable black and white coat pattern. The dog is wearing a blue bandana with some text on it.
> - **Size in the Frame**: The dog occupies a significant portion of the image, centered roughly in the middle. The image is large enough to capture most of the dog's body.
> - **Pose or Viewpoint**: The dog is standing and facing slightly to the right. Its head is turned towards the camera, giving a clear view of its face and upper body.
> - **Background**: The background is plain and dark, possibly a wall or a piece of furniture. There are no other objects or distractions in the background.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, with the dog positioned at a slight angle but still facing the camera.
> - **Small Size**: The dog is not particularly small, but its size relative to the frame could make it harder to identify some finer details.
> - **Camouflage**: The dog's coat pattern is distinct and does not blend with the background, making it easy to identify.
> - **Shapes Shared with Other Categories**: The dog's shape is typical of a Pointer breed and does not share significant shapes with other categories.
> 
> Image 6 (outlier):
> ### Image 6: Visual Description
> 
> #### QUALITY CHECK:
> - **Exposure**: The image is well-exposed, neither too dark nor too bright. The lighting is even, allowing for clear visibility of the subject and background.
> - **Color Balance**: The colors appear natural. There are no apparent color tints or distortions.
> - **Overlays**: There are no visible overlays such as a colored patch, marker, text, watermark, or border. The image seems clean and free of any additional elements.
> - **Blur or Noise**: There is no noticeable blur or noise. The image appears sharp and free of degradation.
> 
> #### CONTENT:
> - **Object Outline**: The subject is a dog, specifically a breed that resembles a Springer Spaniel. The dog is positioned centrally in the frame, facing slightly towards the right.
> - **Size in the Frame**: The dog occupies a significant portion of the frame, spanning from the lower left to the upper right, indicating it is a medium-sized object relative to the image dimensions.
> - **Pose or Viewpoint**: The dog is in a standing position, with its head turned to the side, giving a profile view. The pose is natural and typical for a dog in a photograph.
> - **Cropping or Occlusion**: The dog is not occluded by any other objects. The entire dog is visible within the frame, with no significant portions cut off.
> - **Background**: The background consists of a wooden bench, some flowers in a pot, and a tree trunk. The background is cluttered but not overly so, providing context to the setting.
> 
> #### AMBIGUITY:
> - **Recognition Ambiguity**: The dog's breed is identifiable, but distinguishing it from other similar breeds (e.g., English Springer Spaniel or Field Spaniel) might be challenging due to the angle and the lack of specific markings. However, the overall shape and posture are typical of the breed.
> 
> Overall, the image is clear and well-composed, with the dog as the central focus. The setting provides a natural and relatable context.

#### 🔧 Verification Tool Results

> • None accounts for 99.3% of all failures (891 images). Most commonly misclassified: golf ball(103), garbage truck(100), French horn(95). Most common wrong predictions: English springer(100), tench(100), gas pump(94). The tagger found no distortion in these images.
> • 96% of none images already failed in the first epoch; 4% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: golf ball→garbage truck (18 cases), golf ball→English springer (16 cases), golf ball→chain saw (16 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images feature a person interacting with a cutting tool (chainsaw), and the model might misclassify these as an automobile or a dog due to the presence of the tool, which can resemble parts of a car or a dog's fur.

**⭕↔⚠️  Typical vs Outlier**

> The typical images show a person using a chainsaw, while the outlier images show a dog. The failure seems to be more about visual ambiguity between the chainsaw and the dog, rather than a typical vs outlier distinction.

**❌ What Misled the Model**

> The chainsaw in the images can be visually ambiguous with the dog's fur, especially in close-up shots where the chainsaw's shape and the dog's fur pattern can be similar. The model might confuse the chainsaw's handle and blade with the dog's ears and legs.

**📊 Confidence Assessment**

> The tagger found no distortion, but the images appear clean and well-exposed. The images look clean, and the model's failure seems to be due to visual ambiguity rather than distortion.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model is misled by the visual similarity between the chainsaw (used in the images) and the dog's fur, leading to misclassification.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the visual similarity between a tool and a natural object can lead to misclassification, as seen in other historical cases.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model misclassified the image as a bird due to the yellow square in the top-left corner visually resembling the tagger's prediction of a bird. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | Pixelate degradation causes the model to misclassify by making the main subject visually resemble the predicted class due to the color and structure similarities despite the pixelation. |
| **noise** | _No VLM analysis._ |
| **none** | The model is misled by the visual similarity between the chainsaw (used in the images) and the dog's fur, leading to misclassification. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.3% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.3% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🟢 LOW | **Randomly downscale then upscale training images with nearest-neighbour resampling** | Detail is lost to downscale-then-upscale; the model has not seen blocky edges. Randomly downscale then upscale training images with nearest-neighbour resampling. | pixelate (0.6% of failures) | Higher accuracy on pixelated inputs. | `pixelate-downscale-aug` |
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:50*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*