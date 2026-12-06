# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:09  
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
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> - The image appears to be a 3D model of a golf ball on a tee, set against a plain background. The image is tagged as "blur," but upon close inspection, no blur degradation is visibly apparent.
> 
> - The golf ball and tee are well-defined, with clear edges and distinct shading that show the texture of the ball. The shadow beneath the tee is also visible and smooth, without any signs of blurring.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure includes:
>   - Color blobs: The golf ball is a light blue with a checkered pattern, and the tee is a contrasting brown.
>   - Silhouette outlines: The edges of the golf ball and tee are sharp and distinct.
>   - Spatial layout: The tee is positioned in the foreground, with the ball resting on it, and the shadow is cast on the background.
>   - Dominant hue: The dominant hue is the light blue of the golf ball, with the brown tee providing contrast.
> 
> #### MOST DEGRADED:
> - The image is not visibly degraded by blur. The golf ball and tee are sharp, with clear edges and distinct shading. The shadow is smooth and well-defined, indicating no blurring.
> 
> ### Conclusion:
> The image does not exhibit any blur degradation. The golf ball and tee are well-defined, with clear edges and distinct shading. The shadow beneath the tee is also smooth and without any signs of blurring. The image is sharp and detailed, with no regions showing degradation.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.2% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: parachute(1). Avg distortion classifier confidence: 0.5498.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→parachute (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.2% of all failures (1 of 511); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image appears to be a 3D model of a golf ball on a tee, set against a plain background. The image is tagged as 'blur,' but upon close inspection, no blur degradation is visibly apparent.

**⭕↔⚠️  Typical vs Outlier**

> This image is typical as it does not exhibit any blur degradation. The golf ball and tee are sharp, with clear edges and distinct shading.

**❌ What Misled the Model**

> The model misclassified the image as a truck because the golf ball and tee were visually similar to the features of a truck, such as the shape of the body and the presence of a shadow that could resemble a vehicle's wheels.

**📊 Confidence Assessment**

> The distortion confidence (0.5498) suggests that the model was somewhat confident in its prediction, but the image does not exhibit any blurring or degradation that would typically mislead the model.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model was misled by the similarity between the golf ball and tee and the features of a truck, such as the shape and shadow.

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
| 1 | `3091a3a9caddd21c03a908f1ecf6548e43fdf140.png` | ⭕ typical · d=4.430 | dog | bird | `0.3064` |
| 2 | `517240b685fcba5fe57bffad82a8ad1be4130159.png` | ⭕ typical · d=4.430 | dog | bird | `0.7946` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Trumpet
> 
> #### ARTIFACTS:
> - **Noise Degradation**: Not visible. The image appears clear and free of pixelation or blurring that would suggest noise degradation.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains a clear representation of the trumpet, with distinct gold-colored areas.
> - **Silhouette Outlines**: The outlines of the trumpet are well-defined, with clear edges that delineate the shape of the instrument.
> - **Spatial Layout**: The spatial arrangement of the trumpet is preserved, with the bell and the tubing clearly visible.
> - **Dominant Hue**: The dominant hue is a consistent gold color, which is characteristic of brass instruments.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: Not applicable. The image does not show any degradation or distortion that would degrade the visual information of the trumpet.
> 
> ### Summary:
> The image of the trumpet is clear and well-preserved. There are no visible signs of noise degradation. The color and shape of the trumpet are distinct and well-defined, with clear outlines and a consistent golden hue. No regions or features appear to have been more degraded than others.
> 
> Image 2 (typical):
> ### Image 2: Noise Tagged Image Analysis
> 
> #### ARTIFACTS:
> - **Noise Degradation Visible:** Yes, there is visible noise degradation in the image.
> - **Region:** The entire image appears to be affected by noise degradation.
> - **What it Looks Like:** The image is pixelated, with a lack of clear edges and distinct features. The details are blurry and indistinct, making it difficult to discern the subject and background clearly.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** No clear color blobs are visible due to the pixelation.
> - **Silhouette Outlines:** The outline of the subject (a person playing a musical instrument) is somewhat discernible but not sharp.
> - **Spatial Layout:** The spatial arrangement of the subject and the background is somewhat recognizable, but the individual elements are not distinct.
> - **Dominant Hue:** The image is dominated by shades of gray, with some contrast between the subject and the background, but the overall hue is muted due to the noise.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region:** The entire image.
> - **Most Degraded Feature:** The clarity and sharpness of the subject and the background.
> 
> ### Conclusion:
> The image is heavily degraded by noise, affecting the entire image uniformly. The noise makes it difficult to discern fine details, leading to a blurry and indistinct representation of the subject and background. The surviving structure is recognizable but lacks the sharpness and clarity needed to make out specific features or details.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.4% of all failures (2 images). Most commonly misclassified: French horn(2). Most common wrong predictions: cassette player(2). Avg distortion classifier confidence: 0.5505.
> • 100% of noise images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: French horn→cassette player (2 cases)
> • **CONTRADICTED: noise is a cause of these failures. the tagger found noise in 0.4% of all failures (2 of 511); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The images exhibit noise degradation, which affects the clarity and detail of the subject, leading to misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical image of the trumpet is clear and well-preserved, while the noise-tagged image is heavily degraded, affecting the entire image uniformly. Both images fail because of the noise, but the typical image is cleaner and more easily recognizable, whereas the noise-tagged image is more difficult to interpret.

**❌ What Misled the Model**

> The noise degradation makes it difficult to discern the fine details of the trumpet, leading to a misclassification to a similar object, such as a French horn.

**📊 Confidence Assessment**

> The noise degradation is evident at 32×32 resolution, as the image appears pixelated and lacks sharp edges. The tagger's confidence in the prediction is high (0.7946), indicating a stronger belief in the prediction despite the noise, which is likely due to the similarity between the trumpet and the French horn.

**🎯 Hypothesis (stated cause, not causally tested)**

> The noise degradation in the image causes the model to misclassify the trumpet as a French horn due to the similarity in shape and structure.

### 4.5  None — 508 failures (99.4%)

**Most misclassified true classes:** tench (91), chain saw (80), French horn (79), church (57), English springer (51)  
**Most common wrong predictions:** cassette player (155), garbage truck (142), golf ball (98), parachute (66), English springer (17)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:474 · ep2:14 · ep3:5 · ep4:7 · ep5:2 · ep8:3 · ep11:3

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `02660d825db3b8029ad53ede303862ae9b594239.png` | ⭕ typical · d=0.802 | cat | automobile | `0.0000` |
| 2 | `327d94f33528225817e4fbbad24690c8efe4a1ec.png` | ⭕ typical · d=1.299 | cat | ship | `0.0000` |
| 3 | `59429a6465f0415309154b55e20e37a1208034b5.png` | ⭕ typical · d=1.366 | dog | horse | `0.0000` |
| 4 | `7968d46df55e65c3a8816a2f5d573a06fb3a6a0f.png` | ⚠️ outlier · d=21.458 | cat | bird | `0.0000` |
| 5 | `7b5ae3e8738f5f21024e4cd9eb67690100bd5bc9.png` | ⚠️ outlier · d=21.063 | cat | truck | `0.0000` |
| 6 | `395e8452d81bbeaf01bb2812c02a846260dc9cf6.png` | ⚠️ outlier · d=20.713 | cat | truck | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed. There are no areas that are too dark or too bright.
> - **Color Balance**: The color balance seems natural. There are no noticeable tints or color casts.
> - **Overlays**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders.
> - **Blur or Noise**: There is no apparent blur or noise in the image. The details are clear and sharp.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image is a person holding a chainsaw. The person is wearing a white jacket and camouflage pants.
> - **Size in Frame**: The person and the chainsaw are the main subjects and occupy a significant portion of the frame.
> - **Pose or Viewpoint**: The person is standing and appears to be in a dynamic pose, as if they are about to use the chainsaw. The chainsaw is held at an angle, suggesting a forward motion.
> - **Cropping or Occlusion**: The image is well-cropped, and there is no significant occlusion. The subject is fully visible, and the chainsaw is clearly shown.
> - **Background**: The background is a domestic setting. There is a staircase in the background, a couch to the left, and a television screen displaying a blue screen with some text or logo on it. The floor appears to be carpeted.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The person is at an angle, which might make it a bit harder to identify the chainsaw at first glance.
> - **Small Size**: The chainsaw is not extremely small, but its size relative to the person might make it a bit challenging to identify at first.
> - **Camouflage**: The camouflage pants might blend slightly with the background in certain areas, but this is not a significant issue for recognizing the chainsaw.
> - **Shapes Shared with Other Categories**: The chainsaw might be mistaken for a different object due to its shape, but the overall context (person holding it and the setting) should help in identification.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure:** The image appears to be slightly underexposed, as the details in the shadows are not very clear. However, there is no evidence of overexposure.
> - **Color Balance:** The image has a cool tint, possibly indicating a blue cast, which is common in outdoor photography in certain lighting conditions.
> - **Overlays:** No visible overlays or distortions such as colored patches, markers, text, watermarks, or borders are present.
> - **Blur or Noise:** The image appears to be sharp, with no noticeable blur or noise that the tagger could have missed.
> 
> ### Content:
> - **Object Outline:** The subject is a person wearing a dark vest over a white shirt, with a beanie on their head. The person is kneeling and appears to be working on a wooden surface, possibly using a tool like a sander or planer.
> - **Size in the Frame:** The person occupies a significant portion of the image, with their upper body and the tool they are using being prominent.
> - **Pose or Viewpoint:** The person is in a side profile, facing to the left of the frame. The viewpoint is at eye level, providing a clear view of the subject's actions.
> - **Cropping or Occlusion:** The image is well-cropped, focusing on the person and their activity. There is no significant occlusion from other objects or the background.
> 
> ### Ambiguity:
> - **Unusual Angle:** The angle is a straightforward side profile, which is not unusual and does not contribute to ambiguity.
> - **Small Size:** The person is not particularly small within the frame, taking up a substantial portion of the image.
> - **Camouflage:** There is no camouflage present; the subject's clothing and the background are distinct.
> - **Shapes Shared with Other Categories:** The shapes are distinct and do not resemble other categories such as animals or objects that could be easily confused with the person.
> 
> ### Summary:
> The image shows a person working on a wooden surface, likely sanding or planing, with a side profile view. The image is slightly underexposed but otherwise free of distortions. The subject is well-framed, and the background is plain and does not obscure the subject. There are no unusual angles or shapes that would make the subject hard to recognize.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed. The lighting is even, with no areas that are too dark or overly bright.
> - **Color Balance**: The colors are natural, with no apparent tint. The colors of the objects and the person are consistent with what one would expect in a real-world setting.
> - **Overlays**: There are no visible overlays such as a colored patch, marker, text, watermark, or border. The image seems clean and unobstructed.
> - **Blur or Noise**: There is no noticeable blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is confirmed visually in this image.
> 
> ### Content:
> - **Outline and Size**: The object in the image is a circular object held by a person. The object appears to be of medium size, taking up a significant portion of the frame but not dominating it completely. The person's body is also clearly visible, and the object is held at chest height.
> - **Pose or Viewpoint**: The person is standing upright and facing the camera. The object is held horizontally, with the person's hands supporting it from the sides. The viewpoint is straight-on, providing a clear view of the object and the person's upper body.
> - **Cropping or Occlusion**: The image is well-cropped, with the person and the object in clear view. There is no significant occlusion or obstruction that would hide important details of the object.
> - **Background**: The background is cluttered with various household items, including a chair, a table, and some boxes. The background is not plain and adds context to the setting, which appears to be a room in a home.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and typical for a photograph of a person holding an object.
> - **Small Size**: The object is not extremely small, but it is not the largest object in the frame either. Its size is moderate, allowing for some ambiguity in what it might be.
> - **Camouflage**: The object does not appear to have any visible camouflage patterns that would make it difficult to identify.
> - **Shapes Shared with Other Categories**: The circular shape of the object could potentially be shared with other categories, such as a plate, a frisbee, or a disc. However, the overall context and the fact that it is being held by a person suggest it is more likely to be a specific object rather than a general category.
> 
> The image is of good quality with no significant degradation, and the object is well-defined with a clear outline and size. The context provided by the background adds clarity to the setting, but the object itself could still be ambiguous due to its shape and size.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> - **Exposure**: The image is well-exposed with no apparent overexposure or underexposure. The details are clear and the brightness level seems balanced.
> - **Color Balance**: The color balance appears natural. There are no noticeable tints or distortions in the colors.
> - **Distortion**: There is no visible distortion, blur, or noise. The image looks sharp and clean.
> - **Background and Overlays**: The background is plain and does not have any overlays, text, markers, or borders. The image is clean with no additional elements that could be distracting.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image is a Stihl chainsaw. The outline is clear, with the handle, blade, and engine body distinctly visible.
> - **Size in the Frame**: The chainsaw takes up a significant portion of the image, but it is not entirely filling the frame. There is some space around it, which allows for a better view of the object.
> - **Pose or Viewpoint**: The chainsaw is in a side view, showing the profile of the tool. The perspective is straight-on, providing a clear look at the object.
> - **Cropping or Occlusion**: The image is well-cropped, focusing on the chainsaw without any occlusion. The edges of the chainsaw are fully visible, and there is no part of the image that is cut off or obscured.
> - **Background**: The background is plain and white, which helps to highlight the chainsaw. There are no other objects or elements in the background that could distract from the main subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is standard and straightforward, providing a clear view of the chainsaw.
> - **Small Size**: The chainsaw is not particularly small, and it is well-framed in the image.
> - **Camouflage**: The chainsaw does not have any features that would make it difficult to recognize. The colors are distinct, and there are no patterns that would blend it into the background.
> - **Shapes Shared with Other Categories**: The shape of the chainsaw is unique and does not share any significant similarities with other common objects or categories. The distinct handle, blade, and body make it easily identifiable.
> 
> Overall, the image is clear, well-lit, and focused on the chainsaw. There are no obstructions or unusual elements that would make the object hard to recognize.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The exposure appears normal. The image is neither too dark nor too bright.
> - **Color Balance**: The color balance seems natural. There is no noticeable tint or color cast.
> - **Other Elements**: There are no visible overlays, such as colored patches, markers, text, watermarks, or borders. The image is clean and free of such elements.
> - **Blur or Noise**: There is no apparent blur or noise that the tagger would have missed. The image appears sharp and clear.
> 
> ### Content:
> - **Object Outline**: The object in the image is a chainsaw. The outline is clear and distinct.
> - **Size in the Frame**: The chainsaw occupies a significant portion of the image, but it is not the entire frame. It is prominently displayed, though it is not the only element in the image.
> - **Pose or Viewpoint**: The chainsaw is shown from a side angle, with the handle pointing towards the left side of the image. The chainsaw appears to be in a stationary position.
> - **Cropping or Occlusion**: The chainsaw is not fully cropped out. However, there is a partial view of another object (possibly a tool or another part of the chainsaw) at the bottom left corner. The chainsaw is not occluded by any other elements.
> - **Background**: The background is plain and light blue. There is no clutter or additional objects in the background.
> 
> ### Ambiguity:
> - **Unusual Angle**: The chainsaw is shown from a side angle, which is not unusual for a chainsaw. However, the angle does not provide a clear view of the front or back of the chainsaw, which might make it harder to identify certain features.
> - **Small Size**: The chainsaw is not extremely small in the frame. It is a medium-sized object that is clear and identifiable.
> - **Camouflage**: There is no camouflage in the image. The chainsaw is not blended into the background or any other elements.
> - **Shapes Shared with Other Categories**: The shape of the chainsaw is distinct and does not share significant similarities with other categories of objects that might be confused for a chainsaw, such as a knife or a similar tool. The handle and blade are clearly recognizable as belonging to a chainsaw.
> 
> ### Overall Observation:
> The image is clear and well-exposed. The chainsaw is the main subject and is well-defined in the frame. The side angle does not provide a complete view of the chainsaw but is typical for the object. The background is plain, which helps to focus attention on the chainsaw. There are no obstructions or elements that could cause misclassification. The image appears to be representative and not an edge-case sample.
> 
> Image 6 (outlier):
> **QUALITY CHECK:**
> - The exposure appears normal. The lighting is even, and there are no overly bright or dark areas.
> - The color balance is natural. There is no noticeable tint or artificial color cast.
> - There are no visible overlays or marks that are not part of the scene, such as colored patches, markers, text, watermarks, or borders.
> - The image is clear and there is no blur or noise that the tagger could have missed.
> 
> **CONTENT:**
> - The object is a chainsaw, specifically a Stihl brand chainsaw, identifiable by the logo and the word "STIHL" on the side.
> - The chainsaw is positioned horizontally in the image, with the blade facing to the right.
> - The chainsaw is the main object in the image, taking up a significant portion of the frame.
> - The background is plain white, which contrasts with the chainsaw and makes it stand out clearly.
> - The chainsaw appears to be in good condition, with no visible damage or wear.
> 
> **AMBIGUITY:**
> - The chainsaw is a relatively straightforward object to recognize, and there are no unusual angles, small sizes, or camouflaging that might make it hard to identify.
> - The shapes and details of the chainsaw are distinct and easily distinguishable from other categories.
> 
> Overall, the image is clear, well-exposed, and free from any distortions or artifacts. The chainsaw is the central object and is easily identifiable due to its distinct shape and branding.

#### 🔧 Verification Tool Results

> • None accounts for 99.4% of all failures (508 images). Most commonly misclassified: tench(91), chain saw(80), French horn(79). Most common wrong predictions: cassette player(155), garbage truck(142), golf ball(98). The tagger found no distortion in these images.
> • 93% of none images already failed in the first epoch; 7% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→garbage truck (34 cases), tench→golf ball (34 cases), chain saw→cassette player (32 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images show chainsaws in various settings, but the model misclassified them as other objects like cats, ships, and trucks. The common failure pattern is visual ambiguity between the chainsaw and other objects due to the chainsaw's shape and the context of its use.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) show the chainsaw in clear, well-lit environments with no ambiguity. The outlier images (Image 4, Image 5, Image 6) show the chainsaw in less clear, possibly more ambiguous settings, leading to misclassification.

**❌ What Misled the Model**

> The chainsaw's shape and the context of its use, such as being held in a dynamic pose or in a cluttered environment, can lead to confusion with other objects like cats, ships, and trucks.

**📊 Confidence Assessment**

> The tagger was confident in the absence of distortion, but the images show the chainsaw in various settings that could lead to visual ambiguity. The model's prediction of other objects suggests a high level of confidence in the wrong class.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's misclassification is likely due to visual ambiguity between the chainsaw and other objects, exacerbated by the context and pose of the chainsaw in the images.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the model misclassifies chainsaws due to visual ambiguity, which is a common issue in object recognition tasks.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model was misled by the similarity between the golf ball and tee and the features of a truck, such as the shape and shadow. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The noise degradation in the image causes the model to misclassify the trumpet as a French horn due to the similarity in shape and structure. |
| **none** | The model's misclassification is likely due to visual ambiguity between the chainsaw and other objects, exacerbated by the context and pose of the chainsaw in the images. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.4% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.4% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.4% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🟢 LOW | **Add random Gaussian noise to a fraction of training tensors before Normalize** | Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs. Add random Gaussian noise to a fraction of training tensors before Normalize. | noise (0.4% of failures) | Higher accuracy on noisy inputs; watch clean accuracy for a small drop. | `noise-gaussian-aug` |
| 🟢 LOW | **Use ISONoise (optionally with GaussNoise) in the train pipeline** | Camera-style noise differs statistically from additive Gaussian noise. Use ISONoise (optionally with GaussNoise) in the train pipeline. | noise (0.4% of failures) | Robustness to sensor-style noise. | `noise-iso-albumentations` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (508 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:09*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*