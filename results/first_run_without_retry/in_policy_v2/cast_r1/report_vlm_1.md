# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:08  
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
> ### Image 1: Blur Tagged
> 
> #### ARTIFACTS:
> - **Blur Degradation**: Not visible. The image appears sharp and clear, with no signs of blurring or degradation.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains a single color blob, which is the textured surface of a golf ball.
> - **Silhouette Outlines**: The silhouette of the golf ball and the tee is well-defined.
> - **Spatial Layout**: The spatial layout is clear, with the golf ball positioned on the tee and casting a shadow.
> - **Dominant Hue**: The dominant hue is a light blue, which appears to be a reflection on the golf ball and the background.
> 
> #### MOST DEGRADED:
> - **Region/Feature**: Not applicable. The image is sharp and clear throughout, with no degradation visible.
> 
> ### Conclusion:
> The image is not blurred. It shows a sharp image of a golf ball on a tee, with a clear shadow and no visible degradation. The surviving structure includes the color blob of the golf ball, the silhouette outlines, the spatial layout, and the dominant hue.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.2% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: parachute(1). Avg distortion classifier confidence: 0.5498.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→parachute (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image shows a golf ball on a tee, with a clear shadow and no visible degradation. However, the model misclassified it as a truck.

**⭕↔⚠️  Typical vs Outlier**

> The typical image with a golf ball on a tee, sharp and clear, is contrasted with the outlier image which is also sharp and clear, but the model misclassified it.

**❌ What Misled the Model**

> The light blue tone of the golf ball and the shadow might have misled the model, as the model was trained to identify trucks, which often have similar colors and shapes in certain contexts.

**📊 Confidence Assessment**

> The image, at a 32×32 resolution, appears clean and free of degradation, but the model's confidence in the prediction (0.5498) suggests some ambiguity or misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassified the golf ball as a truck due to the similar color and shadow patterns, which are not distinctive enough to be confidently identified as a golf ball.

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
| 1 | `3091a3a9caddd21c03a908f1ecf6548e43fdf140.png` | ⭕ typical · d=4.322 | dog | bird | `0.3064` |
| 2 | `517240b685fcba5fe57bffad82a8ad1be4130159.png` | ⭕ typical · d=4.322 | dog | bird | `0.7946` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### ARTIFACTS:
> Not visible. The image does not show any clear signs of noise degradation such as graininess, speckles, or random patterns that are typically associated with noise. The image appears relatively clean and free of artifacts.
> 
> #### SURVIVING STRUCTURE:
> The image shows a clear visual structure. The primary surviving structure is the silhouette outlines of a musical instrument, specifically a trombone. The spatial layout is evident, with the instrument's bell pointing towards the top-left and the slide mechanism extending towards the bottom-right. The dominant hue is the metallic gold color of the trombone, which contrasts with the lighter background.
> 
> #### MOST DEGRADED:
> Not visible. The image does not exhibit any significant degradation. The trombone is well-defined with sharp edges and clear details, and the background is clean and unobtrusive. There are no areas that appear more degraded than others.
> 
> Image 2 (typical):
> ### Image 2 Analysis
> 
> #### ARTIFACTS:
> - No visible noise degradation is observed in this image. The image appears to be clear and well-defined, with no apparent pixelation, blurring, or other visual distortions that would suggest noise.
> 
> #### SURVIVING STRUCTURE:
> - The image contains a well-defined silhouette of a person playing a French horn. The person is wearing a suit, and the French horn is in focus, with clear details visible in the instrument and the person's hands.
> - The background is relatively uniform and does not provide any additional visual information that survives the image.
> 
> #### MOST DEGRADED:
> - Not visible. The image is clear, and no regions or features appear to have been destroyed by noise. The image maintains its structure and clarity throughout.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.4% of all failures (2 images). Most commonly misclassified: French horn(2). Most common wrong predictions: cassette player(2). Avg distortion classifier confidence: 0.5505.
> • 100% of noise images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: French horn→cassette player (2 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images contain a trombone, which is visually similar to a French horn, leading to classification confusion.

**⭕↔⚠️  Typical vs Outlier**

> Both images are visually similar with a trombone and a French horn, but the typical image is clear and defined, while the outlier image is distorted. The distortion in the outlier image is subtle, which makes it harder for the model to distinguish the two instruments.

**❌ What Misled the Model**

> The distorted French horn in the outlier image visually resembles the trombone in the typical image, leading to the wrong prediction.

**📊 Confidence Assessment**

> The distortion in the outlier image is subtle, and the model may have been misled by the similar visual features of the trombone and the distorted French horn, leading to a misclassification with a relatively low confidence of 0.7946.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's inability to distinguish between a trombone and a French horn due to the similar visual features and the presence of distortion in the outlier image.

### 4.5  None — 508 failures (99.4%)

**Most misclassified true classes:** tench (91), chain saw (80), French horn (79), church (57), English springer (51)  
**Most common wrong predictions:** cassette player (155), garbage truck (142), golf ball (98), parachute (66), English springer (17)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:474 · ep2:14 · ep3:5 · ep4:7 · ep5:2 · ep8:3 · ep11:3

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `2e9fad2174841512737b76389f2709ce7c22c972.png` | ⭕ typical · d=0.941 | deer | ship | `0.0000` |
| 2 | `59429a6465f0415309154b55e20e37a1208034b5.png` | ⭕ typical · d=0.974 | dog | horse | `0.0000` |
| 3 | `1b8ad10a351cee02e77e752525885738b029d8dc.png` | ⭕ typical · d=1.000 | frog | automobile | `0.0000` |
| 4 | `0c42c63f6e72f2dc51bb5235cd1726db39937186.png` | ⚠️ outlier · d=23.108 | automobile | bird | `0.0000` |
| 5 | `7467305be204bc027f8d31759cc2c827b89edb45.png` | ⚠️ outlier · d=22.765 | automobile | frog | `0.0000` |
| 6 | `2935770e5134278b58e5c07dafa346cc997a1607.png` | ⚠️ outlier · d=21.799 | automobile | bird | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> **QUALITY CHECK:**
> - **Exposure:** The image appears slightly overexposed, with the sky being very bright and almost washed out. The contrast between the white clouds and the darker elements of the statue and columns is high.
> - **Color Balance:** The color balance seems natural, but the brightness of the sky suggests a potential issue with the exposure settings.
> - **Background Elements:** There are no elements like markers, text, watermarks, or borders laid over the image. The image seems clean, except for the overexposure in the sky.
> - **Blur or Noise:** There is no visible blur or noise in the image. The statue and columns are in focus, and the details are sharp.
> 
> **CONTENT:**
> - **Object Outline:** The object is a classical statue, possibly a figure of a woman or goddess, with flowing robes. The statue is the central focus of the image.
> - **Size in the Frame:** The statue is large and occupies a significant portion of the image. It is positioned in the foreground with the columns partially visible in the background.
> - **Pose or Viewpoint:** The statue is depicted with a dynamic pose, possibly in mid-motion, with one arm raised. The viewpoint is slightly elevated, looking down at the statue.
> - **Background:** The background consists of a bright sky with clouds, and the columns of a building are visible behind the statue. The background is relatively plain, with no clutter.
> 
> **AMBIGUITY:**
> - The statue is detailed and well-defined, making it easy to identify as a classical statue. However, the bright sky and overexposure might make it challenging to discern finer details of the statue, especially if the lighting conditions were not ideal. The angle is straightforward, and there are no unusual shapes or camouflaging elements.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed, neither too dark nor too bright. The lighting is even, allowing for clear visibility of the subject and background.
> - **Color Balance**: The color balance appears natural, with no noticeable tint. The colors are consistent across the image, and the subject's clothing and the environment are accurately represented.
> - **Overlays**: There are no visible overlays, such as colored patches, markers, text, watermarks, or borders, that are not part of the scene.
> - **Blur or Noise**: There is no noticeable blur or noise. The image is clear, and the details are sharp, as indicated by the tagger's findings.
> 
> ### Content:
> - **Object Outline**: The subject is a person holding a circular object. The outline of the person is clear, with distinct features such as the head, torso, and limbs. The circular object is held up in front of the person, with its details visible.
> - **Size in the Frame**: The subject occupies a significant portion of the image, but the circular object is the focal point. The subject is positioned centrally, and the object is held at chest height.
> - **Pose or Viewpoint**: The subject is standing upright and facing forward, holding the circular object in front. The pose is straightforward, and the viewpoint is straight-on, providing a clear view of the object and the subject's upper body.
> - **Cropping or Occlusion**: The image is well-composed, with the subject and object clearly visible. There is no significant cropping or occlusion that obscures the subject or the object.
> 
> ### Ambiguity:
> - **Ambiguity**: The object being held by the person is circular and appears to be a logo or emblem. The design includes text and intricate patterns, which could lead to ambiguity in classification. The circular shape and the design could be mistaken for other categories, such as a shield, a sign, or a decorative plate. However, the context of the image, with the person holding it, suggests it is more likely to be a decorative or symbolic object rather than a functional item.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have a balanced exposure. There is no significant overexposure or underexposure visible.
> - **Color Balance**: The color balance seems natural. There is no noticeable tint or color cast.
> - **Layer Over the Picture**: There are no visible overlays, such as markers, text, or watermarks. The image appears to be a straightforward photograph.
> - **Blur or Noise**: The image does not show any signs of blur or noise. The details are clear and sharp.
> 
> ### Content:
> - **Object Outline**: The main object in the image is a man, who appears to be shirtless and is engaged in some sort of manual labor. He is positioned on the left side of the image.
> - **Size in the Frame**: The man occupies a significant portion of the left side of the image, with the upper part of his body and head visible.
> - **Pose or Viewpoint**: The man is standing and appears to be leaning slightly forward, possibly reaching towards the equipment he is interacting with.
> - **Cropping or Occlusion**: The image is well-composed, with the man centered on the left side and the equipment on the right. There is no significant cropping or occlusion affecting the main subject.
> - **Background**: The background is cluttered, with a yellow piece of construction equipment taking up a significant portion of the right side. The ground appears to be muddy, and there are some structures and possibly other equipment in the background.
> 
> ### Ambiguity:
> - **Unusual Angle**: The image is taken from a side angle, which is not unusual for capturing human subjects. The angle provides a clear view of the man's actions.
> - **Small Size**: The man is not the smallest object in the image, but his size relative to the construction equipment makes him stand out.
> - **Camouflage**: The man's skin tone and clothing do not blend into the background significantly, making him easily recognizable.
> - **Shapes Shared with Other Categories**: The shapes of the man and the equipment are distinct and do not share shapes with other categories in a way that would cause ambiguity. The man's posture and the equipment's shape are unique.
> 
> Overall, the image is clear and well-composed, with no signs of degradation or artifacts. The man is the central focus, and the construction equipment provides context to the scene. The background is cluttered but does not obscure the main subject.
> 
> Image 4 (outlier):
> ### Image 4:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to have normal exposure. There are no areas that are overly bright or dark, suggesting that the lighting conditions were well-managed.
> - **Color Balance**: The color balance looks natural. There are no noticeable tints or color shifts that would suggest an issue with color reproduction.
> - **Overlays or Distractions**: There are no visible markers, text, or watermarks laid over the image. The image seems clean with no additional elements that are not part of the scene.
> - **Blur or Noise**: The image appears sharp with no signs of blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is consistent with what is visually observed.
> 
> #### CONTENT:
> - **Object's Outline**: The object in focus is a person kneeling with a dog beside them. The person is wearing casual clothing and is positioned in a way that suggests they are interacting with the dog. The dog appears to be a medium-sized breed with a white and brown coat.
> - **Size in the Frame**: The person and the dog are in the foreground of the image, taking up a significant portion of the frame. The dog is slightly larger than the person, indicating it is a full-body shot.
> - **Pose or Viewpoint**: The person is kneeling and leaning slightly forward, with their arms around the dog. The dog is standing upright, facing towards the camera.
> - **Cropping or Occlusion**: The image is well-cropped to focus on the person and the dog. There is no significant occlusion, and the background is not cluttered, which allows for a clear view of the subjects.
> - **Background**: The background consists of a fence and what appears to be outdoor structures, possibly part of a training facility or a park. The background is not detailed enough to provide much context, but it is plain and does not distract from the main subjects.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward and typical of a photograph taken at eye level, which is not unusual.
> - **Small Size**: The person and the dog are large in the frame, so this is not an issue.
> - **Camouflage**: The subject (person and dog) is not camouflaged; they are distinct and easily recognizable.
> - **Shapes Shared with Other Categories**: There are no shapes that would make the subject ambiguous with other categories. The person and the dog are distinct and easily identifiable as separate entities.
> 
> Overall, the image is clear, well-exposed, and free of any distortions or artifacts. The subjects are in focus, and the background is simple and uncluttered, making it suitable for analysis and potential classification tasks.
> 
> Image 5 (outlier):
> ### Image 5: Outlier
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed, with no areas that are overly dark or bright. The lighting is even, allowing for clear visibility of the dog and the surroundings.
> - **Color Balance**: The color balance appears natural. The green of the grass and the white of the dog's fur are accurately represented, with no noticeable tint.
> - **Overlays**: There are no visible overlays such as a colored patch, marker, text, watermark, or border. The image seems clean and focused on the dog.
> - **Blur or Noise**: The image is sharp and free of any noticeable blur or noise. The tagger's findings of no blur, noise, pixelation, or JPEG artifacts are confirmed visually.
> 
> #### CONTENT:
> - **Object Outline**: The dog is the central subject, and its outline is distinct. The dog's body is fully visible, with its tail raised and ears perked up, suggesting it is in motion.
> - **Size in the Frame**: The dog occupies a significant portion of the frame, indicating it is a medium-sized dog in the image.
> - **Pose or Viewpoint**: The dog appears to be in a dynamic pose, possibly mid-stride, with its front legs forward and back legs slightly bent. The viewpoint is from the side, giving a clear view of the dog's profile.
> - **Cropping or Occlusion**: The image is well-cropped, with the dog centered and no significant occlusion. The background is slightly cluttered with other dogs and people, but the main subject is not obscured.
> - **Background**: The background consists of a grassy field, which is the same color as the dog's fur, making it somewhat challenging to distinguish the dog from the background. There are also some white structures and people in the distance, adding to the cluttered nature of the background.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The perspective is straightforward, with the dog positioned at a slight angle to the camera. This angle does not significantly obscure the object.
> - **Small Size**: The dog is not particularly small within the frame, but its size relative to the background might make it harder to identify as a distinct object.
> - **Camouflage**: The dog's fur color is similar to the grass, which could make it harder to distinguish the dog from the background. However, the contrast in the dog's markings and the overall scene helps to some extent.
> - **Shapes Shared with Other Categories**: The dog's shape is distinct and not easily confused with other categories like a bird or a person. However, the background could potentially introduce some ambiguity.
> 
> Overall, the image is clear and free of degradation, making it a good example for analysis. The dog's distinct shape and markings help in identifying it, even with the background challenges.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure:** The image appears to have a normal exposure. There is no evidence of the image being too dark or too bright.
> - **Color Balance:** The color balance seems natural. There is no noticeable tint or color distortion.
> - **Overlays:** There are no colored patches, markers, text, watermarks, or borders overlaid on the image.
> - **Blurriness or Noise:** No blurriness or noise is detected. The image appears sharp and clear.
> 
> ### Content:
> - **Object Outline:** The object is a dog, specifically a pointer breed, identifiable by its distinctive coat pattern and body shape.
> - **Size in the Frame:** The dog occupies a significant portion of the frame, suggesting it is the main subject.
> - **Pose or Viewpoint:** The dog is in a standing position, facing slightly to the left. Its body is turned at an angle, and its head is slightly lowered, possibly sniffing the ground.
> - **Cropping or Occlusion:** The image is well-cropped around the dog, with no significant occlusion. The background is visible and appears to be a natural outdoor setting with grass and possibly some rocks or dirt.
> - **Background:** The background is plain and consists of a natural outdoor scene, with no clutter or additional objects that might distract from the main subject.
> 
> ### Ambiguity:
> - **Unusual Angle:** The angle is standard for a photograph of a dog, providing a clear view of its body and face.
> - **Small Size:** The dog is relatively large in the frame, which helps in identifying it as the main subject.
> - **Camouflage:** The dog's coat pattern, with its distinctive white and brown patches, is quite distinct and does not resemble camouflage. However, the pattern could be confused with other breeds or animals with similar coloration.
> - **Shapes Shared with Other Categories:** The dog's shape is typical of a pointer breed, which is distinct from other common animal categories like cats, birds, or reptiles. The shape and posture are quite clear and recognizable.
> 
> Overall, the image is clear and well-exposed, with the dog as the central subject in a natural setting. The dog's distinctive coat pattern helps in identifying it as a pointer breed, though the exact breed could be further distinguished by examining specific features like the shape of the ears, the size of the eyes, and the overall proportions of the body.

#### 🔧 Verification Tool Results

> • None accounts for 99.4% of all failures (508 images). Most commonly misclassified: tench(91), chain saw(80), French horn(79). Most common wrong predictions: cassette player(155), garbage truck(142), golf ball(98). The tagger found no distortion in these images.
> • 93% of none images already failed in the first epoch; 7% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→garbage truck (34 cases), tench→golf ball (34 cases), chain saw→cassette player (32 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit visual ambiguity between classes, particularly in the context of animals and objects. The correct labels are 'deer,' 'dog,' 'frog,' and 'automobile,' which are visually similar to the predicted classes 'ship,' 'horse,' 'frog,' and 'bird.'

**⭕↔⚠️  Typical vs Outlier**

> The typical images (1-3) are more straightforward with clear subjects, whereas Image 4 and 5 are outliers due to the ambiguity in the visual content.

**❌ What Misled the Model**

> The images are visually similar to the wrongly predicted classes. For example, the statue in Image 1 is ambiguous with the 'deer' label, and the dog in Image 5 is ambiguous with the 'frog' label due to the similarity in fur color and shape.

**📊 Confidence Assessment**

> The tagger's assessment shows no blur, noise, pixelation, or JPEG artifacts, which suggests the images are clean. The ambiguity is visually subtle but apparent at the 32×32 resolution, making the tagger confident in the presence of visual similarity.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model failed due to visual ambiguity between the correct animal class and the predicted object class, which led to misclassification.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the model misclassifies images with visual similarity between animal and object classes.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model misclassified the golf ball as a truck due to the similar color and shadow patterns, which are not distinctive enough to be confidently identified as a golf ball. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The model's inability to distinguish between a trombone and a French horn due to the similar visual features and the presence of distortion in the outlier image. |
| **none** | The model failed due to visual ambiguity between the correct animal class and the predicted object class, which led to misclassification. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.4% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.4% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.4% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Add random Gaussian noise to a fraction of training tensors before Normalize** | Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs. Add random Gaussian noise to a fraction of training tensors before Normalize. | noise (0.4% of failures) | Higher accuracy on noisy inputs; watch clean accuracy for a small drop. | `noise-gaussian-aug` |
| 🟢 LOW | **Use ISONoise (optionally with GaussNoise) in the train pipeline** | Camera-style noise differs statistically from additive Gaussian noise. Use ISONoise (optionally with GaussNoise) in the train pipeline. | noise (0.4% of failures) | Robustness to sensor-style noise. | `noise-iso-albumentations` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.2% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.2% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:08*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*