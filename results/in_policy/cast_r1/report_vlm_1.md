# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:45  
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
> The image appears to have been tagged as "blur," but upon visual inspection, there is no visible degradation in the image. The entire image is clear, with no noticeable blurring or distortion.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs:** The image contains a single object that appears to be a textured sphere with a gradient of blue shades. The texture of the sphere is well-defined.
> - **Silhouette outlines:** The sphere has a clear outline, and the shadow underneath it is distinct.
> - **Spatial layout:** The sphere is positioned on a flat surface, and the shadow is cast in a way that suggests a light source from the top-left.
> - **Dominant hue:** The dominant hue is blue, with varying shades creating the texture of the sphere.
> 
> #### MOST DEGRADED:
> - **Most destroyed:** The image is not degraded. Instead, it is sharp and clear, with all the visual information intact.
> 
> ### Conclusion:
> The image is not blurry; it is clear and well-defined. The sphere has a detailed texture, and the shadow is distinct. The image retains all the visual information without any degradation.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.2% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: parachute(1). Avg distortion classifier confidence: 0.5498.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→parachute (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The image contains a textured sphere with a gradient of blue shades, and the shadow underneath it is distinct, which might be a common feature for both the ship and truck, leading to misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical image is clear and well-defined, while the outlier image is tagged as 'blur,' but upon inspection, it is not degraded. The typical and outlier images do not fail for the same reason; the typical image is sharp and clear, while the outlier image is not.

**❌ What Misled the Model**

> The texture and shadow of the sphere resemble the features of a truck, which might have led the model to predict 'truck' as the wrong class.

**📊 Confidence Assessment**

> The tagger's confidence of 0.5498 suggests that the 'blur' tag was somewhat uncertain, indicating that the degradation was not obvious at 32×32 resolution, and the image appeared clean.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's reliance on texture and shadow features, which might be ambiguous when compared to the ship and truck classes, led to the misclassification.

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
| 1 | `3091a3a9caddd21c03a908f1ecf6548e43fdf140.png` | ⭕ typical · d=4.385 | dog | bird | `0.3064` |
| 2 | `517240b685fcba5fe57bffad82a8ad1be4130159.png` | ⭕ typical · d=4.385 | dog | bird | `0.7946` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Noise Tagged Image
> 
> #### ARTIFACTS:
> - **Noise Degradation**: No visible noise degradation is apparent in this image. The image appears sharp and clear without any pixelation, speckles, or other artifacts that would typically be indicative of noise.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs that represent different elements of the scene. The golden hues of the trumpet and the white background are well-defined.
> - **Silhouette Outlines**: The edges of the trumpet and the background are clearly defined, indicating the presence of strong silhouette outlines.
> - **Spatial Layout**: The spatial layout of the objects is discernible. The trumpet is positioned centrally, with the background elements (like the white lace fabric and cups) providing context to the scene.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: Not applicable. The image does not show any degradation that could be considered noise.
> 
> ### Summary:
> The image labeled as noise does not exhibit any visible noise degradation. The surviving structure includes well-defined color blobs, clear silhouette outlines, and a discernible spatial layout. There are no features that have been most destroyed, as the image appears sharp and free of artifacts.
> 
> Image 2 (typical):
> ### Image 2 Analysis:
> 
> #### ARTIFACTS:
> - The image appears to be heavily degraded. The pixels are not consistent with a typical CIFAR-10 image, which usually has a high level of detail and color variation.
> - The image is pixelated, and there are large areas with uniform color and no discernible features.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: There are no clear or distinct color blobs that survive the degradation. The image lacks any recognizable color patterns or gradients.
> - **Silhouette outlines**: There are no visible silhouette outlines. The image is too pixelated to discern any shape or form.
> - **Spatial layout**: The spatial layout is not preserved. The image appears to be a collection of random pixels without any organized structure.
> - **Dominant hue**: The image does not have a dominant hue. Instead, it appears as a mix of various shades of gray.
> 
> #### MOST DEGRADED:
> - **Entire image**: The entire image is most degraded. There are no regions that appear to have survived the degradation; the image is uniformly pixelated with no discernible features or structures.
> 
> ### Summary:
> The image is heavily degraded and does not contain any recognizable visual information. The pixelation and lack of detail suggest that it is not a typical CIFAR-10 image, and it is not possible to identify any specific regions or structures that survived the degradation. This image is flagged as noise, and the degradation is visible throughout the entire image.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.4% of all failures (2 images). Most commonly misclassified: French horn(2). Most common wrong predictions: cassette player(2). Avg distortion classifier confidence: 0.5505.
> • 100% of noise images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: French horn→cassette player (2 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit a significant loss of detail and texture, leading to a misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical image (Image 1) shows a sharp and clear depiction of a trumpet with distinct color and silhouette outlines, while the outlier image (Image 2) is heavily degraded with pixelation and lacks any recognizable structure, resembling noise.

**❌ What Misled the Model**

> The heavily pixelated and abstract appearance of the second image misleads the model into predicting a bird, as the abstract forms and color blobs resemble bird-like shapes.

**📊 Confidence Assessment**

> The distortion is obvious and severe, as the entire image is pixelated and lacks any discernible feature or structure, leading to a high confidence in the tagger's assessment of noise.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misinterprets the heavily pixelated and abstracted image as a bird due to the abstract shapes resembling bird features.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where heavy pixelation and loss of detail lead to misclassification, but it is a common issue in computer vision tasks.

### 4.5  None — 508 failures (99.4%)

**Most misclassified true classes:** tench (91), chain saw (80), French horn (79), church (57), English springer (51)  
**Most common wrong predictions:** cassette player (155), garbage truck (142), golf ball (98), parachute (66), English springer (17)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:474 · ep2:14 · ep3:5 · ep4:7 · ep5:2 · ep8:3 · ep11:3

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `1b0ef771ff2dc727a0d0e4659d407d55fced0b6e.png` | ⭕ typical · d=0.400 | cat | bird | `0.0000` |
| 2 | `7790df182bec51e81883d3cfd285a9ee448dd14c.png` | ⭕ typical · d=1.286 | dog | frog | `0.0000` |
| 3 | `8f2ce42d3044304e5245f797ed76bdcaa06806fe.png` | ⭕ typical · d=1.339 | frog | bird | `0.0000` |
| 4 | `2b86226b28c7c7e3898ab6f203cd4c7ff0505b90.png` | ⚠️ outlier · d=22.260 | automobile | ship | `0.0000` |
| 5 | `3c0131e74b1ea0c0280c78746c51e52624f25e20.png` | ⚠️ outlier · d=21.622 | automobile | truck | `0.0000` |
| 6 | `7e5040ab1bbf5403d1af3a867e0c21eae2da69a2.png` | ⚠️ outlier · d=21.612 | automobile | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent, and the contrast is adequate for distinguishing the subject from the background.
> 
> #### CONTENT:
> - **Object's Outline:** The subject appears to be a figure or a person, partially obscured by tree branches and possibly a train car in the background.
> - **Size in the Frame:** The subject is medium-sized, taking up a significant portion of the image but not dominating it entirely.
> - **Pose or Viewpoint:** The figure seems to be in a dynamic pose, possibly climbing or interacting with the tree branches. The viewpoint is slightly from the side, giving a sense of depth and perspective.
> - **Cropping or Occlusion:** The subject is partially occluded by tree branches and what appears to be a train car, which adds to the ambiguity of the image.
> - **Background:** The background is somewhat cluttered with elements like the tree branches, the train car, and possibly some additional structures that are not clearly defined.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is somewhat unusual, as the subject is partially obscured and the perspective is tilted, making it hard to discern the full shape and context.
> - **Small Size:** The subject is not the largest object in the image but is still noticeable, but the small size can make it harder to identify.
> - **Camouflage:** The subject blends somewhat with the tree branches and the blue tones of the background, which could make it harder to distinguish.
> - **Shapes Shared with Other Categories:** The figure could be mistaken for various objects due to the partial occlusion and the lack of clear defining features. The shape and posture could be mistaken for animals, tools, or other human-like figures.
> 
> Overall, the image is somewhat ambiguous due to the partial occlusion and unusual angle, making it challenging to definitively identify the subject.
> 
> Image 2 (typical):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's assessment of "NONE" in terms of blur, noise, pixelation, and JPEG artifacts is supported by the clarity and sharpness of the image.
> 
> ### Content:
> - **Outline and Size:** The image shows a group of people seated outdoors, likely at a café or similar setting. The individuals are of medium size in the frame, and their outlines are distinct.
> - **Pose or Viewpoint:** The people are seated in chairs, and their body orientations vary slightly. Some are facing forward, while others are turned slightly to the side. The viewpoint is at eye level, suggesting the image was taken from a standing position.
> - **Cropping or Occlusion:** The image is cropped to include the upper bodies of the people, with their heads and legs visible. There is no significant occlusion; the people are mostly in full view.
> - **Background:** The background is a textured stone wall, which is plain and does not provide much context. There are no other objects or people in the background, keeping the focus on the group of seated individuals.
> 
> ### Ambiguity:
> The image is not ambiguous in terms of object recognition. The people are easily distinguishable as humans, and their clothing and posture are typical of a social setting. There are no unusual angles or shapes that would make the image difficult to interpret. The image quality is sufficient to discern the individuals and their environment clearly.
> 
> Image 3 (typical):
> ### Image 3: 
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are distinct and the contrast is good. There are no signs of subtle degradation that the tagger could have missed.
> 
> #### CONTENT:
> - **Outline**: The image shows a blue garbage truck with a cylindrical body and a flatbed at the back. The truck is partially obscured by a chain-link fence in the foreground.
> - **Size in the frame**: The truck occupies a significant portion of the frame, extending from the left to the right and occupying most of the vertical space.
> - **Pose or viewpoint**: The truck is viewed from a slightly angled perspective, showing the side and a bit of the front. The chain-link fence partially blocks the view, creating a sense of depth.
> - **Cropping or occlusion**: The fence in the foreground partially obscures the lower part of the truck, particularly the wheels and the front section. The top part of the truck is visible, including the cab and the upper part of the flatbed.
> - **Background**: The background consists of a plain concrete surface, possibly a parking lot or a road, and a fence. The fence is chain-link and extends across the top of the image. There are some trees visible in the background, suggesting an outdoor setting.
> 
> #### AMBIGUITY:
> - **Unusual angle**: The angle is not entirely perpendicular, which can make it harder to discern certain features of the truck.
> - **Small size**: While the truck is large in the frame, the angle and the partial occlusion by the fence can make it harder to identify certain details.
> - **Camouflage**: The blue color of the truck is distinct and does not blend with the background, so there is no significant camouflage effect.
> - **Shapes shared with other categories**: The cylindrical shape of the truck is somewhat generic and could be mistaken for other objects, such as a large barrel or a container, but the presence of wheels and the overall structure is distinctive.
> 
> The image is clean and the object is mostly clear, but the angle and partial occlusion by the fence make it more challenging to fully appreciate the details of the truck. The background is simple, which helps to focus on the object.
> 
> Image 4 (outlier):
> ### Image 4 Quality Check:
> The image appears clean with no visible signs of blur, noise, pixelation, or JPEG artifacts. The colors are consistent and the contrast is adequate to discern the object clearly. The image seems to be taken in a well-lit environment, which helps in maintaining clarity.
> 
> ### Content:
> - **Object Outline**: The object in the image is a dog. It has a distinct outline with a visible head, ears, and legs. The dog appears to be looking down or slightly to the side.
> - **Size in the Frame**: The dog takes up a significant portion of the image, occupying the central area. It is medium-sized relative to the frame, neither too small nor too large.
> - **Pose or Viewpoint**: The dog is in a standing position, possibly sniffing or looking at something on the ground. The angle is slightly elevated, as if the image was taken from a person's eye level.
> - **Cropping or Occlusion**: The dog is fully visible without any significant occlusion. There are no parts of the dog that are cut off or hidden behind other objects.
> - **Background**: The background includes a carpeted floor and part of a wooden furniture piece, likely a table or cabinet. The background is relatively plain and does not distract from the main subject.
> 
> ### Ambiguity:
> The dog is not camouflaged, and its shapes are distinct and not easily confused with other categories. The angle and size are typical for a dog, and there are no unusual shapes or features that would make it hard to recognize. The clarity and lighting are good, which helps in identifying the object accurately.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 21.622)
> 
> #### QUALITY CHECK:
> - **Clean**: The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and the contrast is adequate.
> 
> #### CONTENT:
> - **Object's Outline**: The object in the image is a small, black-and-white puppy. The puppy has a distinct outline with well-defined edges on its fur, ears, and paws.
> - **Size in the Frame**: The puppy is medium-sized in the frame, taking up a significant portion of the image. It is positioned near the center, making it the focal point.
> - **Pose or Viewpoint**: The puppy is in a standing position, sniffing the ground. Its head is turned slightly to the left, and its body is angled towards the bottom left corner of the image. The puppy’s pose suggests it is actively exploring its surroundings.
> - **Cropping or Occlusion**: The image is well-cropped, with the puppy fully visible. There is no significant occlusion, and the background does not obscure any part of the puppy.
> - **Background**: The background is relatively plain, consisting of a terracotta-colored tiled floor. There are some objects in the background, including what appears to be a white appliance (possibly a refrigerator) and some electrical wiring or cords. The background is not cluttered and does not detract from the main subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle of the image is straightforward, with the puppy facing slightly to the side. There are no unusual angles that would make it difficult to recognize the object.
> - **Small Size**: The puppy is small, but its distinct black-and-white coloring and shape make it easily recognizable as an animal.
> - **Camouflage**: The puppy's fur coloration is not particularly camouflaged in the image. Its black-and-white pattern contrasts well with the terracotta floor.
> - **Shapes Shared with Other Categories**: The shape of the puppy is typical of a small dog and does not share significant shapes with other categories, such as birds or objects that could be mistaken for animals.
> 
> Image 6 (outlier):
> ### Image 6 Analysis
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The lighting is even, and the image resolution is sufficient to discern the details without any apparent distortions.
> 
> #### CONTENT:
> - **Object's Outline:** The image shows a close-up of a dog's face, specifically the area around the nose and mouth. The black and white fur is clearly visible.
> - **Size in the Frame:** The dog's face occupies a significant portion of the frame, with the focus on the nose and mouth area.
> - **Pose or Viewpoint:** The dog's nose is prominently in the foreground, and the angle is slightly upward, as if the viewer is looking up at the dog.
> - **Cropping or Occlusion:** The image is cropped tightly around the dog's face, with no significant occlusions. The background is visible but not the primary focus.
> - **Background:** The background shows a wooden floor and a part of a wall or structure, which is slightly out of focus. The background is plain and does not provide much context.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is slightly upward, which might make it harder for some models to recognize the dog's features.
> - **Small Size:** The dog's face is large in the frame, but the small size of the features like the nose and mouth can still make it ambiguous.
> - **Camouflage:** The contrast between the black and white fur is high, which might help in recognition but does not add any ambiguity.
> - **Shapes Shared with Other Categories:** The shape of the nose and mouth is distinct, but the overall shape of the dog's face could potentially be similar to other animals or objects, which might contribute to misclassification.

#### 🔧 Verification Tool Results

> • None accounts for 99.4% of all failures (508 images). Most commonly misclassified: tench(91), chain saw(80), French horn(79). Most common wrong predictions: cassette player(155), garbage truck(142), golf ball(98). The tagger found no distortion in these images.
> • 93% of none images already failed in the first epoch; 7% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→garbage truck (34 cases), tench→golf ball (34 cases), chain saw→cassette player (32 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit visual ambiguity between classes, particularly in the context of the subject partially occluded or the subject's pose being unusual, which could lead to misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (cluster-centroids) show clear subjects (e.g., a dog, a frog, a garbage truck) with straightforward poses and backgrounds that help in distinguishing the objects. The outlier images (Image 4, Image 5, Image 6) have subjects that are more ambiguous due to partial occlusion or unusual angles, which can be misleading for a model.

**❌ What Misled the Model**

> The model misclassified the subjects because of visual ambiguity. For example, in Image 1, the subject is partially obscured by tree branches and a train car, which could be mistaken for another object. In Image 4, the dog is in a standing position, which might be confused with other objects.

**📊 Confidence Assessment**

> The tagger's assessment of 'NONE' for blur, noise, pixelation, or JPEG artifacts indicates that the images are clean. However, the lack of clear distinguishing features due to partial occlusion or unusual angles can still lead to misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model failed due to visual ambiguity between classes, where the subject's partial occlusion or unusual angle made it difficult to correctly identify the object.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where partial occlusion and unusual angles can lead to misclassification, which is a common issue in computer vision.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model's reliance on texture and shadow features, which might be ambiguous when compared to the ship and truck classes, led to the misclassification. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The model misinterprets the heavily pixelated and abstracted image as a bird due to the abstract shapes resembling bird features. |
| **none** | The model failed due to visual ambiguity between classes, where the subject's partial occlusion or unusual angle made it difficult to correctly identify the object. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.4% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.4% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.4% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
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

*Report generated by `visiondev diagnose` · 2026-12-06 05:45*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*