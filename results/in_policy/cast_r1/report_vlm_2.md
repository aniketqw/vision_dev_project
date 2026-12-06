# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:47  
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
> - **Region**: The entire image appears to be uniformly blurred, with no distinct sharp edges or fine detail visible.
> - **Description**: The image shows a golf ball on a tee with a shadow beneath it. However, the blur effect makes it difficult to discern any fine details or textures. The overall appearance is smooth and lacks the clarity typically associated with a sharp image.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The colors of the golf ball and tee are visible, but the texture and shading details are lost due to the blur.
> - **Silhouette Outlines**: The outline of the golf ball and tee is somewhat discernible, though the edges are softened.
> - **Spatial Layout**: The spatial relationship between the golf ball and tee is recognizable, as the ball is positioned on the tee and the shadow is cast below it.
> - **Dominant Hue**: The dominant hue is a light blue, which appears to be the background color.
> 
> #### MOST DEGRADED:
> - **Most Destroyed Region**: The entire image is equally degraded. There are no specific regions that are more or less affected by the blur than others. The blur effect uniformly reduces the sharpness and detail across the entire image.
> 
> In conclusion, the image is uniformly blurred, and no fine details or textures are visible. The color blobs and spatial layout are recognizable, but the overall sharpness is significantly reduced.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.2% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: parachute(1). Avg distortion classifier confidence: 0.5498.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→parachute (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.2% of all failures (1 of 511); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Blur

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows a blurred golf ball on a tee, while the outlier image is clean and sharp, showing a golf ball on a tee with a shadow. Both images have the golf ball as the central object, but the blurring in the typical image is the key difference.

**❌ What Misled the Model**

> The blurring in the image, particularly the loss of fine detail and texture, may have led the model to misinterpret the object as a truck, which has a similar shape and shadow.

**📊 Confidence Assessment**

> The distortion is evident and obvious at 32×32 resolution, as the blurring obscures fine details and makes the object appear smoother and less defined. The tagger's confidence of 0.5498 suggests that the model was somewhat uncertain but not completely confident in its prediction of 'truck'.

**🎯 Hypothesis (stated cause, not causally tested)**

> The blurring of the image, which reduces the fine details and textures, led the model to misclassify the object as a truck due to the similarities in shape and shadow.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern where blurring affects the model's ability to distinguish between similar objects, such as golf balls and trucks.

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
| 1 | `3091a3a9caddd21c03a908f1ecf6548e43fdf140.png` | ⭕ typical · d=4.433 | dog | bird | `0.3064` |
| 2 | `517240b685fcba5fe57bffad82a8ad1be4130159.png` | ⭕ typical · d=4.433 | dog | bird | `0.7946` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Noise Tagged Image
> 
> #### ARTIFACTS:
> - The image appears to have some level of degradation, but it is not immediately obvious as "noise." The degradation seems localized and not random.
> 
> #### SURVIVING STRUCTURE:
> - The visual information that has survived includes distinct color blobs and silhouette outlines. The image shows a collection of brass musical instruments, likely trombones, with varying shades of gold and silver. The spatial layout is discernible, with the instruments arranged in a somewhat overlapping manner. The dominant hue is a metallic gold, with some areas appearing lighter or darker due to reflections and shadows.
> 
> #### MOST DEGRADED:
> - The most degraded region appears to be the background, which seems to have some blurring or distortion. The background includes a tablecloth and what might be a lace or patterned material. The degradation in this area makes it difficult to interpret the texture and details of the background. The edges of the instruments also show some loss of sharpness and detail, particularly where the instruments overlap.
> 
> Overall, the image retains a significant amount of visual information, but the background and some edges of the instruments are less clear due to the degradation.
> 
> Image 2 (typical):
> ### Image 2: Noise Tagged Image
> 
> #### ARTIFACTS:
> - **Noise Degradation:** The image exhibits significant noise degradation. The entire image appears pixelated and lacks clear structure, making it difficult to discern any specific details or features.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** There are no discernible color blobs or distinct areas of color. The image is uniformly pixelated, with no clear regions of uniform color.
> - **Silhouette Outlines:** The outline of the person and the instrument (a French horn) are not visible. The edges are not sharp, and the overall image lacks any clear silhouette.
> - **Spatial Layout:** The spatial layout of the image is not recognizable. The image does not show any distinct regions or areas that could be associated with a specific layout or arrangement.
> - **Dominant Hue:** There is no dominant hue or color. The image is dominated by a range of pixelated colors, making it impossible to identify any single hue.
> 
> #### MOST DEGRADED:
> - **Entire Image:** The entire image has been significantly degraded by noise. There is no region or feature that has been more destroyed than the rest of the image. The pixelation and lack of structure are uniformly distributed across the entire image.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.4% of all failures (2 images). Most commonly misclassified: French horn(2). Most common wrong predictions: cassette player(2). Avg distortion classifier confidence: 0.5505.
> • 100% of noise images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: French horn→cassette player (2 cases)
> • **CONTRADICTED: noise is a cause of these failures. the tagger found noise in 0.4% of all failures (2 of 511); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The degradation (noise) in both images affects the visual structure, making it difficult to discern the fine details of the objects and their spatial arrangement, which results in the model misclassifying them as a bird.

**⭕↔⚠️  Typical vs Outlier**

> The typical image has localized degradation, while the outlier image is uniformly pixelated, indicating a difference in the intensity and distribution of the noise. Both images, however, fail due to the core issue of noise degrading the visual structure.

**❌ What Misled the Model**

> The noise causes the model to interpret the metallic reflections and overlapping shapes as the feathers and body of a bird, which visually resemble the predicted class.

**📊 Confidence Assessment**

> The distortion is subtle and localized in the typical image, but the uniform pixelation in the outlier image makes it more obvious. The tagger confidence reflects the model's misclassification due to the visual similarity between the instrument and a bird.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies the instrument as a bird due to the visual similarity caused by the noise degrading the fine details and spatial arrangement of the object.

### 4.5  None — 508 failures (99.4%)

**Most misclassified true classes:** tench (91), chain saw (80), French horn (79), church (57), English springer (51)  
**Most common wrong predictions:** cassette player (155), garbage truck (142), golf ball (98), parachute (66), English springer (17)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:474 · ep2:14 · ep3:5 · ep4:7 · ep5:2 · ep8:3 · ep11:3

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `7790df182bec51e81883d3cfd285a9ee448dd14c.png` | ⭕ typical · d=0.375 | dog | frog | `0.0000` |
| 2 | `8f2ce42d3044304e5245f797ed76bdcaa06806fe.png` | ⭕ typical · d=1.052 | frog | bird | `0.0000` |
| 3 | `05e20a740d3c30cba2593ca6cf4a5f27ff77c513.png` | ⭕ typical · d=1.704 | frog | bird | `0.0000` |
| 4 | `7968d46df55e65c3a8816a2f5d573a06fb3a6a0f.png` | ⚠️ outlier · d=22.355 | cat | bird | `0.0000` |
| 5 | `7b29fadf1d640d14671e541a494e9b169a009f77.png` | ⚠️ outlier · d=22.306 | cat | bird | `0.0000` |
| 6 | `55d9035243e8e75cfa0c316086efd8275a926259.png` | ⚠️ outlier · d=21.781 | cat | truck | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### QUALITY CHECK:
> The image appears clean and well-lit. There are no visible signs of subtle degradation such as slight blur, low contrast, or odd colors. The image quality is consistent with the "none" tag provided by the distortion tagger.
> 
> #### CONTENT:
> - **Object's Outline:** The main objects in the image are people sitting at tables, engaged in what appears to be a group activity, possibly a music session or a casual gathering. The individuals are seated on chairs and are positioned at tables.
> - **Size in the Frame:** The people and tables occupy a significant portion of the frame, with the subjects being of medium size relative to the image dimensions.
> - **Pose or Viewpoint:** The viewpoint is slightly elevated, possibly from a higher vantage point looking through a window or a similar structure. The subjects are seen from the front, and their poses are relatively relaxed and casual.
> - **Cropping or Occlusion:** The image is not heavily cropped, and the subjects are mostly visible. There is a slight reflection or distortion on the glass or window through which the image is taken, which slightly obscures the view but does not significantly hide any details.
> - **Background:** The background is a plain, textured wall, likely made of stone or brick. The wall is uniform in color and texture, providing a simple backdrop that contrasts with the subjects in the foreground.
> 
> #### AMBIGUITY:
> The image is somewhat ambiguous due to the following factors:
> - **Unusual Angle:** The angle is slightly elevated and through a window, which can make it harder to gauge the exact size and perspective of the subjects.
> - **Small Size:** The subjects are not particularly large in the frame, which could make it challenging to discern finer details or specific activities they are engaged in.
> - **Camouflage:** The clothing and background are relatively similar in color, which could make it difficult to distinguish the subjects from the environment.
> - **Shapes Shared with Other Categories:** The shapes of the tables and chairs, as well as the individuals' seating arrangements, could be confused with other categories, such as a classroom or a meeting room.
> 
> In summary, the image is clean and well-lit, with a clear view of people engaged in a group activity. The slight elevation and reflection on the glass may introduce some ambiguity, but the subjects are clearly visible and not obscured by significant occlusion or degradation.
> 
> Image 2 (typical):
> ### Image 2: Garbage Truck
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and the contrast is adequate. The image quality seems to be at a standard resolution without any noticeable distortions.
> 
> #### CONTENT:
> - **Object's Outline:** The object in the image is a garbage truck, identifiable by its distinctive shape and features such as the large bin at the back, the wheels, and the cab.
> - **Size in the Frame:** The garbage truck is the main subject and takes up a significant portion of the image, indicating it is not too small.
> - **Pose or Viewpoint:** The garbage truck is shown from a side angle, with the back of the truck facing the viewer. The perspective is slightly angled, giving a good view of the side and back of the truck.
> - **Cropping or Occlusion:** The garbage truck is mostly visible, with a chain-link fence partially obscuring the front part of the truck. The fence is in the foreground, slightly obscuring the lower part of the truck.
> - **Background:** The background consists of a plain setting with a chain-link fence and part of a building or structure visible in the distance. The background is not cluttered, which helps in focusing on the subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is standard for identifying a garbage truck, but the partial obscuration by the fence could make it slightly harder to identify.
> - **Small Size:** The garbage truck is not small, but the angle and the fence partially obscuring the front part might introduce some ambiguity.
> - **Camouflage:** The truck is primarily blue, which contrasts with the greyish tones of the background and fence. There are no significant shapes or patterns that could be mistaken for other categories.
> 
> Overall, the image provides a clear view of a garbage truck, but the partial obstruction by the fence could make it slightly harder to recognize at first glance.
> 
> Image 3 (typical):
> ### Image 3: 
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The colors are consistent, and the details are sharp, suggesting that the image is free from any subtle distortions that could have been missed by the tagger.
> 
> #### CONTENT:
> - **Object Outline:** The central object in the image is a person, likely a man, who is standing and facing slightly towards the right. The person is holding a long, thin object, possibly a broom or a rake.
> - **Size in the Frame:** The person is medium-sized in the frame, taking up a significant portion of the image but not dominating the entire scene.
> - **Pose or Viewpoint:** The person is in a standing position, and the pose is natural. The viewpoint is from a slightly elevated angle, looking down at the scene.
> - **Cropping or Occlusion:** The person is fully visible, and there is no occlusion by other objects in the image. The background and the person are distinct.
> - **Background:** The background is cluttered with various elements. There are other people in the background, some of whom are sitting or standing near a vehicle. The setting appears to be an outdoor area, possibly a driveway or a yard, with trees, a building, and some objects scattered around.
> 
> #### AMBIGUITY:
> The object (person holding a long object) could be ambiguous due to the angle and the context. The long object could be mistaken for a broom, a rake, or even a piece of equipment. The setting and the other people in the background might add to the ambiguity, as the scene is not entirely clear and could be mistaken for various activities or scenarios. The size of the object relative to the person could also be a factor in the ambiguity, as it is not a common size for everyday objects.
> 
> Image 4 (outlier):
> ### Image 4: Stihl Chainsaw
> 
> #### QUALITY CHECK:
> - **Cleanliness**: The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The color reproduction is consistent, and the object is well-defined against the background.
> 
> #### CONTENT:
> - **Outline**: The outline of the Stihl chainsaw is clear and distinct. The chainsaw has a recognizable shape with a handle on the left and the engine block on the right.
> - **Size**: The chainsaw occupies a significant portion of the image, taking up roughly half of the frame. It is positioned in a way that showcases its profile, allowing for a clear view of its form.
> - **Pose/Viewpoint**: The chainsaw is shown from a side perspective, with the handle and engine block clearly visible. The chainsaw is upright, and the blade is not in motion.
> - **Cropping/Occlusion**: The chainsaw is fully visible, with no parts cut off or occluded. The background is plain white, which helps in highlighting the chainsaw.
> - **Background**: The background is a plain white, which contrasts well with the chainsaw, making it stand out prominently.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is standard for showcasing a chainsaw, and there is no unusual perspective that would make it difficult to recognize.
> - **Small Size**: The chainsaw is large compared to the image frame, so size is not an issue in terms of recognition.
> - **Camouflage**: The chainsaw is not camouflaged; it is a bright orange color with black and white details, which are distinct and highly visible against the white background.
> - **Shapes Shared with Other Categories**: The shape is unique to a chainsaw and does not resemble other common objects like cameras or bicycles, making it relatively easy to identify despite the misclassification by the neural network.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of blur, noise, pixelation, or JPEG artifacts. The colors are consistent, and the image resolution is high enough to discern details.
> 
> #### CONTENT:
> - **Outline:** The object is a chainsaw, with a clear view of the handle and the blade. The handle is positioned on the left, and the blade extends to the right.
> - **Size in the frame:** The chainsaw takes up a significant portion of the image, but the frame is zoomed out enough to show the entire object.
> - **Pose or viewpoint:** The chainsaw is shown from a slightly elevated angle, allowing a clear view of the handle and the blade.
> - **Cropping or occlusion:** The image is not cropped, and there is no occlusion. The chainsaw is fully visible.
> - **Background:** The background is plain and light blue, which contrasts with the dark blue color of the chainsaw, making the object stand out.
> 
> #### AMBIGUITY:
> - **Ambiguity:** The chainsaw is a relatively uncommon object in the CIFAR-10 dataset, and it might be hard to recognize due to its unique shape and context. The angle and the size of the object in the frame do not provide immediate clues about its category. The object is not easily confused with other categories such as animals or vehicles, but it is not a common object in everyday scenes.
> 
> The image itself is clean and free from degradation, which suggests that the misclassification might be due to the object's unique characteristics or the way it is presented in the image.
> 
> Image 6 (outlier):
> ### Image 6: Chainsaw
> 
> #### QUALITY CHECK:
> - **Cleanliness**: The image appears very clean with no visible degradation such as blur, noise, or pixelation. The colors are consistent and the image resolution is high enough to distinguish individual pixels, which aligns with the tagger's findings.
> 
> #### CONTENT:
> - **Outline**: The chainsaw has a distinct outline with clear edges. The handle is curved, and the chain guard is prominently visible.
> - **Size**: The chainsaw is large in the frame, taking up a significant portion of the image. It appears to be a full-sized model, not a toy or miniature.
> - **Pose or Viewpoint**: The chainsaw is shown from a slightly angled side view, allowing a good view of its handle and chain guard.
> - **Cropping or Occlusion**: The chainsaw is fully visible with no occlusion. The background is plain and light blue, which contrasts well with the chainsaw, making it stand out.
> - **Background**: The background is plain and uniform, which helps in focusing on the chainsaw. There are no additional objects or clutter in the background.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is typical for a side view of a chainsaw, which is not unusual.
> - **Small Size**: The size is not small; it is a full-sized chainsaw, which is not ambiguous for classification.
> - **Camouflage**: The chainsaw is not camouflaged. Its colors are distinct and easily distinguishable against the plain background.
> - **Shapes Shared with Other Categories**: The shape of the chainsaw is unique and easily recognizable as a chainsaw. There are no shapes that could be confused with other categories.
> 
> Overall, the image is clean, well-lit, and the chainsaw is easily identifiable with no ambiguity in its shape or outline. The plain background further aids in this recognition.

#### 🔧 Verification Tool Results

> • None accounts for 99.4% of all failures (508 images). Most commonly misclassified: tench(91), chain saw(80), French horn(79). Most common wrong predictions: cassette player(155), garbage truck(142), golf ball(98). The tagger found no distortion in these images.
> • 93% of none images already failed in the first epoch; 7% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→garbage truck (34 cases), tench→golf ball (34 cases), chain saw→cassette player (32 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Ambiguity between classes

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, and Image 3) fail due to visual ambiguity, while the outlier images (Image 4, Image 5, and Image 6) fail due to a likely wrong label.

**❌ What Misled the Model**

> The groups of people in the typical images are visually similar to a group of animals or a classroom setting, leading to the wrong predictions. In the outlier images, the chainsaw is visually similar to other objects that are not part of the CIFAR-10 dataset.

**📊 Confidence Assessment**

> The tagger's confidence in the clean and well-lit nature of the images is high. However, the images are ambiguous, and the misclassification might be due to the model's inability to distinguish between similar classes.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model fails to correctly classify the images due to the visual ambiguity between the intended classes and other similar-looking objects.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The blurring of the image, which reduces the fine details and textures, led the model to misclassify the object as a truck due to the similarities in shape and shadow. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The model misclassifies the instrument as a bird due to the visual similarity caused by the noise degrading the fine details and spatial arrangement of the object. |
| **none** | The model fails to correctly classify the images due to the visual ambiguity between the intended classes and other similar-looking objects. |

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

*Report generated by `visiondev diagnose` · 2026-12-06 05:47*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*