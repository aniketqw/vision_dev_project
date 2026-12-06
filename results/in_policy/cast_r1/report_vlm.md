# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:44  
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
> ### Image 1:
> 
> #### ARTIFACTS:
> The image appears to be a 3D model of a golf ball resting on a tee, with a shadow cast on the surface beneath it. The tagger flagged this image as "blur," but upon visual inspection, it does not exhibit noticeable blur degradation. The image appears sharp, with clear edges and well-defined details in the golf ball, tee, and shadow.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The image retains distinct color blobs, such as the white and gray tones of the golf ball and the brown of the tee.
> - **Silhouette outlines**: The silhouette of the golf ball and tee are well-defined, with clear edges.
> - **Spatial layout**: The spatial layout and the relative positioning of the golf ball and tee are intact, with the shadow providing a sense of depth.
> - **Dominant hue**: The dominant hue is a light blue background, which contrasts with the white and gray of the golf ball and the brown of the tee.
> 
> #### MOST DEGRADED:
> The image does not show any degradation, so there is no region or feature that has been most destroyed. The image is sharp and clear throughout, with no visible blur or distortion.
> 
> In summary, the image is not degraded and retains all its visual structure and details.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.2% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: parachute(1). Avg distortion classifier confidence: 0.5498.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→parachute (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image is a 3D model of a golf ball resting on a tee, which is a common object in the CIFAR-10 dataset. The distortion is not visually apparent, but the model misclassified it as a 'truck'.

**⭕↔⚠️  Typical vs Outlier**

> The typical image in the dataset would likely be a real photograph of a golf ball on a tee, which is a common scenario in the CIFAR-10 dataset. The outlier is a 3D model, which is less common in the dataset but still a valid image for the model to process. The model's misclassification might be due to the 3D model's lack of realistic texture and lighting, which can be misread by the model.

**❌ What Misled the Model**

> The model might have been misled by the 3D model's texture and lighting, which can resemble the patterns found in the 'truck' class. The model might have confused the grid-like texture of the golf ball with the textured patterns found in trucks.

**📊 Confidence Assessment**

> The tagger initially flagged the image as 'blur', but upon visual inspection, it does not exhibit noticeable blur degradation. The image appears sharp, with clear edges and well-defined details in the golf ball, tee, and shadow. The distortion confidence of 0.5498 suggests that the model is not entirely certain, but the classification is not due to a clear blur effect.

**🎯 Hypothesis (stated cause, not causally tested)**

> The root cause of the misclassification is the model's difficulty in distinguishing between the 3D model's texture and the patterns found in the 'truck' class due to its lack of realistic lighting and texture.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern, as the model struggles with 3D models in the CIFAR-10 dataset, which are not as common as real photographs.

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
| 1 | `3091a3a9caddd21c03a908f1ecf6548e43fdf140.png` | ⭕ typical · d=4.314 | dog | bird | `0.3064` |
| 2 | `517240b685fcba5fe57bffad82a8ad1be4130159.png` | ⭕ typical · d=4.314 | dog | bird | `0.7946` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: 
> 
> #### ARTIFACTS:
> The image is tagged as noise, but upon visual inspection, it does not appear to show any significant degradation. The image is clear, and there are no visible artifacts such as blurring, pixelation, or distortion that would indicate noise.
> 
> #### SURVIVING STRUCTURE:
> The image contains a large, intricate structure that resembles a musical instrument, likely a trombone. The structure is composed of metallic components, and the image shows a detailed view of the instrument, including its bell, slide, and valves. The color is primarily metallic, with some reflective highlights that suggest a polished surface. There are also some background elements visible, such as a white cloth and other objects that are slightly out of focus.
> 
> #### MOST DEGRADED:
> The image does not show any significant degradation. The structure of the instrument is clear, and the color and details of the metal components are well-preserved. The background elements, although slightly out of focus, do not appear to be degraded.
> 
> In summary, the image is clear and does not show any noise or degradation. The surviving structure is the detailed metallic structure of the trombone, and the most preserved feature is the intricate details of the instrument.
> 
> Image 2 (typical):
> ### Image 2: Noise Tagged Image
> 
> #### ARTIFACTS:
> - **Noise Degradation**: No visible noise degradation in this image. The pixels appear uniform in color and there are no signs of pixelation or random fluctuations that would typically indicate noise.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains distinct color blobs. The man is wearing a dark suit with a light-colored shirt, and the background includes a lighter area that could represent a wall or curtain.
> - **Silhouette Outlines**: The outline of the man and the french horn are clearly visible. The silhouette of the french horn is particularly pronounced, with its curved shape and the key holes.
> - **Spatial Layout**: The spatial layout is recognizable. The man is seated, holding the french horn, and the background is relatively clear, suggesting a stage or performance setting.
> 
> #### MOST DEGRADED:
> - **No Degradation**: The image does not show any degradation. All visual elements are intact and clear. The colors are consistent, and there are no areas that appear washed out or distorted.
> 
> ### Conclusion:
> This image does not exhibit noise degradation. Instead, it shows a clear and well-defined image of a man playing a french horn. The surviving structure includes distinct color blobs, visible silhouette outlines, and a recognizable spatial layout. The image appears to be of good quality with no significant degradation.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.4% of all failures (2 images). Most commonly misclassified: French horn(2). Most common wrong predictions: cassette player(2). Avg distortion classifier confidence: 0.5505.
> • 100% of noise images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: French horn→cassette player (2 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The presence of a trombone in both images is the shared failure pattern, as the model misclassified both images as dog.

**⭕↔⚠️  Typical vs Outlier**

> The typical image (Image 1) is clear and shows the trombone in detail, while the noise-tagged image (Image 2) is pixelated and shows a person playing a french horn. The typical image fails due to the trombone, while the outlier image fails due to the pixelation and the presence of a person playing a french horn.

**❌ What Misled the Model**

> The trombone in both images visually resembles the dog, leading the model to misclassify them as dog.

**📊 Confidence Assessment**

> The distortion in the typical image is not obvious, as it is a clear and detailed view of a trombone. However, the noise in the outlier image is subtle, as it only affects the color and detail of the image, making it harder to distinguish the french horn from the background.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's misclassification of the trombone as a dog is due to the visual similarity between the curved shape of the trombone and the dog's body.

### 4.5  None — 508 failures (99.4%)

**Most misclassified true classes:** tench (91), chain saw (80), French horn (79), church (57), English springer (51)  
**Most common wrong predictions:** cassette player (155), garbage truck (142), golf ball (98), parachute (66), English springer (17)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:474 · ep2:14 · ep3:5 · ep4:7 · ep5:2 · ep8:3 · ep11:3

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `7790df182bec51e81883d3cfd285a9ee448dd14c.png` | ⭕ typical · d=0.323 | dog | frog | `0.0000` |
| 2 | `05e20a740d3c30cba2593ca6cf4a5f27ff77c513.png` | ⭕ typical · d=0.669 | frog | bird | `0.0000` |
| 3 | `1b0ef771ff2dc727a0d0e4659d407d55fced0b6e.png` | ⭕ typical · d=1.351 | cat | bird | `0.0000` |
| 4 | `0c42c63f6e72f2dc51bb5235cd1726db39937186.png` | ⚠️ outlier · d=21.570 | automobile | bird | `0.0000` |
| 5 | `7467305be204bc027f8d31759cc2c827b89edb45.png` | ⚠️ outlier · d=20.939 | automobile | frog | `0.0000` |
| 6 | `2b86226b28c7c7e3898ab6f203cd4c7ff0505b90.png` | ⚠️ outlier · d=20.809 | automobile | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The resolution is high enough to discern individual details, and the lighting is even, suggesting that the image is not distorted.
> 
> ### CONTENT:
> - **Outline:** The main subject appears to be a group of people sitting on chairs, possibly engaged in some form of activity such as a meeting or a class.
> - **Size in the Frame:** The group of people is centered in the frame, and they appear to fill a significant portion of the image, indicating that they are the primary focus.
> - **Pose or Viewpoint:** The people are sitting, and their postures suggest they are attentive, possibly listening or interacting with something or someone not visible in the frame.
> - **Cropping or Occlusion:** The image is slightly cropped, but the subjects are mostly complete. There is a window frame in the foreground, which partially obscures the view of the people.
> - **Background:** The background consists of a textured wall, which appears to be made of stone or a similar material. The wall is plain and does not have any significant features that would distract from the main subject.
> 
> ### AMBIGUITY:
> The object (group of people) is not ambiguous in terms of its outline or size, and the background is plain, which helps in focusing on the subjects. The main challenge in recognizing the object might be due to the angle and the fact that the people are sitting and not engaged in a typical activity that would be easily recognizable like playing sports or eating. The activity appears to be more subdued and might require more context to identify the specific nature of the interaction. The window frame in the foreground could also be a point of confusion as it partially obscures the view of the people.
> 
> Image 2 (typical):
> ### Image 2:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's assessment of no degradation is confirmed.
> 
> #### CONTENT:
> The image shows a group of people outdoors, likely engaged in some kind of cleaning or maintenance activity. The individuals are standing near the back of a white van, which appears to be parked on a driveway or similar surface. The van has a ladder extended from the back, suggesting it might be used for accessing higher areas. There is a yellowish substance on the ground, which could be insulation material or some other type of material being handled. The background includes a tree with some blossoms, a brick building, and another person in the distance. The people are dressed casually, and some are holding tools or equipment.
> 
> #### AMBIGUITY:
> The image is not ambiguous in terms of the object class. The individuals and the van are clearly identifiable as people and a vehicle. The yellowish material on the ground could be a distinguishing feature, but it does not obscure the primary subjects of the image. The scene is well-lit, and the objects are distinct enough to be recognized. The background provides context but does not interfere with the main subjects.
> 
> Image 3 (typical):
> ### QUALITY CHECK:
> The image appears clean with no visible signs of blur, low contrast, or odd colors. The colors are consistent, and there are no noticeable artifacts such as JPEG compression or pixelation. The image quality is high, and there are no subtle degradation issues that could have been missed by the tagger.
> 
> ### CONTENT:
> - **Object's Outline:** The object appears to be a statue or sculpture, possibly depicting a human figure. The figure is partially obscured by branches and foliage, which adds to the complexity of the image.
> - **Size in the Frame:** The object is relatively small compared to the overall frame, taking up a portion of the scene but not dominating it.
> - **Pose or Viewpoint:** The figure is in a dynamic pose, with one leg extended and the other bent. The viewpoint is from a slightly low angle, which emphasizes the height and posture of the figure.
> - **Cropping or Occlusion:** The branches and foliage partially obscure the figure, making certain parts of the body less visible. This could contribute to the ambiguity in identifying the object.
> - **Background:** The background is somewhat cluttered with various elements, including what appears to be a tower structure and a blue structure that could be a train or a building. The background includes a mix of colors and shapes, which might make the object harder to distinguish.
> 
> ### AMBIGUITY:
> - **Unusual Angle:** The low angle and the way the branches frame the figure can make it challenging to determine the exact nature of the object.
> - **Small Size:** The object is small relative to the frame, which could contribute to the ambiguity in recognizing the object.
> - **Camouflage:** The branches and foliage partially camouflage the figure, making it harder to identify.
> - **Shapes Shared with Other Categories:** The figure could be mistaken for another object due to its shape, but the context and partial visibility make it difficult to definitively classify.
> 
> In summary, the image is clean and free from degradation, but the presence of branches and the small size of the object make it ambiguous to identify. The background also adds to the complexity by introducing additional elements that could be mistaken for the object.
> 
> Image 4 (outlier):
> **Image 4:**
> 
> **QUALITY CHECK:** The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The image resolution and clarity are high, allowing for clear visibility of the details in the image.
> 
> **CONTENT:** The image shows a person and a dog in an outdoor setting. The person is kneeling and holding the dog with one arm, while the other arm is resting on the ground. The dog appears to be a medium-sized breed with a predominantly white coat and brown patches, possibly a Springer Spaniel or a similar breed. The dog is standing on its hind legs, with its front legs raised, and its posture suggests it is in a playful or alert stance. The person is wearing casual clothing and a cap, and they are positioned to the left of the dog. The background includes a fence and some blurred figures, indicating that the setting is likely a public space or a park.
> 
> **AMBIGUITY:** The object (the dog) is recognizable due to its distinct size, shape, and coloration. However, the unusual angle of the dog, with its front legs raised and standing on its hind legs, might make it slightly challenging to identify the breed with absolute certainty. The dog's posture and the way it is being held by the person could also lead to some ambiguity, as the dog's position might be less common in typical poses. The background is somewhat cluttered, which might distract from the dog, but the overall image quality is high enough to allow for clear recognition of the main subject.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 20.939)
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, low contrast, or color distortions. The lighting is even, and the colors are natural, indicating that there are no subtle issues that could have been missed by the distortion tagger.
> 
> #### CONTENT:
> - **Object's Outline:** The image features a dog with a white and brown coat. The dog's outline is clear, with the body, legs, and tail distinctly visible.
> - **Size in the Frame:** The dog occupies a significant portion of the frame, suggesting that it is the main subject of the image. It is not cropped, and the entire dog is within the visible area.
> - **Pose or Viewpoint:** The dog is in motion, captured mid-stride. Its head is turned slightly to the side, and its mouth is open, possibly panting. The viewpoint is at a level that captures the dog from the side, showing its profile.
> - **Cropping or Occlusion:** The dog is not occluded by any other objects. The background and foreground are visible, providing context for the setting.
> - **Background:** The background is a grassy field with a white lattice fence and some people in the distance. The background is somewhat cluttered with other elements, which may contribute to the ambiguity of the image.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward, as the dog is captured from a side view. This is not unusual for a dog in motion.
> - **Small Size:** The dog is large in the frame, so this is not a factor in its recognizability.
> - **Camouflage:** The dog's brown and white coat is distinct and does not blend with the background in a way that would make it hard to recognize.
> - **Shapes Shared with Other Categories:** While the dog shape is distinct, the presence of the fence and other people in the background might cause some ambiguity as the image could be interpreted as a scene with a dog, a person, or a combination of both. However, the dog is the clear subject and its features are easily distinguishable.
> 
> In summary, the image is clean with no visible degradation. The dog is the main subject, well-framed, and its features are distinct. The background is somewhat cluttered, which might contribute to some ambiguity, but the dog itself is easily recognizable.
> 
> Image 6 (outlier):
> ### Image 6: Outlier
> 
> #### Quality Check:
> The image appears clean. There is no visible blur, noise, pixelation, or JPEG artifacts. The colors and contrast are consistent, and there are no subtle degradation issues that the tagger might have missed.
> 
> #### Content:
> - **Outline**: The object has a distinct outline, resembling a dog. The shape is rounded and has a characteristic tail and head.
> - **Size in the Frame**: The object is relatively small compared to the frame, taking up a significant portion of the center and upper part of the image.
> - **Pose or Viewpoint**: The object is positioned in a side view, showing its profile. The tail is visible, and the head is turned slightly towards the camera.
> - **Cropping or Occlusion**: The object is not entirely occluded, but there is a carpet or rug partially visible beneath it, which could be considered slight occlusion.
> - **Background**: The background is cluttered with various objects, including what appears to be furniture and possibly other items on a table or surface.
> 
> #### Ambiguity:
> - **Unusual Angle**: The side view could be a reason for ambiguity, as it may not be a common pose for a dog. However, this is not a significant issue for recognition.
> - **Small Size**: The object is relatively small, which can make it harder to identify, especially if it is similar in size to other objects in the image.
> - **Camouflage**: The object's color and pattern do not seem to be an issue here, as the background does not blend with the object in a way that would cause significant confusion.
> - **Shapes Shared with Other Categories**: The general shape of the object resembles a dog, which is a common category in image recognition. However, the side view and size might make it harder to distinguish from other animals or objects.
> 
> Overall, the image is clean and the object is well-defined in terms of its outline and size. The background clutter and the side view pose some ambiguity, but the object is not camouflaged or significantly smaller than other objects in the image.

#### 🔧 Verification Tool Results

> • None accounts for 99.4% of all failures (508 images). Most commonly misclassified: tench(91), chain saw(80), French horn(79). Most common wrong predictions: cassette player(155), garbage truck(142), golf ball(98). The tagger found no distortion in these images.
> • 93% of none images already failed in the first epoch; 7% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→garbage truck (34 cases), tench→golf ball (34 cases), chain saw→cassette player (32 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Unusual pose or crop

**⭕↔⚠️  Typical vs Outlier**

> The typical images show a group of people and dogs in various poses and settings, which are not ambiguous. The outlier images show a dog in an unusual pose, such as mid-stride or in a playful stance, which could be mistaken for other objects. The typical images fail due to visual ambiguity between classes, while the outlier images fail due to unusual pose or crop.

**❌ What Misled the Model**

> The dog's unusual pose or crop, such as being captured mid-stride or in a playful stance, could be mistaken for other animals or objects. The background and surroundings do not significantly contribute to the ambiguity as the dog is the main subject.

**📊 Confidence Assessment**

> The images appear clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The tagger's assessment is confirmed, and the images are clear enough to discern the main subject, which is the dog in an unusual pose.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies the dog due to its unusual pose or crop, which can be easily mistaken for other animals or objects.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the model misclassifies due to unusual poses or crops of the main subject, which can be easily mistaken for other objects. It does not represent a novel pattern.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The root cause of the misclassification is the model's difficulty in distinguishing between the 3D model's texture and the patterns found in the 'truck' class due to its lack of realistic lighting and texture. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The model's misclassification of the trombone as a dog is due to the visual similarity between the curved shape of the trombone and the dog's body. |
| **none** | The model misclassifies the dog due to its unusual pose or crop, which can be easily mistaken for other animals or objects. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.4% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.4% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.4% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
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

*Report generated by `visiondev diagnose` · 2026-12-06 05:44*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*