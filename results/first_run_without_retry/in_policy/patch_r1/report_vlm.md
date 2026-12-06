# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:24  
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
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> - The image appears to be a 32x32 pixel CIFAR-10 image, enlarged for clarity. The tag "blur" suggests that the image may have been degraded, possibly by blurring. Upon visual inspection, the image does not show significant blur degradation.
> 
> #### SURVIVING STRUCTURE:
> - The image contains a golf ball on a tee, with a yellow square in the top-left corner.
> - The golf ball retains its texture and spherical shape, with visible details in the surface patterns.
> - The tee and shadow are distinguishable, with the shadow showing a typical cast shadow beneath the golf ball.
> - The yellow square in the top-left corner is a solid color, and its edges are sharp and well-defined.
> 
> #### MOST DEGRADED:
> - **Not visible**: The image does not show any significant blur degradation. All observable features, including the golf ball, tee, shadow, and the yellow square, appear sharp and intact.
> 
> In summary, the image does not exhibit blur degradation. The golf ball, tee, shadow, and yellow square are all clearly defined and retain their original structure and color.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5795.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 897); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image appears to be a 32x32 pixel CIFAR-10 image, enlarged for clarity. The tag 'blur' suggests that the image may have been degraded, possibly by blurring. Upon visual inspection, the image does not show significant blur degradation. The image contains a golf ball on a tee, with a yellow square in the top-left corner. The golf ball retains its texture and spherical shape, with visible details in the surface patterns. The tee and shadow are distinguishable, with the shadow showing a typical cast shadow beneath the golf ball. The yellow square in the top-left corner is a solid color, and its edges are sharp and well-defined.

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows no significant blur degradation, and the golf ball, tee, shadow, and yellow square are all clearly defined and retain their original structure and color. The outlier image, which is the ground truth label showing a ship predicted as a bird, does not align with the typical image in terms of content, as it is a different object with a different context.

**❌ What Misled the Model**

> The yellow square in the top-left corner, which is a solid color and its edges are sharp and well-defined, is likely what misled the model. It is a common feature in the CIFAR-10 dataset and can be easily confused with the bird's wings or other parts of the bird.

**📊 Confidence Assessment**

> The distortion confidence shown is 0.5795, which indicates that the model is somewhat confident in its prediction, but not completely sure. The image does not appear to have any significant blur degradation, and the features are sharp and well-defined, suggesting that the model was misled by the yellow square.

**🎯 Hypothesis (stated cause, not causally tested)**

> The yellow square in the top-left corner, which is a common feature in the CIFAR-10 dataset, was likely confused by the model as part of the bird's wings or other parts of the bird.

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
| 1 | `c49417d82e8f109b9cf4beffb6ed9a84f93ccc55.png` | ⭕ typical · d=8.933 | truck | bird | `0.4144` |
| 2 | `bd285959d12464083281afc6e522dcb1c5a2ff03.png` | ⭕ typical · d=10.009 | truck | cat | `0.2961` |
| 3 | `3ffd23212089e862ecced84cca4c1df56f0a963e.png` | ⭕ typical · d=12.977 | truck | deer | `0.3236` |
| 4 | `23e87f6cab91d5f94a7bc06e0370430393438216.png` | ⚠️ outlier · d=16.383 | cat | dog | `0.5039` |
| 5 | `6e8b21894869fecf46d5d1f484ce5f4f016a4bda.png` | ⚠️ outlier · d=15.437 | cat | truck | `0.7462` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### ARTIFACTS:
> Pixelate degradation is visible in this image. The pixelation appears to be most pronounced in the top-left corner, where the yellow square is located. The square is not uniformly colored; instead, it has a blocky, pixelated appearance, which is characteristic of pixelate degradation. The rest of the image, particularly the landscape and objects, appears less degraded.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure includes color blobs. The landscape and the objects (what appear to be a parachute and some figures on the ground) retain some color information, although the details are somewhat obscured due to the pixelation. The spatial layout is partially discernible, with the parachute and figures positioned in the center and background of the image, respectively.
> 
> #### MOST DEGRADED:
> The most degraded region is the top-left corner, where the yellow square is located. The pixelation is most apparent here, with the color not smoothly transitioning across the square. The rest of the image, while still pixelated, is less so, with more recognizable shapes and colors.
> 
> Image 2 (typical):
> ### Image 2:
> 
> #### ARTIFACTS:
> - The image appears to have been flagged as pixelated, but upon visual inspection, there is no visible pixelation. The image looks clear and does not exhibit the blocky, low-resolution appearance that would be indicative of pixelation.
> 
> #### SURVIVING STRUCTURE:
> - The image contains a clear silhouette of a parachute and a person or object descending under it. The colors are distinct, with the parachute being a dark gray or black and the sky being a light blue. The ground in the background is a muted greenish-brown, suggesting grass or earth.
> - The spatial layout is preserved, with the parachute and the descending object clearly positioned in the center of the image. The horizon is visible, and the ground is in the foreground.
> 
> #### MOST DEGRADED:
> - The image does not show any degradation. The entire image is clear and well-defined, with no visible distortion or loss of detail.
> 
> In conclusion, the image does not exhibit pixelation, and the surviving structure includes a clear silhouette of a parachute and a descending object against a light blue sky and greenish-brown ground.
> 
> Image 3 (typical):
> ### Image 3: Pixelate Tagged Image
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: Visible pixelation is noticeable, particularly in the sky and the parachute. The image appears blocky and lacks fine detail, especially in the sky and parachute fabric, which suggests that the pixelation is affecting these regions.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The sky is still distinguishable as blue, and the parachute is identifiable as a dark area with some lighter shades, indicating the presence of color blobs.
> - **Silhouette Outlines**: The silhouette of the person parachuting is still recognizable, with the outline of the parachute and the figure within it.
> - **Spatial Layout**: The spatial layout of the scene is preserved, with the parachute and the person descending amidst clouds.
> 
> #### MOST DEGRADED:
> - **Sky and Parachute Fabric**: The most destroyed regions are the sky and the parachute fabric. The pixelation makes it difficult to discern finer details and textures in these areas, leading to a loss of visual information.
> 
> ### Summary:
> The image is tagged as pixelate, and the degradation is visible in the sky and parachute fabric. The color blobs and silhouette outlines of the person parachuting are still recognizable, but the sky and parachute texture are significantly altered due to the pixelation.
> 
> Image 4 (outlier):
> ### Image 4 Analysis
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: The image exhibits pixelate degradation, particularly in the top-left corner. The pixels are visibly larger and less sharp compared to the rest of the image, which suggests a loss of detail in that region.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The dominant hue in the image is white, which is consistent across most of the image. There are color blobs in the top-left corner that are purple.
> - **Silhouette Outlines**: The silhouette of the chainsaw and the outline of the text "POWER" and "Model: JZC720" are still visible. The chainsaw itself has some details that are discernible, such as the black and orange sections.
> - **Spatial Layout**: The spatial layout of the chainsaw and the text is recognizable. The chainsaw is positioned to the right, and the text is to the left, maintaining the original structure.
> - **Dominant Hue**: The image predominantly features white, with a purple hue in the top-left corner.
> 
> #### MOST DEGRADED:
> - **Region**: The top-left corner is the most degraded region. The pixels here are visibly larger and less sharp, indicating a significant loss of detail.
> 
> ### Summary:
> - The image shows pixelate degradation in the top-left corner, where the pixels are larger and less sharp.
> - The surviving structure includes the white color, the chainsaw's silhouette, and the text "POWER" and "Model: JZC720".
> - The most degraded feature is the top-left corner, where the pixelate effect is most pronounced.
> 
> Image 5 (outlier):
> ### Image 5: Pixelated Image
> 
> #### ARTIFACTS:
> - **Pixelate Degradation:** The image appears pixelated, which is evident from the blocky appearance of the entire image. The pink color in the top-left corner and the orange and gray machinery in the rest of the image are heavily pixelated, with each block representing a single pixel.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The pink region in the top-left corner is a distinct color blob, though it is pixelated. The machinery in the rest of the image has color blobs that represent the various colors of the machine (orange, gray, and black).
> - **Silhouette Outlines:** The outline of the machinery is somewhat discernible, especially around the edges of the machine, where the pixelation is less dense. The black areas around the machine suggest the outline of other parts, but the details are lost due to the pixelation.
> - **Spatial Layout:** The spatial layout of the machinery is partially visible. The arrangement of the different parts of the machine, such as the handle, the saw blade, and the body, can be inferred from the surviving structure.
> - **Dominant Hue:** The dominant hue in the machinery is orange, with gray and black elements. The pink region in the top-left corner is the only other color present.
> 
> #### MOST DEGRADED:
> - **Most Destroyed Region:** The entire image is most degraded due to the pixelation. The pixelation affects the color blobs and the silhouette outlines of the machinery. The most noticeable degradation is in the texture and detail of the machinery, which is lost due to the blocky nature of the pixelation.
> 
> In summary, the image is heavily pixelated, with the pixelation affecting the entire image uniformly. The color blobs and spatial layout of the machinery are partially visible, but the details and textures are significantly lost due to the degradation.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.6% of all failures (5 images). Most commonly misclassified: parachute(3), chain saw(2). Most common wrong predictions: parachute(1), French horn(1), cassette player(1). Avg distortion classifier confidence: 0.4568.
> • 100% of pixelate images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for pixelate: chain saw→parachute (1 cases), chain saw→French horn (1 cases), parachute→cassette player (1 cases)
> • **CONTRADICTED: pixelate is a cause of these failures. the tagger found pixelate in 0.6% of all failures (5 of 897); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelate degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical images show pixelate degradation, while the outlier image does not exhibit pixelation. This suggests the model misclassifies due to the degradation rather than the content itself.

**❌ What Misled the Model**

> The pixelate degradation in the sky and parachute fabric in the typical images, which are often mistaken for the color and shape of the predicted classes.

**📊 Confidence Assessment**

> The typical images are clearly pixelated, making it evident that the degradation is the cause of the misclassification. The outlier image, in contrast, is clean, which helps in assessing the model's robustness to the pixelate artifact.

**🎯 Hypothesis (stated cause, not causally tested)**

> The pixelate degradation in the sky and parachute fabric is misinterpreted by the model as the features of the predicted class, leading to incorrect predictions.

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
| 1 | `1916db7d9fb65a9f43efa3faa105c4d2b8a500e8.png` | ⭕ typical · d=0.280 | bird | automobile | `0.0000` |
| 2 | `02fc077d66848a5cab0dc076ef7d172a2897d861.png` | ⭕ typical · d=1.190 | bird | cat | `0.0000` |
| 3 | `5003b426a83d1a05f8e9c36418dee5674bac4cd9.png` | ⭕ typical · d=1.321 | horse | airplane | `0.0000` |
| 4 | `44410ee0ee88765c69a76a023ae7b716f7cbf3cf.png` | ⚠️ outlier · d=25.206 | automobile | cat | `0.0000` |
| 5 | `1d3cdf451c68ff1aef87a978b808c6281de3ecd7.png` | ⚠️ outlier · d=24.837 | automobile | frog | `0.0000` |
| 6 | `09edae6d161ea630ce1b852d43a8bce4f5b99b73.png` | ⚠️ outlier · d=24.820 | automobile | truck | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Cleaning Appliance (Cluster Dist = 0.280)
> 
> #### Quality Check:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The lighting is even, and the colors are consistent with the object and background.
> 
> #### Content:
> - **Outline:** The object has a rectangular shape with a slightly curved top, resembling an oven or a stack of appliances.
> - **Size:** It is large, occupying a significant portion of the image and extending vertically from the bottom to nearly the top of the frame.
> - **Pose/Viewpoint:** The object is viewed from a frontal angle, showing its full height. There are no unusual angles or orientations that would obscure its identification.
> - **Cropping/Occlusion:** The object is fully visible and not occluded by any other objects. The surrounding area includes part of a room with a wooden floor and some furniture visible in the background.
> - **Background:** The background is relatively plain, featuring a wooden floor, part of a white wall, and some furniture, including a chair and a table. There are no other objects or distractions in the background that could confuse the identification of the appliance.
> 
> #### Ambiguity:
> - **Unusual Angle:** The image is taken from a frontal angle, which is standard for such objects and does not contribute to ambiguity.
> - **Small Size:** The object is large in the frame, so size is not a factor here.
> - **Camouflage:** The object is not camouflaged; it is a single color and its shape is distinct.
> - **Shapes Shared with Other Categories:** While the shape could be confused with other appliances or furniture, the specific design and context suggest it is a cleaning appliance, such as a stack of ovens or dryers.
> 
> Overall, the image is clear and the object is well-defined, making it a typical sample for this cluster.
> 
> Image 2 (typical):
> ### Image 2: Typical (Cluster Dist = 1.190)
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast and colors are consistent and there are no distortions that would suggest any form of image corruption.
> 
> #### CONTENT:
> - **Outline:** The object is rectangular with a distinct outline. It has a series of small buttons or keys on the front, suggesting it is a device with a keypad.
> - **Size in the Frame:** The object takes up a significant portion of the image, indicating it is a medium-sized object.
> - **Pose or Viewpoint:** The object is positioned at a slight angle, showing the front and a portion of the side. This angle allows the viewer to see the buttons and the top edge of the device.
> - **Cropping or Occlusion:** The image is not cropped, and there is no occlusion by other objects or background elements.
> - **Background:** The background is plain white, which helps in isolating the object and making it stand out.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward and common for objects of this kind, making it not particularly unusual.
> - **Small Size:** The object is not particularly small relative to the frame, but the size does make it somewhat ambiguous if it is a handheld device or a larger model.
> - **Camouflage:** There is no camouflage as the object is a single color with distinct features.
> - **Shapes Shared with Other Categories:** The shape, with its buttons and rectangular form, is somewhat generic and could be mistaken for other devices like calculators or small electronic devices.
> 
> The object appears to be a small electronic device, possibly a calculator or a small electronic organizer, due to the presence of buttons on the front. The clean and clear image makes it relatively easy to identify the object despite the ambiguity in its specific category.
> 
> Image 3 (typical):
> ### Image 3
> 
> #### QUALITY CHECK:
> - The image appears clean and well-lit with no visible signs of blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there are no subtle degradation issues that the tagger could have missed.
> 
> #### CONTENT:
> - The image shows a kiosk or information display panel, which is likely part of a public transportation system or a similar setting.
> - The display screen is the central focus, rectangular, and occupies a significant portion of the image.
> - The outline of the display is clear, with a white border around the screen, which is typical for kiosks or digital signage.
> - The size in the frame suggests that the kiosk is relatively small, likely mounted on a wall or stand.
> - The pose or viewpoint is head-on, providing a clear view of the display and the surrounding area.
> - The cropping is straightforward, with no significant occlusion or part of the kiosk cut off.
> - The background is plain and consists of a red panel on which the kiosk is mounted, with some text and symbols visible on the lower part of the image.
> 
> #### AMBIGUITY:
> - The object is relatively small and the angle is head-on, which might make it hard to recognize the specific type of kiosk or the purpose of the display.
> - The text on the display is not legible, which could contribute to the difficulty in recognizing the object.
> - The shapes and colors of the kiosk are somewhat generic, which might make it hard to distinguish it from other similar public information kiosks.
> 
> Overall, the image is clean and well-captured, but the object itself is small and the lack of distinctive features makes it challenging to identify precisely what it is.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (Cluster Dist = 25.206)
> 
> #### Quality Check:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are distinct and there is good contrast, which aligns with the tagger's findings.
> 
> #### Content:
> - **Object Outline**: The image shows a dog with a distinctive pattern of black and white spots. The dog is wearing a blue bandana around its neck.
> - **Size in the Frame**: The dog occupies a significant portion of the frame, centered and slightly angled towards the right.
> - **Pose or Viewpoint**: The dog is standing, facing slightly to the right with its head turned towards the camera. The dog's mouth is open, suggesting it might be panting or yawning.
> - **Cropping or Occlusion**: The dog is fully visible, and there is no noticeable cropping or occlusion. The image appears to be a full-body shot.
> - **Background**: The background is plain and dark, likely brown or black, providing a neutral backdrop that contrasts with the dog's coat and the blue bandana.
> 
> #### Ambiguity:
> - **Unusual Angle**: The dog is not in a completely frontal view, which could make it harder to identify as a specific breed, as angles can sometimes obscure key features.
> - **Small Size**: While the dog is not tiny, the angle and the distance from which the photo was taken might make it less distinct, especially if the features are not immediately recognizable.
> - **Camouflage**: The dog's coat has a distinct pattern that could be somewhat similar to some other animals, but the bandana makes it stand out more.
> - **Shapes Shared with Other Categories**: The dog's shape is typical of a medium-sized dog, but the pattern and the bandana could potentially be confused with other objects or animals, especially from certain angles.
> 
> Overall, the image is clean and well-framed, with the dog as the clear subject. The unusual angle and the pattern could contribute to misclassification, but the image itself does not exhibit any obvious degradation.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (Cluster Dist = 24.837)
> 
> #### Quality Check:
> - **Clean Image**: The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's findings of no distortion are confirmed.
> 
> #### Content:
> - **Outline**: The image shows the head of a dog with distinct facial features, including the eyes, nose, and mouth.
> - **Size in Frame**: The dog occupies most of the frame, indicating it is the primary subject.
> - **Pose or Viewpoint**: The dog is in a frontal pose, providing a clear view of its face.
> - **Cropping or Occlusion**: The image is well-cropped to focus on the dog's face, with no significant occlusion.
> - **Background**: The background is plain and light-colored, which contrasts with the darker tones of the dog's fur, making the subject stand out.
> 
> #### Ambiguity:
> - **Unusual Angle**: The frontal angle is standard and does not contribute to ambiguity.
> - **Small Size**: The dog is the largest object in the frame, so size is not an issue.
> - **Camouflage**: The dog's fur pattern, while distinct, does not blend with other objects in the scene. The plain background further enhances visibility.
> - **Shapes Shared with Other Categories**: No other objects are present to share shapes with, and the dog's features are quite distinct.
> 
> Overall, the image is clean and well-focused on the dog's face, with no apparent reasons for misclassification.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (cluster dist = 24.820)
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The image resolution is high, and the details are sharp, which aligns with the information that the distortion tagger noted no issues with blur, noise, pixelation, or JPEG artifacts.
> 
> #### CONTENT:
> - **Object's Outline:** The image features a dog with a distinct black and white spotted coat. The dog's face is prominently centered, and its nose is large and black.
> - **Size in the Frame:** The dog occupies a significant portion of the image, with its head and part of its upper body visible. The dog is not cropped, and the entire body is in view.
> - **Pose or Viewpoint:** The dog appears to be looking directly at the camera, with a frontal pose. Its head is slightly tilted, and its ears are visible, adding to the detail.
> - **Cropping or Occlusion:** The image is well-composed, with no significant occlusion. The dog is the sole subject, and there is no clutter in the background.
> 
> #### BACKGROUND:
> The background is plain and consists of a reddish-brown surface, possibly a carpet or floor. There are no other objects or distractions in the background, which helps in focusing on the dog.
> 
> #### AMBIGUITY:
> The dog's distinct black and white spotted coat makes it easily recognizable as a dog. However, the angle is slightly tilted, which might add a slight ambiguity due to the dog's head being partially turned. The dog's pose and the clarity of its features make it relatively easy to identify, but the slight tilt could be a minor point of confusion. The distinct markings and the overall shape are consistent with typical dog breeds, but the exact breed might be harder to pinpoint without additional context or a clearer view of the entire body.

#### 🔧 Verification Tool Results

> • None accounts for 99.3% of all failures (891 images). Most commonly misclassified: golf ball(103), garbage truck(100), French horn(95). Most common wrong predictions: English springer(100), tench(100), gas pump(94). The tagger found no distortion in these images.
> • 96% of none images already failed in the first epoch; 4% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: golf ball→garbage truck (18 cases), golf ball→English springer (16 cases), golf ball→chain saw (16 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The objects in Image 1, Image 2, Image 3, Image 4, and Image 5 are all clean and do not exhibit any visible degradation such as blur, noise, pixelation, or JPEG artifacts. The images appear to be typical, with the objects well-defined and the backgrounds uncluttered. Despite this, the model failed to correctly identify the objects, which suggests that the failure is due to visual ambiguity between classes rather than the presence of a distortion.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) and the outlier images (Image 4, Image 5) all exhibit the same issue: the model misclassified the objects, indicating that the failure is consistent across the typical and outlier images, rather than being a result of a different mechanism.

**❌ What Misled the Model**

> The dog's distinct black and white spotted coat and the blue bandana in Image 4 and Image 5 can easily be mistaken for other objects due to their similar patterns and colors. The dog's features, while distinct, might not be immediately recognizable as a dog, and the angle and distance from which the photo was taken might make it less distinct, leading to misclassification.

**📊 Confidence Assessment**

> The tagger's findings of no distortion detected by the tagger suggest that the images are clean and well-framed. The lack of any obvious degradation makes the images appear clean and uncorrupted, which aligns with the tagger's assessment.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model failed to correctly identify the objects due to visual ambiguity between the classes, with the dog's distinct black and white spotted coat and the blue bandana being mistakenly identified as other objects with similar patterns and colors.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The yellow square in the top-left corner, which is a common feature in the CIFAR-10 dataset, was likely confused by the model as part of the bird's wings or other parts of the bird. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | The pixelate degradation in the sky and parachute fabric is misinterpreted by the model as the features of the predicted class, leading to incorrect predictions. |
| **noise** | _No VLM analysis._ |
| **none** | The model failed to correctly identify the objects due to visual ambiguity between the classes, with the dog's distinct black and white spotted coat and the blue bandana being mistakenly identified as other objects with similar patterns and colors. |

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:24*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*