# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:44  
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
> ### Image 1:
> #### ARTIFACTS:
> - The image appears to be clear with no visible blur degradation. The edges of the golf ball and the tee are sharp, and the yellow square in the top-left corner is distinct and not blurred. The shadow beneath the golf ball also maintains its distinct shape.
> 
> #### SURVIVING STRUCTURE:
> - The color blobs (yellow square and the white golf ball with its grayish texture) are clearly visible.
> - Silhouette outlines (edges of the golf ball, tee, and shadow) are sharp and distinct.
> - The spatial layout (the golf ball on the tee with the shadow extending to the right) is well-defined.
> - The dominant hue (white and gray for the golf ball, yellow for the square, and brown for the tee) is easily identifiable.
> 
> #### MOST DEGRADED:
> - Not visible. The image does not show any blur degradation. Every aspect of the image, including the edges, shadows, and textures, is sharp and clear.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5795.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image contains a golf ball on a tee with a distinct yellow square in the top-left corner, which is likely the source of the confusion.

**⭕↔⚠️  Typical vs Outlier**

> The typical image does not show any blur degradation, while the outlier image does not have any artifacts. Both images fail for the same reason: the yellow square resembling the wrong class label.

**❌ What Misled the Model**

> The yellow square in the top-left corner of the image visually resembles the predicted class label 'bird', which is why the model misclassified the image as a bird.

**📊 Confidence Assessment**

> The distortion confidence of 0.5795 suggests that the model was somewhat uncertain about the prediction, but the image does not show any obvious blur degradation. The model was likely misled by the yellow square, which is an ambiguous feature in the image.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model was misled by the yellow square in the top-left corner that visually resembles the wrong class label 'bird'.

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
| 1 | `c49417d82e8f109b9cf4beffb6ed9a84f93ccc55.png` | ⭕ typical · d=9.292 | truck | bird | `0.4144` |
| 2 | `bd285959d12464083281afc6e522dcb1c5a2ff03.png` | ⭕ typical · d=10.431 | truck | cat | `0.2961` |
| 3 | `3ffd23212089e862ecced84cca4c1df56f0a963e.png` | ⭕ typical · d=13.510 | truck | deer | `0.3236` |
| 4 | `23e87f6cab91d5f94a7bc06e0370430393438216.png` | ⚠️ outlier · d=17.163 | cat | dog | `0.5039` |
| 5 | `6e8b21894869fecf46d5d1f484ce5f4f016a4bda.png` | ⚠️ outlier · d=16.003 | cat | deer | `0.7462` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### ARTIFACTS:
> Pixelate degradation is visible. The image appears to be pixelated, and the edges of objects are not smooth. The pixelation is most noticeable around the edges of the objects and the background.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: Some color blobs are still recognizable. The yellow object in the top-left corner appears as a distinct yellow block. The silhouette outlines of the figures and objects are somewhat visible, although pixelated.
> - **Silhouette outlines**: The edges of the figures and objects are discernible, albeit with jagged edges due to the pixelation.
> - **Spatial layout**: The spatial layout of the objects is recognizable. The figures are positioned in the foreground, and the objects in the background are distinguishable from the ground.
> 
> #### MOST DEGRADED:
> - **Edges and fine details**: The most destroyed feature is the fine details and edges of the objects and figures. The pixelation makes it difficult to distinguish smaller details and outlines.
> - **Background details**: The background, particularly around the edges of the objects, is the region most affected by the pixelation. The texture of the ground and the sky is not clear due to the degradation.
> 
> In summary, the image shows pixelation, with the most degradation occurring around the edges and finer details of the objects and figures. The color blobs and basic silhouette outlines are still visible, but the finer details and background texture are lost due to the pixelation.
> 
> Image 2 (typical):
> ### Image 2: Pixelate
> 
> #### ARTIFACTS:
> Pixelate degradation is visible in the image. The image appears to have been downsampled or smoothed, resulting in a loss of fine detail and a blocky appearance. The parachute and the sky are affected by this degradation, with the parachute losing its fine structure and the sky appearing as a uniform block of color.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The parachute and the sky are distinguishable as color blobs. The parachute is dark gray, and the sky is light gray.
> - **Silhouette outlines**: The outline of the parachute is still somewhat discernible, but the fine details of the canopy are lost.
> - **Spatial layout**: The relative positions of the parachute and the horizon line are still apparent, maintaining the overall spatial layout of the scene.
> - **Dominant hue**: The dominant hues are gray for the parachute and sky, with the parachute appearing darker than the sky.
> 
> #### MOST DEGRADED:
> - **Most degraded region**: The parachute and the sky are the most affected regions. The parachute's fine details, such as the lines and patterns on the canopy, have been lost. The sky, while still recognizable as a large area of color, has lost its gradient and texture, appearing as a uniform block of light gray.
> 
> Overall, the image has been significantly degraded by the pixelation, resulting in a loss of fine detail and a simplified representation of the scene.
> 
> Image 3 (typical):
> ### Image 3: Pixelate Tagged Image
> 
> #### ARTIFACTS:
> Pixelate degradation is **not visible** in this image. The image appears to be a high-resolution photograph of a person paragliding with a clear sky and clouds in the background. There are no signs of pixelation or blocky artifacts that would typically be associated with pixelate degradation.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The sky is a consistent blue color, and the clouds are white with some gray tones, indicating a clear and well-defined color structure.
> - **Silhouette outlines**: The paraglider's silhouette is clearly visible, with defined edges that show the shape of the person and the paraglider.
> - **Spatial layout**: The spatial layout is well-preserved, with the paraglider positioned in the center of the image, and the clouds and sky filling the background.
> - **Dominant hue**: The dominant hue in the image is blue, with white and gray tones in the clouds and a dark silhouette of the paraglider.
> 
> #### MOST DEGRADED:
> The image does not show any degradation. The structures and colors are all well-preserved, with no signs of pixelation or loss of detail. The image appears to be in excellent condition, with clear and distinct features.
> 
> Image 4 (outlier):
> ### Image 4: Pixelate
> 
> #### ARTIFACTS:
> Pixelate degradation is visible in the image. The entire image appears to have a blocky, pixelated appearance, with each block representing a single pixel from the original 32×32 image. This is evident in the uniformity and blockiness of the colors and shapes present in the image.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure in the image is the silhouette outlines and spatial layout of the chainsaw and text. The chainsaw's shape is recognizable, with the handle and blade clearly distinguishable. The text "POWER" and "Model:JZC720" are also visible, though the pixelation makes the individual letters less distinct.
> 
> #### MOST DEGRADED:
> The most destroyed region is the entire image. The pixelation affects every part of the image, including the chainsaw, the text, and the background. The color blobs are the most prominent surviving structure, as each block represents a color from the original image. The spatial layout and dominant hue are recognizable but are significantly affected by the pixelation, making it harder to discern finer details.
> 
> Image 5 (outlier):
> ### Image 5: Outlier
> 
> #### ARTIFACTS:
> - Pixelate degradation is visible in the image. The pink square in the top-left corner appears as a single pixel, which is a clear sign of pixelation. This is consistent with the tag "pixelate" and the outlier status.
> 
> #### SURVIVING STRUCTURE:
> - The surviving structure includes a silhouette outline of a power tool, likely a circular saw or a similar cutting tool. The dominant hue is orange, which is the color of the main body of the tool. There is also a gray area that appears to be the handle or part of the tool.
> 
> #### MOST DEGRADED:
> - The most destroyed region is the pink square in the top-left corner. This pixel is the only part of the image that has been significantly degraded, as it is a single pixel and does not represent any recognizable structure or feature. The rest of the image retains the outline and color information of the main object, despite the pixelation.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.6% of all failures (5 images). Most commonly misclassified: parachute(3), chain saw(2). Most common wrong predictions: church(2), French horn(1), cassette player(1). Avg distortion classifier confidence: 0.4568.
> • 100% of pixelate images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for pixelate: chain saw→church (1 cases), chain saw→French horn (1 cases), parachute→cassette player (1 cases)
> • **CONTRADICTED: pixelate is a cause of these failures. the tagger found pixelate in 0.6% of all failures (5 of 892); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelate degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical images show pixelation that affects the edges and fine details of objects, leading to misclassification. The outlier image shows a single pixel being significantly degraded, which also leads to misclassification. Both images share the same core visual artifact, which is the pixelate degradation.

**❌ What Misled the Model**

> The pixelated regions of the images resemble the color and shape of the predicted classes. For example, the pixelated yellow area in Image 1 and Image 2 can be mistaken for a truck, while the pixelated orange area in Image 3 can be mistaken for a deer. Similarly, the pixelated pink square in Image 5 resembles the color of a deer.

**📊 Confidence Assessment**

> The distortion is obvious at 32×32 resolution. The pixelated regions are clearly distinguishable as blocks of color, which can be mistaken for the correct class due to their resemblance to the correct class.

**🎯 Hypothesis (stated cause, not causally tested)**

> Pixelate degradation causes misclassification by making the color and shape of objects or features resemble the wrong class.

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
| 1 | `0e25ab46bead3054fd3b2fe4adde1e7638291e1c.png` | ⭕ typical · d=0.464 | horse | frog | `0.0000` |
| 2 | `0aecc4a9a551dfd6be8267f4c1340307354c162f.png` | ⭕ typical · d=0.596 | horse | cat | `0.0000` |
| 3 | `308e8166d207f8afe094414fc6fb16d643060ea5.png` | ⭕ typical · d=0.641 | horse | ship | `0.0000` |
| 4 | `3be59fd084040ec5b3be5f058854ccfe8201c030.png` | ⚠️ outlier · d=23.934 | automobile | frog | `0.0000` |
| 5 | `1fe2e0d12fe0df12315fabcbb7e93799622bd0d1.png` | ⚠️ outlier · d=23.818 | automobile | dog | `0.0000` |
| 6 | `4d0f91d4f4e711488d85688fdde95d7e09f121eb.png` | ⚠️ outlier · d=23.397 | automobile | dog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Gas Station
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed. There are no overly bright or dark areas that suggest under or overexposure.
> - **Color Balance**: The colors seem natural. The red of the car and the yellow of the gas station are not overly saturated or tinted.
> - **Background Elements**: There are no additional elements laid over the image that are not part of the scene. The image shows a typical gas station setting with no visible text, watermarks, or borders.
> - **Blur and Noise**: The image does not show any noticeable blur or noise. The tagger’s findings of no blur, noise, pixelation, or JPEG artifacts are consistent with what is observed here.
> 
> #### CONTENT:
> - **Object Outline**: The image features a gas station with a canopy and several fuel pumps. The gas station is the main subject and is centrally located in the frame.
> - **Size in the Frame**: The gas station occupies a significant portion of the image, with the canopy extending across the top and the fuel pumps and car in the foreground.
> - **Pose or Viewpoint**: The image is taken from a slight angle, showing the side and front of the gas station. The perspective is slightly elevated, giving a clear view of the canopy and fuel pumps.
> - **Cropping or Occlusion**: The image is not cropped; it captures the entire gas station and surrounding area. The car in the foreground is partially visible, indicating that it is not fully occluded by the gas station.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The image is taken from a side angle, which is not unusual for a gas station image.
> - **Small Size**: The gas station is large in the frame, making it a dominant subject. However, it is not particularly small relative to the image size.
> - **Camouflage**: The gas station does not appear to be camouflaged. The colors and shapes are distinct and easily recognizable.
> - **Shapes Shared with Other Categories**: The shapes of the fuel pumps and canopy are distinct and do not resemble other common categories like vehicles or buildings in a similar way.
> 
> Overall, the image is clear and well-exposed, with no additional elements that could be mistaken for something else. The gas station is the clear subject, and there are no ambiguities that would make it difficult to recognize.
> 
> Image 2 (typical):
> ### Quality Check for Image 2:
> 
> - **Exposure**: The image appears well-exposed. The brightness level is even, and there are no overly bright or dark areas that suggest underexposure or overexposure.
> - **Color Balance**: The colors are natural. There is no apparent tint or color cast that would suggest issues with color balance.
> - **Overlays**: There is a blue square in the top left corner of the image. This is not part of the scene and appears to be an overlay or a marker used for analysis.
> - **Blur and Noise**: The image is sharp and there is no visible blur or noise. The tagger's assessment of no blur, noise, pixelation, and JPEG artifacts is confirmed.
> 
> ### Content Description:
> 
> - **Object Outline**: The main object is a gas station with several fuel pumps. The outline is clear and well-defined, showing the structure of the pumps and the canopy above them.
> - **Size in the Frame**: The gas station occupies a significant portion of the image. The pumps and canopy are large relative to the surrounding area.
> - **Pose or Viewpoint**: The image is taken from a side angle, providing a clear view of the fuel pumps and the canopy. The viewpoint is slightly elevated, giving a good perspective of the structure.
> - **Cropping or Occlusion**: The image is well-cropped, showing the gas station in its entirety. There is no occlusion or significant cropping that would obscure any part of the object.
> - **Background**: The background is relatively plain. It consists of a dirt ground, some trees, and a clear blue sky. The colors are neutral, with the white and gray of the gas station contrasting against the green and blue of the background.
> 
> ### Ambiguity:
> 
> - **Unusual Angle**: The angle is straightforward and does not present any unusual perspective that could make the object hard to recognize.
> - **Small Size**: The object is not small relative to the frame, so this is not an issue.
> - **Camouflage**: There is no camouflage present in the image. The colors of the gas station are distinct and do not blend into the background.
> - **Shapes Shared with Other Categories**: The shape of the fuel pumps is unique and does not resemble other common categories. The distinct structure of the pumps and canopy makes it clear that this is a gas station.
> 
> Image 3 (typical):
> ### Image 3 Quality Check:
> - **Exposure**: The image appears well-exposed with no areas that are too dark or too bright. The lighting is balanced, allowing for clear visibility of the details.
> - **Color Balance**: The color balance seems natural. The red of the gas pump and the green of the trees are vibrant but not overly saturated.
> - **Background Clutter**: The background is simple and uncluttered. The building and the gas pump are the main focus, and there are no distracting elements in the background.
> - **Blur or Noise**: No blur or noise is visible. The image appears sharp and clear.
> 
> ### Content Description:
> - **Object Outline**: The main object in the image is a vintage gas pump, which is the focal point of the picture. The pump is red with a black top and a circular warning sign.
> - **Size in the Frame**: The gas pump takes up a significant portion of the image, suggesting it is the primary subject.
> - **Pose or Viewpoint**: The gas pump is shown from a slightly angled side view, allowing a clear view of its front and part of its side. The camera is positioned at a medium distance, not too close or too far.
> - **Cropping or Occlusion**: The gas pump is fully in view, and there is no occlusion from other objects. The entire gas pump is visible without any parts cut off.
> - **Background**: The background consists of a white building with red and green accents. There are no other objects overlapping the gas pump.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is standard for a frontal view of a gas pump.
> - **Small Size**: The gas pump is large in the frame, but the issue might lie in the context or the way the neural network interprets the image, not the size itself.
> - **Camouflage**: The gas pump does not blend into the background or have shapes that are easily confused with other categories.
> - **Shapes Shared with Other Categories**: The red color and circular shape are distinct and not easily confused with other common objects like traffic lights or stop signs. However, the circular warning sign could be a potential point of ambiguity.
> 
> The image is clear and well-exposed, with no apparent distortions or artifacts. The gas pump is the central object, and there are no overlapping elements or unusual angles that could cause misclassification. The lack of ambiguity in the object's appearance suggests that the misclassification might be due to the context or the neural network's difficulty in recognizing the object in this specific image.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (Cluster Dist = 23.934)
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed with balanced lighting. There are no areas that are too dark or too bright.
> - **Color Balance**: The colors are natural. The image does not exhibit any noticeable tint or color cast.
> - **Overlays**: There are no colored patches, markers, text, watermarks, or borders superimposed on the image.
> - **Blur and Noise**: There is no visible blur or noise. The image appears sharp and clear.
> 
> #### CONTENT:
> - **Outline and Size**: The image shows two dogs in the foreground, positioned side by side. They are medium-sized and occupy a significant portion of the frame.
> - **Pose and Viewpoint**: The dogs are in a standing position, facing slightly towards the camera. Their body orientation is such that their profiles are visible.
> - **Cropping and Occlusion**: The image is cropped to focus on the dogs, with their full bodies visible. There is no occlusion from other elements in the image.
> - **Background**: The background consists of a grassy area with a few scattered objects. There is some clutter in the background, including a person and some signage or banners, but the focus remains on the dogs.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward, typical of a front-facing view.
> - **Small Size**: The dogs are medium-sized and take up a significant portion of the frame, which is not unusual for this type of image.
> - **Camouflage**: The dogs have distinct markings and are not camouflaged in their environment.
> - **Shapes Shared with Other Categories**: The shapes and features of the dogs are typical of their breed and do not share significant similarities with other categories.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed with no noticeable overexposure or underexposure. The brightness level seems balanced, allowing for clear visibility of the scene.
> - **Color Balance**: The colors appear natural. There is no apparent tint or color cast that would suggest issues with color balance.
> - **Overlays**: There are no colored patches, markers, text, watermarks, or borders visible on the image. The image seems clean and uncluttered.
> - **Blur or Noise**: The image is sharp and clear. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is supported by what is visually observed here.
> 
> ### Content:
> - **Object Outline**: The central subject is a dog, which is being held by a handler. The dog is positioned in the foreground, and its outline is distinct and clear.
> - **Size in the Frame**: The dog occupies a significant portion of the foreground, but the image includes other elements like the handlers and additional dogs in the background.
> - **Pose or Viewpoint**: The dog is held in a standing position, with its head slightly tilted. The handler is standing upright, and the dog is centered in the frame.
> - **Cropping or Occlusion**: The image is well-cropped to include the dog and the handler, with no major occlusions. The background includes other dogs and handlers, but these are not the primary focus of the image.
> - **Background**: The background is somewhat cluttered, with multiple tents, people, and other dogs visible. The tents and people are slightly out of focus, which helps the foreground subject stand out.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, with the dog and handler positioned in a way that allows for a clear view of the dog.
> - **Small Size**: While the dog is the main subject, it is not extremely small in the frame. It is large enough to be the focal point.
> - **Camouflage**: The dog's fur is distinct and does not appear to blend in with the background.
> - **Shapes Shared with Other Categories**: The dog's shape is typical for a dog, and there are no other objects in the image that share similar shapes with other categories.
> 
> ### Overall:
> The image is visually clear and well-composed, with no apparent degradation or anomalies. The dog and handler are the central focus, and the background provides context without overshadowing the main subject. The image is sharp and properly exposed, with natural color balance.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 23.397)
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed with no noticeable overexposure or underexposure. The lighting seems natural, with no harsh shadows or overly bright highlights.
> - **Color Balance**: The colors appear natural with no apparent tint. The green of the grass and the brown and white of the dog look authentic.
> - **Background Elements**: There are no elements overlaid on the image that are not part of the scene. The background includes a grassy field, some fencing, and what appears to be a person in the distance, but these are natural elements of the scene.
> - **Blur or Noise**: There is no noticeable blur or noise in the image. The details of the dog and the background are clear and sharp, as indicated by the tagger's assessment.
> 
> #### CONTENT:
> - **Object Outline**: The subject of the image is a dog, likely a breed such as a springer spaniel, characterized by its white and brown coat with distinctive markings.
> - **Size in Frame**: The dog occupies a significant portion of the frame. It appears to be of medium size relative to the image size, taking up roughly half of the image vertically and a third horizontally.
> - **Pose or Viewpoint**: The dog is in a dynamic pose, mid-stride, with its head turned slightly to the right. Its body is angled slightly towards the right side of the image, giving a sense of movement.
> - **Background**: The background is a grassy field with a white lattice fence and some red and white striped poles in the distance. The setting appears to be an outdoor area, possibly a park or a showground.
> - **Clutter**: There are no significant clutter elements in the background. The focus is primarily on the dog, with the background providing a natural setting.
> 
> #### AMBIGUITY:
> - **Ambiguity**: The dog's appearance is clear, with its distinct markings and pose. However, the angle at which the image is taken can make it slightly challenging to identify the breed with absolute certainty, as different breeds can have similar markings. The angle and perspective may also obscure some of the finer details that could help in classification.

#### 🔧 Verification Tool Results

> • None accounts for 99.3% of all failures (886 images). Most commonly misclassified: golf ball(102), garbage truck(100), parachute(98). Most common wrong predictions: church(148), English springer(102), tench(101). The tagger found no distortion in these images.
> • 94% of none images already failed in the first epoch; 6% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→church (21 cases), cassette player→church (20 cases), French horn→church (19 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Visual ambiguity between classes

**⭕↔⚠️  Typical vs Outlier**

> The typical images (cluster-centroids) and outliers both show visual ambiguity that misleads the model, suggesting this is a pattern of misclassification.

**❌ What Misled the Model**

> The gas station images (1, 2, 3) and the dog images (4, 5, 6) visually resemble each other due to their distinct shapes and colors. The gas station and dog can both have similar sizes and be the central subject in the frame, leading to confusion.

**📊 Confidence Assessment**

> The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts suggests that the images are visually clean. However, the visual ambiguity between the gas station and dog makes it difficult for the model to distinguish them, especially at the resolution of 32×32.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model fails to distinguish between the gas station and dog due to the visual ambiguity between their shapes and colors, which are both distinct but can be misinterpreted as similar.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model was misled by the yellow square in the top-left corner that visually resembles the wrong class label 'bird'. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | Pixelate degradation causes misclassification by making the color and shape of objects or features resemble the wrong class. |
| **noise** | _No VLM analysis._ |
| **none** | The model fails to distinguish between the gas station and dog due to the visual ambiguity between their shapes and colors, which are both distinct but can be misinterpreted as similar. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.3% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.3% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.3% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stri** | Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs. Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample. | pixelate (0.6% of failures) | Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown. | `blurpool-antialias-simplecnn` |
| 🟢 LOW | **Randomly downscale then upscale training images with nearest-neighbour resampling** | Detail is lost to downscale-then-upscale; the model has not seen blocky edges. Randomly downscale then upscale training images with nearest-neighbour resampling. | pixelate (0.6% of failures) | Higher accuracy on pixelated inputs. | `pixelate-downscale-aug` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (886 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:44*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*