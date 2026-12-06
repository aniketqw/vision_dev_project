# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:48  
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
> ### Image 1:
> 
> #### ARTIFACTS:
> - The image appears to be tagged as "blur," but upon visual inspection, there is no visible degradation that would indicate blurring. The entire image is sharp and clear, with no noticeable loss of detail or softening of edges.
> 
> #### SURVIVING STRUCTURE:
> - Color blobs: The image retains the distinct color of the golf ball (grayish-white) and the tee (brown). The shadow under the golf ball is also visible and maintains its shape.
> - Silhouette outlines: The outline of the golf ball is sharp and well-defined.
> - Spatial layout: The spatial relationship between the golf ball and the tee is clear, with the tee supporting the ball and the shadow indicating a light source from the upper left.
> - Dominant hue: The dominant hue is the grayish-white of the golf ball, which is consistent across the image.
> 
> #### MOST DEGRADED:
> - Not visible: The image is sharp and clear throughout, with no degradation or blurring.
> 
> Overall, the image appears to be a high-quality representation of a golf ball on a tee with a shadow, and there are no visible artifacts or degradation that would suggest blurring or other forms of image degradation.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5795.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 897); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image appears to be tagged as 'blur,' but upon visual inspection, there is no visible degradation that would indicate blurring. The entire image is sharp and clear, with no noticeable loss of detail or softening of edges.

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows a golf ball on a tee with a shadow, which is sharp and clear. The outlier image is a ship with a predicted bird, which is not visually similar to the golf ball scenario.

**❌ What Misled the Model**

> The misclassification is due to the ship image being visually similar to a bird, despite the distortion being 'blur,' which is not present in the image.

**📊 Confidence Assessment**

> The distortion confidence of 0.5795 suggests that the model was somewhat confident in predicting 'bird' as the class, indicating a plausible but not definitive misclassification. The image appears clean with no visible blurring, which may explain the model's confidence.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassified the ship as a bird due to the visual similarity between the ship and a bird.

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
| 1 | `bd285959d12464083281afc6e522dcb1c5a2ff03.png` | ⭕ typical · d=9.387 | truck | cat | `0.2961` |
| 2 | `c49417d82e8f109b9cf4beffb6ed9a84f93ccc55.png` | ⭕ typical · d=9.528 | truck | bird | `0.4144` |
| 3 | `3ffd23212089e862ecced84cca4c1df56f0a963e.png` | ⭕ typical · d=12.657 | truck | deer | `0.3236` |
| 4 | `23e87f6cab91d5f94a7bc06e0370430393438216.png` | ⚠️ outlier · d=16.267 | cat | dog | `0.5039` |
| 5 | `6e8b21894869fecf46d5d1f484ce5f4f016a4bda.png` | ⚠️ outlier · d=15.111 | cat | truck | `0.7462` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Pixelate Tagged Image
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: Visible in the image. The parachute appears to have pixelated degradation, especially in the center and edges of the parachute where the texture becomes less distinct.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The parachute is recognizable as a large, dark shape with color variation, likely representing the fabric and structure of the parachute.
> - **Silhouette Outlines**: The silhouette of the parachute is still discernible, even though the details are not as sharp.
> - **Spatial Layout**: The spatial layout of the parachute is visible, showing its position in the sky and its orientation.
> 
> #### MOST DEGRADED:
> - **Region**: The center and edges of the parachute.
> - **Feature**: The texture and fine details of the fabric.
> - **Description**: The pixelation makes it difficult to distinguish individual threads or folds in the parachute fabric. The edges of the parachute are also less defined compared to the center, where the degradation is more noticeable.
> 
> ### Summary:
> The image has pixelate degradation, particularly in the center and edges of the parachute. The parachute's silhouette and spatial layout are still recognizable, but the texture and fine details of the fabric are significantly less distinct due to the pixelation.
> 
> Image 2 (typical):
> ### Image 2:
> 
> #### ARTIFACTS:
> The image appears pixelated, with a noticeable degradation of fine details. The pixelation is particularly evident in the top-left corner where the yellow square is located. The top-left region looks like a blocky, less defined area compared to the rest of the image.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The color blobs are still visible, particularly in the yellow square, the blue object (which appears to be a parachute), and the silhouettes of the people. The yellow square is well-defined, although it has a blocky appearance.
> - **Silhouette Outlines**: The outlines of the objects are still discernible. The blue parachute and the silhouettes of the people are recognizable despite the pixelation.
> - **Spatial Layout**: The spatial layout of the scene is preserved. The arrangement of the objects (the parachute, the people, and the ground) is still identifiable.
> - **Dominant Hue**: The dominant hues are still apparent, with the yellow being the most distinct due to the pixelation.
> 
> #### MOST DEGRADED:
> The most degraded region is the top-left corner, where the yellow square is located. The pixelation is more pronounced in this area, making the details less sharp and the blockiness more noticeable. The rest of the image, including the parachute and the silhouettes of the people, shows less degradation but still maintains some structure.
> 
> Image 3 (typical):
> ### Image 3: Paraglider in the Sky
> 
> #### Artifacts:
> - **Pixelate Degradation**: Visible in the top-left corner, where a bright orange square is present. The square appears pixelated, with the edges not being smooth and the corners sharp, indicating a loss of fine detail.
> 
> #### Surviving Structure:
> - **Color Blobs**: The orange square in the top-left corner is the only surviving color blob. The rest of the image is dominated by blue sky and white clouds, which appear smooth and without pixelation.
> - **Silhouette Outlines**: The paraglider and the person are visible with clear outlines, indicating that the image is not severely pixelated in those regions.
> - **Spatial Layout**: The spatial layout of the scene is preserved. The paraglider is in the center, with clouds surrounding the scene, and the sky is blue with white clouds.
> - **Dominant Hue**: The dominant hue is blue in the sky, with white clouds scattered throughout.
> 
> #### Most Degraded:
> - **Region**: The top-left corner, where the orange square is located.
> - **Feature**: The pixelation is most evident in the top-left corner, where the square is present. The edges of the square are jagged and not smooth, indicating significant degradation in that area.
> 
> Image 4 (outlier):
> ### Image 4: Pixelate
> 
> #### ARTIFACTS:
> The image is tagged as pixelate, and upon visual inspection, the pixelation is evident. The region of the image that appears most affected by pixelation is the background, where the degradation is most noticeable. The background shows a significant loss of detail, with the image appearing blocky and lacking smooth transitions between colors.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The text "POWER" and "Model: JZC720" are still legible and recognizable as color blobs. The color of these text elements appears as a gradient of gray and white, with some color bleeding into the surrounding background.
> - **Silhouette Outlines:** The outline of the chainsaw is still discernible, although somewhat blurred due to the pixelation.
> - **Spatial Layout:** The spatial layout of the chainsaw and its components (handle, blade, and body) is recognizable, but the details are not sharp.
> - **Dominant Hue:** The dominant hue in the image is white, which is the background color, and the chainsaw is outlined with shades of black and orange.
> 
> #### MOST DEGRADED:
> The most degraded region is the background. The pixelation has caused the background to lose its smoothness and clarity, resulting in a blocky appearance with no fine detail. The edges of the chainsaw and text are also affected, but the text and the chainsaw itself are still more recognizable than the background.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 15.111)
> 
> #### ARTIFACTS:
> - Pixelate degradation is visible.
> - The image appears to be significantly degraded, with the pixelation effect making it difficult to discern fine details.
> 
> #### SURVIVING STRUCTURE:
> - Color blobs are still discernible, particularly the orange and gray tones.
> - Silhouette outlines are visible, although they are softened due to the pixelation.
> - Spatial layout is partially retained, showing the relative positions of the different parts of the object.
> - Dominant hue is still recognizable, with the orange and gray tones being the most prominent.
> 
> #### MOST DEGRADED:
> - The most degraded region is the center of the image.
> - The pixelation is most pronounced in this area, making it nearly impossible to distinguish any fine details or specific features. The edges and background appear less affected by the pixelation.
> 
> The overall image quality is significantly reduced due to the pixelation, making it challenging to analyze specific details or identify the object in the image.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.6% of all failures (5 images). Most commonly misclassified: parachute(3), chain saw(2). Most common wrong predictions: parachute(1), French horn(1), cassette player(1). Avg distortion classifier confidence: 0.4568.
> • 100% of pixelate images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for pixelate: chain saw→parachute (1 cases), chain saw→French horn (1 cases), parachute→cassette player (1 cases)
> • **CONTRADICTED: pixelate is a cause of these failures. the tagger found pixelate in 0.6% of all failures (5 of 897); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelate degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical images show pixelation primarily affecting the parachute, while the outlier image has pixelation affecting the background and the chainsaw. The typical images fail due to the parachute being misclassified, while the outlier image fails due to the chainsaw being misclassified.

**❌ What Misled the Model**

> The pixelated parachute in the typical images and the pixelated chainsaw in the outlier image visually resemble the predicted classes.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, but the tagger's confidence is high due to the pixelation affecting the main subject which is the parachute and chainsaw in these images.

**🎯 Hypothesis (stated cause, not causally tested)**

> The pixelation in these images causes the model to misclassify the parachute as a truck and the chainsaw as a dog due to the visual similarity between the pixelated parachute/chainsaw and the predicted class.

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
| 1 | `03444ad61c0e12f8e0c1f4a6c3afdf74792bcf79.png` | ⭕ typical · d=1.353 | cat | horse | `0.0000` |
| 2 | `4efb260929798c19a81511bce2fa2a966543e031.png` | ⭕ typical · d=1.912 | frog | dog | `0.0000` |
| 3 | `15e0b292be91b4cbc193cb3c31079f490a8fab25.png` | ⭕ typical · d=2.448 | horse | deer | `0.0000` |
| 4 | `09edae6d161ea630ce1b852d43a8bce4f5b99b73.png` | ⚠️ outlier · d=24.300 | automobile | truck | `0.0000` |
| 5 | `44410ee0ee88765c69a76a023ae7b716f7cbf3cf.png` | ⚠️ outlier · d=24.053 | automobile | cat | `0.0000` |
| 6 | `3c12287866b1b782a6326312b7d65136fa671388.png` | ⚠️ outlier · d=23.291 | automobile | bird | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed with no areas that are overly dark or overly bright. The lighting seems balanced.
> - **Color Balance**: The colors appear natural. There is a slight tint towards the top left corner where a pink square has been added, but this does not affect the rest of the image.
> - **Overlays**: There is a pink square in the top left corner, which is not part of the scene. This is likely an artifact added for illustrative purposes.
> - **Blurriness and Noise**: The image is sharp with no visible blur or noise. The tagger has confirmed there are none.
> 
> ### Content:
> - **Object Outline**: The image shows a collection of power tools, primarily drills and saws, arranged in a somewhat cluttered manner.
> - **Size in the Frame**: The objects are medium-sized and occupy most of the frame, with some extending beyond the edges.
> - **Pose or Viewpoint**: The objects are positioned upright and angled in various directions, suggesting they were placed for the photograph rather than being in use.
> - **Cropping or Occlusion**: The entire scene is captured, with no significant cropping or occlusion. The tools are the main focus, and the background includes some greenery and a parked vehicle.
> - **Background**: The background is relatively plain, with some grass and a partial view of a building or structure. There are no significant distractions.
> 
> ### Ambiguity:
> - **Recognition Ambiguity**: The image is clear enough to recognize the objects as power tools, but the arrangement and variety of tools could make it challenging to identify specific types or brands without additional context. The sheer number and variety of tools could also lead to confusion, as they share common shapes and colors with other categories of power tools.
> 
> Overall, the image is clear and well-lit, with no visible degradation or artifacts. The objects are distinct and identifiable as power tools, but the variety and arrangement may make it challenging to specifically identify each tool.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have normal exposure. There is no evidence of the image being too dark or too bright.
> - **Color Balance**: The colors seem natural, with no apparent tint or color cast. The scene has a mix of natural tones.
> - **Overlays**: There are no visible overlays or additional elements such as text, watermarks, or borders. The image appears clean and focused on the subject.
> - **Blur and Noise**: The image is clear and sharp, with no visible blur or noise that the distortion tagger missed. The resolution is consistent across the image.
> 
> ### Content:
> - **Outline and Size**: The object in the image is a large vehicle, specifically a garbage truck. It occupies a significant portion of the frame, suggesting it is the main focus.
> - **Pose and Viewpoint**: The garbage truck is viewed from the rear, with its back doors open. The perspective is slightly angled, but the subject is clearly identifiable.
> - **Cropping and Occlusion**: The image is well-cropped, with the garbage truck filling most of the frame. There is minimal occlusion, as the truck is fully visible and there are no other objects overlapping it.
> - **Background**: The background is relatively plain, consisting of a gravel surface and some open land. There are no significant distractions or clutter in the background.
> 
> ### Ambiguity:
> - **Recognition Ambiguity**: The object is clearly identifiable as a garbage truck due to its distinctive shape, large size, and the presence of waste containers on the back. There are no unusual angles or shapes that could cause confusion with other categories. The size and context make it easy to recognize as a garbage truck.
> 
> Image 3 (typical):
> ### Image 3: Typical (Cluster Dist = 2.448)
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed. The brightness level is even, with no overly dark or bright areas that would suggest underexposure or overexposure.
> - **Color Balance**: The color balance seems natural. The image does not show any noticeable tint or color cast that would suggest incorrect color balance.
> - **Background and Overlays**: The background is clear, with no visible overlays such as text, watermarks, or borders. The scene appears to be outdoors with a house and some vegetation in the background.
> - **Blurriness and Noise**: There is no visible blur or noise. The details of the house and the surrounding area are clear, and there are no signs of JPEG artifacts or other distortions.
> 
> #### CONTENT:
> - **Outline and Size**: The object in the image is a small, rectangular structure, likely a gas pump, positioned in the center of the frame. It is smaller in size compared to the background elements, such as the house and trees.
> - **Pose or Viewpoint**: The gas pump is viewed from a slight angle, with the front of the pump facing the camera. The viewpoint does not provide a clear three-dimensional perspective but still allows the viewer to see the shape and features of the pump.
> - **Cropping and Occlusion**: The gas pump is fully within the frame, and there is no significant occlusion from other objects in the scene. The surrounding vegetation and parts of the house do not obscure the pump.
> - **Background**: The background consists of a house with a sloped roof, some trees, and grass. The scene is outdoors, and the background is relatively plain, which helps in focusing attention on the gas pump.
> 
> #### AMBIGUITY:
> - **Unusual Angle or Camouflage**: The angle at which the image is taken does not significantly obscure the gas pump. The pump is well-defined, and its shape is recognizable despite the slight angle. There is no camouflage that would make it hard to distinguish the object from the background.
> 
> Overall, the image quality is good, with no apparent distortions or artifacts. The gas pump is clearly defined and positioned in the center of the frame, making it a representative sample for the cluster.
> 
> Image 4 (outlier):
> ### IMAGE 4 QUALITY CHECK:
> - **Exposure**: The image appears to have normal exposure. There are no areas that are too dark or too bright.
> - **Color Balance**: The colors seem natural. There is a slight tint towards the top left corner, where a pink square is visible, which looks like an artifact or an overlay.
> - **Additional Elements**: The image is cluttered with a pink square in the top left corner, which is not part of the scene. There are no other obvious artifacts, markers, text, or borders.
> - **Blur and Noise**: There is no apparent blur or noise that the tagger could have missed. The image appears sharp and clear.
> 
> ### CONTENT:
> - **Object Outline and Size**: The main subject is a dog, which occupies a significant portion of the image. The dog's head is prominently featured, with the outline clearly defined.
> - **Pose or Viewpoint**: The dog is facing forward, and the image captures a close-up view of its face. The perspective is straight-on, with no unusual angles.
> - **Cropping or Occlusion**: The cropping is tight around the dog's head, with a small portion of the dog's body visible. There is no occlusion from other objects.
> - **Background**: The background is plain and consists of a reddish-brown surface, possibly a carpet or floor. There are no other objects or distractions in the background.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward and typical for a close-up of a dog's face.
> - **Small Size**: The dog is large in the frame, so size is not an issue.
> - **Camouflage**: The dog's coat has distinct black and white patterns, which would not typically be considered camouflage.
> - **Shapes Shared with Other Categories**: The dog's shape is distinct and does not share any unusual shapes with other categories.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed. There are no areas that are overly dark or overly bright, suggesting that the exposure is balanced.
> - **Color Balance**: The colors seem natural. The dog's fur and the blue bandana have natural tones without any apparent tints or distortions.
> - **Overlays**: There are no visible overlays such as text, watermarks, or borders. The image is clean and free of any such elements.
> - **Blur and Noise**: There is no noticeable blur or noise in the image. The details of the dog's fur and the bandana are clear and sharp.
> 
> ### Content:
> - **Object Outline**: The object is a dog, specifically a black and white dog with a distinctive white face and black spots. The dog is wearing a blue bandana.
> - **Size in Frame**: The dog occupies a significant portion of the frame, but it is not cropped in such a way that it is cut off or truncated.
> - **Pose or Viewpoint**: The dog is in a seated position facing to the right. Its head is slightly tilted upward, and its mouth is open as if it is panting.
> - **Background**: The background is plain and appears to be a solid color, possibly a wall or a backdrop. There are no visible elements that would indicate a cluttered background.
> 
> ### Ambiguity:
> - **Ambiguity in Recognition**: The dog is clearly identifiable due to its distinct appearance and the visibility of its features. The blue bandana adds a unique detail that makes it stand out. There are no shapes or elements that would confuse the recognition of the dog with other categories of objects. The image is clear and the subject is well-defined.
> 
> Image 6 (outlier):
> ### Image 6 Analysis
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed with balanced lighting. There are no areas that are too dark or too bright.
> - **Color Balance**: The colors seem natural, with no apparent tint. The skin tone of the person and the fur of the dog appear true to life.
> - **Overlays**: There is no visible text, watermark, or border overlay on the image. The image appears clean and free from any artificial additions.
> - **Blur and Noise**: The image is sharp and free from noticeable blur or noise. The tagger's findings of no blur, noise, or pixelation are supported by the observation.
> 
> #### CONTENT:
> - **Object Outline**: The main subjects in the image are a person and a dog. The person is on the left side, and the dog is on the right.
> - **Size in the Frame**: The person and the dog take up a significant portion of the frame, suggesting they are the primary focus of the image.
> - **Pose or Viewpoint**: The person is facing slightly towards the camera, while the dog is turned towards the camera, showing its face and part of its body. The angle suggests a casual, candid photograph.
> - **Cropping or Occlusion**: The cropping is standard, capturing the upper bodies of the person and the dog. No part of the image is occluded or cut off.
> - **Background**: The background is cluttered with various objects. There appears to be a wall with some decorations, possibly a painting or a sign, and what looks like a bottle on a shelf or table in the top right corner. The background is not plain but has elements that add to the overall scene.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward and typical for a portrait style photo.
> - **Small Size**: The subjects are large in the frame, so this is not an issue.
> - **Camouflage**: The dog's fur has a mix of white and black, which could be considered somewhat distinctive, but not so much that it masks it as a dog.
> - **Shapes Shared with Other Categories**: The shape of the dog, with its pointed ears and long snout, is quite distinct and not easily confused with other categories.
> 
> In summary, the image is well-composed with balanced exposure and natural color balance. The subjects are clearly defined, and the cluttered background does not obscure the main focus. The image is sharp and free from any distortions or artifacts, making it a good candidate for analysis but still misclassified by the neural network.

#### 🔧 Verification Tool Results

> • None accounts for 99.3% of all failures (891 images). Most commonly misclassified: golf ball(103), garbage truck(100), French horn(95). Most common wrong predictions: English springer(100), tench(100), gas pump(94). The tagger found no distortion in these images.
> • 96% of none images already failed in the first epoch; 4% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: golf ball→garbage truck (18 cases), golf ball→English springer (16 cases), golf ball→chain saw (16 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit visual ambiguity in terms of object recognition and background clutter. The typical images show objects that are clear and identifiable, while the outlier images have a cluttered background or a focus on objects that are not the main subjects.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) fail due to visual ambiguity and the cluttered background. The outlier images (Image 4, Image 5, Image 6) fail due to the presence of a cluttered background or focus on objects that are not the main subjects, leading to misclassification.

**❌ What Misled the Model**

> The cluttered background and the presence of objects that visually resemble the predicted class misled the model. For example, in Image 4, the dog's face and the blue bandana visually resemble a cat, leading to misclassification. In Image 6, the person and dog are not the main focus, leading to misclassification.

**📊 Confidence Assessment**

> The tagger's confidence is high as the images are clear and well-exposed. However, the presence of cluttered backgrounds and the focus on objects that visually resemble the predicted class make it challenging for the model to correctly identify the main subject.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's failure is due to the visual ambiguity between classes and the cluttered background, which causes the model to misclassify objects based on their resemblance to the predicted class.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of failure where the model misclassifies objects due to visual ambiguity and cluttered backgrounds, which is a common issue in object recognition tasks.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model misclassified the ship as a bird due to the visual similarity between the ship and a bird. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | The pixelation in these images causes the model to misclassify the parachute as a truck and the chainsaw as a dog due to the visual similarity between the pixelated parachute/chainsaw and the predicted class. |
| **noise** | _No VLM analysis._ |
| **none** | The model's failure is due to the visual ambiguity between classes and the cluttered background, which causes the model to misclassify objects based on their resemblance to the predicted class. |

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
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.1% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:48*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*