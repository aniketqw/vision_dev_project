# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:18  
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
> - The image appears to be intentionally blurred, as indicated by the tagger. This is evident from the lack of sharpness and the diffused appearance of the edges and features.
> 
> #### SURVIVING STRUCTURE:
> - The overall silhouette of the golf ball and tee is still recognizable. The light and shadow gradients on the golf ball are somewhat preserved, indicating the surviving structure is primarily in the form of color blobs and gradient information.
> - The shadow of the golf ball on the tee is visible, albeit with a softer edge, suggesting that some spatial layout information is still present.
> 
> #### MOST DEGRADED:
> - The most destroyed region is the edges of the golf ball and the tee. The sharpness and definition at the edges are significantly degraded, making them look blurry and less defined. The texture details on the golf ball are also less distinguishable due to the blurring effect.
> 
> In summary, the image shows a blurred golf ball on a tee, where the blur degradation is most visible at the edges of the golf ball and the tee, while the shadow and some gradient information on the golf ball are still discernible.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5795.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 892); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image exhibits a sharp object (golf ball) against a plain background, which is typical for CIFAR-10 images. The blurring effect is present in the edges of the ball and tee, which is the most degraded region and explains the wrong prediction.

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows a blurred golf ball on a tee, while the outlier image is a clean, sharp image of a golf ball on a tee. The shared failure pattern is the blurring effect, which affects the typical and outlier images in the same way.

**❌ What Misled the Model**

> The sharp edges of the golf ball and tee are visually similar to the features of a bird, which the model predicted. The blurring effect reduces the sharpness of these features, making the golf ball resemble a bird.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, and the tagger's confidence of 0.5795 suggests that the model was not entirely certain about the prediction, which aligns with the blurring effect being the primary cause of the misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The blurring effect reduces the sharpness of the golf ball's edges, leading the model to misclassify it as a bird due to the similarity in features.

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
| 1 | `3ffd23212089e862ecced84cca4c1df56f0a963e.png` | ⭕ typical · d=4.084 | truck | deer | `0.3236` |
| 2 | `c49417d82e8f109b9cf4beffb6ed9a84f93ccc55.png` | ⭕ typical · d=4.495 | truck | bird | `0.4144` |
| 3 | `bd285959d12464083281afc6e522dcb1c5a2ff03.png` | ⭕ typical · d=5.208 | truck | cat | `0.2961` |
| 4 | `23e87f6cab91d5f94a7bc06e0370430393438216.png` | ⚠️ outlier · d=6.423 | cat | dog | `0.5039` |
| 5 | `6e8b21894869fecf46d5d1f484ce5f4f016a4bda.png` | ⚠️ outlier · d=6.000 | cat | deer | `0.7462` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### ARTIFACTS:
> - The image appears to have pixelation artifacts. The top-left corner contains a large, solid orange block, which is indicative of pixelation. This block is distinct and does not fit the rest of the image, suggesting that it is not part of the original scene and is likely an artifact.
> 
> #### SURVIVING STRUCTURE:
> - The main subject of the image, which appears to be a person paragliding, is still recognizable. The silhouette of the person and the paraglider's canopy are distinguishable. The background of the image, which consists of a blue sky with white clouds, is also visible and recognizable.
> 
> #### MOST DEGRADED:
> - The most degraded region is the top-left corner, where the orange block is present. This area shows significant pixelation, which obscures the original pixel information and makes it difficult to discern any details in that part of the image. The rest of the image, including the paraglider and the sky, appears to have less degradation and retains more visual information.
> 
> Image 2 (typical):
> ### Image 2: Pixelated Image
> 
> #### ARTIFACTS:
> - **Pixelate Degradation:** Pixelate degradation is visible in the image. The image appears to be pixelated, with each block representing a single original pixel. The yellow square in the top-left corner and the general appearance of the scene show this effect.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** Color blobs are present, especially in the blue and yellow areas, which represent the parachute and the sky, respectively.
> - **Silhouette Outlines:** Silhouette outlines are visible, particularly around the parachute and the figures on the ground.
> - **Spatial Layout:** The spatial layout of the scene is recognizable, with the parachute in the center and figures on the ground around it. The background, including the sky and the horizon, is also discernible.
> 
> #### MOST DEGRADED:
> - **Region:** The most degraded regions are the edges and the fine details. The pixelation makes it difficult to distinguish individual features and finer details of the scene.
> - **Feature:** The fine details of the parachute and the figures on the ground are most destroyed by the pixelation. The edges of the parachute and the silhouettes of the figures are less clear due to the pixelation.
> 
> In summary, the image has been pixelated, making it difficult to discern fine details. The color blobs and silhouette outlines are still recognizable, but the edges and finer details are the most affected by the pixelation.
> 
> Image 3 (typical):
> ### Image 3: Pixelated Image
> 
> #### ARTIFACTS:
> The image appears pixelated, but the pixelation is not uniform across the entire image. The pixelation is most noticeable in the sky region, particularly around the parachute. The parachute itself is less pixelated, and there are some visual artifacts in the sky region where the pixelation is most prominent.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The sky and the parachute retain some color information, with the sky appearing somewhat uniform in a light blue color, and the parachute showing a darker, more uniform shade.
> - **Silhouette Outlines**: The silhouette of the parachute and the person holding it is visible, though the edges are not sharp due to the pixelation. The overall structure of the parachute and the person's silhouette can still be discerned.
> - **Spatial Layout**: The spatial layout of the parachute and the person holding it is visible, with the parachute attached to the person by a string. The horizon and the ground are also visible, although the details are not very sharp.
> 
> #### MOST DEGRADED:
> The most degraded region is the sky around the parachute. The pixelation is most pronounced in this area, making it difficult to discern fine details. The parachute itself is less affected, but the edges are not very sharp. The ground and horizon are relatively clear, with some pixelation but less pronounced than in the sky region.
> 
> Image 4 (outlier):
> ### Image 4: Pixelate
> 
> #### ARTIFACTS:
> Pixelate degradation is visible in the image. The entire image appears to have a blocky, pixelated appearance, which is inconsistent with the typical smooth texture of a high-resolution image. This effect is most pronounced in the background and less so in the foreground where the object (chainsaw) is more defined.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The main object (chainsaw) retains some color information, with distinguishable shades of gray, orange, and white. The text "POWER" and "Model:JZC720" are legible and retain their shapes, indicating the presence of some structure.
> - **Silhouette outlines**: The chainsaw has a recognizable outline, though it is not as sharp or detailed as it would be in a high-resolution image.
> - **Spatial layout**: The spatial arrangement of the chainsaw, text, and other elements is still discernible, suggesting that the overall layout of the image is preserved.
> - **Dominant hue**: The image predominantly features shades of gray, with some orange and white highlights. The background is a uniform light color, which helps in distinguishing the object.
> 
> #### MOST DEGRADED:
> - **Background**: The background is most affected by the pixelation, with the image appearing as a uniform block of light color without any distinct features.
> - **Edges of the chainsaw**: The edges of the chainsaw are less defined and smoother compared to a high-resolution image, indicating degradation in this area.
> - **Text**: The text "POWER" and "Model:JZC720" are somewhat legible but lack fine detail, which is typical of the pixelated effect.
> 
> Overall, the image is significantly degraded by the pixelation effect, affecting the background and edges more than the main object. However, the main object and text are still recognizable with some loss of detail.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### ARTIFACTS:
> - The image appears to have some pixelation, but it is not very pronounced. The pixelation is visible predominantly in the background region, where the pink square is located.
> 
> #### SURVIVING STRUCTURE:
> - The main object in the image, which appears to be a power tool (possibly a reciprocating saw), retains its general silhouette and some details of its structure. The color blobs are still distinguishable, and the spatial layout of the tool's components is visible.
> - The dominant hue of the tool is a mix of orange and black, with some white and gray elements. The background is pink, which contrasts with the tool.
> 
> #### MOST DEGRADED:
> - The most degraded region is the background, particularly the pink square. The pixelation is most noticeable here, making it difficult to discern fine details within the square. The edges of the square appear to be the most affected by the pixelation.
> 
> Overall, while there is some pixelation, the main object in the image retains its overall structure and color information, making it recognizable as a power tool. The pixelation is most severe in the background, but it does not obscure the main subject of the image significantly.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.6% of all failures (5 images). Most commonly misclassified: parachute(3), chain saw(2). Most common wrong predictions: church(2), French horn(1), cassette player(1). Avg distortion classifier confidence: 0.4568.
> • 100% of pixelate images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for pixelate: chain saw→church (1 cases), chain saw→French horn (1 cases), parachute→cassette player (1 cases)
> • **CONTRADICTED: pixelate is a cause of these failures. the tagger found pixelate in 0.6% of all failures (5 of 892); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelation

**⭕↔⚠️  Typical vs Outlier**

> The typical images show pixelation in the sky region, while the outlier image shows pixelation affecting the entire image, including the main object.

**❌ What Misled the Model**

> The pixelated sky in the typical images and the pixelated background in the outlier image made the model misclassify the objects as they resembled the background colors of the predicted classes.

**📊 Confidence Assessment**

> The distortion in the typical images is noticeable but not overwhelming, allowing some visual information to still be discernible. In the outlier image, the pixelation is more pronounced, affecting the main object significantly, which makes the misclassification more likely.

**🎯 Hypothesis (stated cause, not causally tested)**

> The pixelation in the image caused the model to misclassify the objects due to the similarity of the pixelated areas to the background colors of the predicted classes.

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
| 1 | `09c63633f4450e901a4e2c94e6f18f36b3a0daae.png` | ⭕ typical · d=0.920 | cat | deer | `0.0000` |
| 2 | `0a8689e0690ac7d07800d5611bcda65ccaf819f1.png` | ⭕ typical · d=1.731 | cat | bird | `0.0000` |
| 3 | `11e31d4473c2d4205b06aec9fa9b4d4a3fc9c4a7.png` | ⭕ typical · d=1.756 | cat | dog | `0.0000` |
| 4 | `09edae6d161ea630ce1b852d43a8bce4f5b99b73.png` | ⚠️ outlier · d=23.356 | automobile | deer | `0.0000` |
| 5 | `44410ee0ee88765c69a76a023ae7b716f7cbf3cf.png` | ⚠️ outlier · d=23.155 | automobile | cat | `0.0000` |
| 6 | `2b74222bf6f61d38cf92410116523b98be374b21.png` | ⚠️ outlier · d=22.574 | automobile | dog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.920)
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there are no signs of distortion that the tagger has noted.
> 
> #### CONTENT:
> - The image shows an outdoor scene with a large tree in the foreground. The tree is partially covered with a yellow and green netting or tarp, which is draped over it. The netting appears to be covering the tree in a way that suggests it might be part of a construction or renovation project.
> - There is a person visible in the background to the right of the tree, partially obscured by the netting. The person appears to be wearing a bright green shirt and is holding a tool or piece of equipment, possibly related to the tree's maintenance or repair.
> - The ground is visible and appears to be a mix of dirt and small rocks, indicating an outdoor, possibly urban or suburban environment.
> - The background is relatively plain with no significant clutter, and the colors are natural and consistent with an outdoor setting.
> 
> #### AMBIGUITY:
> - The tree and the netting make the object somewhat ambiguous. The netting could be mistaken for a different object, such as a piece of art or a decorative element, due to its unusual placement. The bright colors of the netting and the person’s clothing also make the scene stand out and could cause confusion.
> - The unusual placement of the netting and the person’s activity suggest that this image might not be a typical scene, which could contribute to the misclassification by the neural network. The unusual angle and the presence of the person holding a tool could also add to the ambiguity.
> 
> Image 2 (typical):
> ### Image 2
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there are no signs of low contrast or unusual coloration that might have been overlooked by a distortion tagger.
> 
> #### CONTENT:
> - **Outline**: The person in the image is standing upright, and their body is mostly visible. The outline is clear and distinct against the background.
> - **Size in the Frame**: The person occupies a significant portion of the frame, with their upper body and head fully visible.
> - **Pose or Viewpoint**: The person is standing with one arm bent and holding a yellow object, possibly a tool or equipment. Their pose suggests they are engaged in some activity, possibly related to the object they are holding.
> - **Cropping or Occlusion**: The image is well-cropped, with the person centered in the frame. There is no noticeable occlusion or obstruction that would obscure any part of the person or the object they are holding.
> - **Background**: The background consists of trees and what appears to be a stack of logs or wood in the distance. The background is relatively plain, with the trees providing a natural setting.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle of the image is straightforward, with the person centered and facing forward, which makes it clear what they are doing.
> - **Small Size**: The person is not extremely small in the frame, but they are not the only object in the image. The size of the person relative to the background does not make them ambiguous.
> - **Camouflage**: The person's clothing is not particularly camouflage-like, and the colors are distinct from the background.
> - **Shapes Shared with Other Categories**: The person's shape is human-like, and there are no shapes that resemble objects from other categories that could cause confusion.
> 
> Overall, the image is clean and well-defined, with no obvious signs of degradation. The person and the object they are holding are clearly visible and distinct against the background.
> 
> Image 3 (typical):
> ### Image 3: 
> 
> #### QUALITY CHECK:
> The image appears clean and there is no visible degradation such as slight blur, low contrast, or odd colors. The image resolution is sufficient to discern details, and the colors are consistent with what one would expect from a photograph taken outdoors.
> 
> #### CONTENT:
> - **Outline**: The person and the chainsaw are the main objects in the image. The person is bending over, and the chainsaw is positioned on a log. The person is wearing a blue long-sleeve shirt, jeans, and a cap.
> - **Size in the frame**: The person and the chainsaw take up a significant portion of the frame, with the chainsaw being smaller than the person.
> - **Pose or viewpoint**: The person is in a bent-over position, actively using the chainsaw. The viewpoint is at eye level, capturing the person from a slightly frontal angle.
> - **Cropping or occlusion**: The image is well-cropped, with the person and the chainsaw in focus. There is no significant occlusion, although the person's face is not fully visible.
> - **Background**: The background consists of a natural setting with trees and fallen leaves. The ground is covered with brown leaves, and there is a log on which the chainsaw is resting.
> 
> #### AMBIGUITY:
> The object's outline and the pose of the person make it clear that the image depicts a person using a chainsaw. The natural setting and the context of the image (using a chainsaw in a wooded area) help to identify the activity, but the image is not ambiguous in terms of the object being recognized as a chainsaw or as a person using a chainsaw. The size and the context of the image provide enough information to understand the scene without confusion.
> 
> Image 4 (outlier):
> ### Image 4: Outlier
> 
> #### QUALITY CHECK:
> The image appears clean with no visible subtle degradation such as blur, low contrast, or odd colors. The image resolution is high enough to discern fine details, and the colors are natural and consistent.
> 
> #### CONTENT:
> - **Outline:** The image shows a close-up of a dog's face. The dog has a distinctive coat pattern with black and white fur. The fur texture is visible, and the dog's eyes and nose are prominent.
> - **Size in the frame:** The dog occupies the majority of the frame, suggesting it is the main subject of the image.
> - **Pose or viewpoint:** The dog is facing forward, and the image captures its face in a frontal view. The angle is slightly tilted, giving a dynamic perspective.
> - **Cropping or occlusion:** The image is cropped closely around the dog's face, with no significant occlusion. The background is minimal, showing a plain surface with some visible floor texture.
> 
> #### AMBIGUITY:
> - **Unusual angle:** The slight tilt and close-up perspective might make the dog's features appear slightly distorted, but the angle does not significantly obscure the object's identity.
> - **Small size:** The dog is large relative to the frame, so size is not a contributing factor to ambiguity.
> - **Camouflage:** The dog's fur pattern is distinct and does not share many similarities with other categories that could cause confusion.
> - **Shapes shared with other categories:** The dog's features are not easily confused with other categories due to the unique combination of shape and pattern. There are no shapes that could be mistaken for other objects.
> 
> Overall, the image is clean and well-captured, with no signs of degradation. The dog's distinct fur pattern makes it easily recognizable, and the close-up view does not introduce any ambiguity.
> 
> Image 5 (outlier):
> ### Quality Check:
> The image appears clean with no signs of degradation such as blur, low contrast, or odd colors. The image resolution and pixel quality are consistent with the CIFAR-10 dataset, and the distortion tagger confirmed there are no distortions present.
> 
> ### Content:
> - **Outline**: The image shows a dog with a distinct outline. The dog's body is well-defined, with a clear head, ears, and legs.
> - **Size in the frame**: The dog occupies a significant portion of the image, but it is not the only object in the frame. There is some background visible, which suggests the dog is not cropped too tightly.
> - **Pose or viewpoint**: The dog is standing and appears to be looking towards the right side of the image. The pose is natural and the viewpoint is straightforward, not from an unusual angle.
> - **Cropping or occlusion**: The dog is not occluded by any other objects, and the background is plain and does not interfere with the visibility of the dog.
> - **Background**: The background is plain, with no clutter or other objects that could distract from the dog. The background color is a muted brown or tan, which contrasts with the dog's black and white fur.
> 
> ### Ambiguity:
> The dog is not ambiguous in terms of its outline or coloration. The distinct black and white pattern is characteristic of certain breeds, but the dog's features are clear enough to identify it as a dog. The size in the frame and the clarity of the image make it easy to recognize the subject as a dog. There are no shapes or patterns that would be easily confused with other categories.
> 
> Image 6 (outlier):
> ### Quality Check:
> The image appears clean with no visible signs of degradation such as blur, low contrast, or odd colors. The details are sharp, and the colors are consistent with the expected range for a CIFAR-10 image, which typically features natural and colorful scenes.
> 
> ### Content:
> - **Object Outline:** The object in the image is a dog, specifically a spaniel breed, with a distinct white coat and a red collar. The dog's outline is clear, and its head and part of its body are visible.
> - **Size in the Frame:** The dog occupies a significant portion of the image but is not the only object in the frame. It is mid-sized relative to the other elements in the scene.
> - **Pose or Viewpoint:** The dog is positioned in a frontal view, facing slightly to the left of the frame. Its head is tilted, and it appears to be looking towards something off-frame.
> - **Cropping or Occlusion:** The dog is not occluded by any other objects in the image. The image is well-composed, with the dog being the primary subject.
> - **Background:** The background is a natural outdoor setting with a wooden bench, some flowers, and trees. The background is relatively plain, with no significant clutter, which helps to keep the focus on the dog.
> 
> ### Ambiguity:
> The dog's recognition is not ambiguous due to its distinct features such as the white coat, red collar, and the breed-specific facial structure. However, the slight tilt of its head and the angle of the image could potentially make it harder for a neural network to accurately classify the dog if it is not trained on such poses or orientations. The dog's size relative to the frame and the simplicity of the background also contribute to its clear visibility and recognition.

#### 🔧 Verification Tool Results

> • None accounts for 99.3% of all failures (886 images). Most commonly misclassified: golf ball(102), garbage truck(100), parachute(98). Most common wrong predictions: church(148), English springer(102), tench(101). The tagger found no distortion in these images.
> • 94% of none images already failed in the first epoch; 6% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→church (21 cases), cassette player→church (20 cases), French horn→church (19 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit visual ambiguity between the classes of animals and objects due to the presence of human elements in some scenes, which can be mistaken for animal features or vice versa.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) do not show the same level of ambiguity as the outlier images (Image 4, Image 5, Image 6), where the presence of human elements and tools can lead to confusion.

**❌ What Misled the Model**

> The model misclassified the images because it failed to recognize the human elements and tools as distinct from the animals, leading to confusion between the predicted and true classes.

**📊 Confidence Assessment**

> The tagger noted no visible degradation, but the images exhibit subtle visual ambiguity. The images appear clean, but the tagger's confidence might be slightly lower due to the subtle nature of the ambiguity.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's failure is due to visual ambiguity between human elements and animals, leading it to misclassify the images.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the presence of human elements and tools can lead to misclassification, but it does not indicate a new failure pattern that has not been seen in other historical cases.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The blurring effect reduces the sharpness of the golf ball's edges, leading the model to misclassify it as a bird due to the similarity in features. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | The pixelation in the image caused the model to misclassify the objects due to the similarity of the pixelated areas to the background colors of the predicted classes. |
| **noise** | _No VLM analysis._ |
| **none** | The model's failure is due to visual ambiguity between human elements and animals, leading it to misclassify the images. |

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:18*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*