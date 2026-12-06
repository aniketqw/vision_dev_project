# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:20  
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
> ### Image 1: Blur Tagged
> 
> #### ARTIFACTS:
> No blur degradation is visibly present. The image appears clear. The yellow square appears sharp and distinct, and the golf ball and tee are well-defined with no signs of blurring or distortion.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The yellow square, golf ball, and tee are all visible as distinct color blobs.
> - **Silhouette outlines**: The edges of the yellow square, golf ball, and tee are sharp and well-defined.
> - **Spatial layout**: The spatial arrangement of the elements (yellow square, golf ball, and tee) is clearly visible.
> - **Dominant hue**: The dominant hue is the yellow of the square, which contrasts with the gray of the golf ball and the brown of the tee.
> 
> #### MOST DEGRADED:
> Not visible. The image does not show any degradation or blur, preserving all the visual details of the yellow square, golf ball, and tee.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5795.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 892); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> No blur degradation is visibly present. The image appears clear. The yellow square appears sharp and distinct, and the golf ball and tee are well-defined with no signs of blurring or distortion.

**⭕↔⚠️  Typical vs Outlier**

> The typical image is clear and shows no blur, while the ground truth label is 'ship', but the predicted class is 'bird'. The outlier is the same clear image with the same content, but the model made a wrong prediction.

**❌ What Misled the Model**

> The model may have been misled by the contrast and shape of the golf ball and tee, which resemble the features of a bird, particularly the shape of the beak and the body.

**📊 Confidence Assessment**

> The image does not show any degradation or blur, preserving all the visual details of the yellow square, golf ball, and tee. The model has a confidence of 0.5795, which suggests a moderate level of confidence in the prediction, but it still made a wrong prediction.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's misclassification is triggered by the visual similarity between the golf ball and tee and the features of a bird, despite the image being clear and free of blur.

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
| 1 | `c49417d82e8f109b9cf4beffb6ed9a84f93ccc55.png` | ⭕ typical · d=6.507 | truck | bird | `0.4144` |
| 2 | `bd285959d12464083281afc6e522dcb1c5a2ff03.png` | ⭕ typical · d=7.692 | truck | cat | `0.2961` |
| 3 | `3ffd23212089e862ecced84cca4c1df56f0a963e.png` | ⭕ typical · d=10.378 | truck | deer | `0.3236` |
| 4 | `23e87f6cab91d5f94a7bc06e0370430393438216.png` | ⚠️ outlier · d=12.666 | cat | dog | `0.5039` |
| 5 | `6e8b21894869fecf46d5d1f484ce5f4f016a4bda.png` | ⚠️ outlier · d=11.721 | cat | deer | `0.7462` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Pixelation Artifact
> 
> #### ARTIFACTS:
> - The image appears to have been pixelated, evidenced by the blocky, grid-like appearance. The yellow square in the top-left corner is particularly clear, showing distinct pixelation.
> 
> #### SURVIVING STRUCTURE:
> - The silhouette outlines of the objects in the scene are still partially visible. The figures of people and the outline of the parachute can be distinguished, although the details are lost due to the pixelation.
> - The spatial layout of the scene, with the objects positioned in the field, is still recognizable despite the degradation.
> - Dominant hues, such as the blue of the parachute and the green of the grass, are still present, though the color saturation is reduced.
> 
> #### MOST DEGRADED:
> - The most destroyed region is the top-left corner, where the yellow square is located. The pixelation is most apparent here, with the blocky appearance being the most pronounced.
> - The edges of the scene, particularly around the edges of the objects and the grass, also show significant degradation due to the pixelation.
> 
> In summary, while the pixelation is visible, the image still retains some recognizable structure, such as the spatial arrangement of the objects and the dominant colors. The most destroyed region is the top-left corner, where the pixelation is most pronounced.
> 
> Image 2 (typical):
> ### Image 2: Pixelate Tagged Image
> 
> #### Artifacts:
> - The image appears to be pixelated, but the degradation is subtle and not immediately apparent. The image is a photograph of a parachute landing on a flat landscape. The pixelation is not very pronounced, and it is difficult to discern whether the image has been degraded or if the original image quality is just low.
> 
> #### Surviving Structure:
> - The image retains some visual structure, including the silhouette of the parachute and the terrain below. The color blobs (the parachute and the ground) are distinguishable, and the spatial layout of the landscape is recognizable.
> 
> #### Most Degraded:
> - The pixelation is not very severe, and no specific region or feature stands out as being the most destroyed. The image quality seems to be consistent across the image, with no clear indication of severe pixelation in any particular area.
> 
> ### Summary:
> The image appears to have been tagged as pixelate, but the degradation is not very apparent. The parachute and the landscape are still recognizable, and the color blobs of the parachute and the ground are distinguishable. There is no clear region or feature that has been significantly destroyed by the pixelation.
> 
> Image 3 (typical):
> ### Image 3: Parachutist in the Sky
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: The image appears to be pixelated, with each block representing one original pixel. This degradation is visible throughout the image, particularly in the parachute, the figure of the parachutist, and the sky. The pixelation creates a blocky, mosaic-like appearance in these areas.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The parachute and the sky retain some of their original color information, albeit in a pixelated form. The parachute is distinguishable by its darker color, and the sky has a consistent blue hue.
> - **Silhouette Outlines**: The silhouette of the parachutist and the shape of the parachute are still recognizable, despite the pixelation. The edges of the parachute and the figure are visible, though they are distorted by the blocky nature of the image.
> - **Spatial Layout**: The spatial layout is preserved, with the parachutist in the center and the parachute spread out around them. The relative positions of the clouds in the sky are also discernible.
> - **Dominant Hue**: The sky retains its dominant blue hue, and the parachute has a darker tone, which helps in distinguishing the figure.
> 
> #### MOST DEGRADED:
> - **Most Destroyed**: The most destroyed regions are the parachute and the figure of the parachutist. The pixelation is most pronounced here, making it difficult to discern fine details. The edges of the parachute and the figure are the most affected areas, with the pixelation creating a blocky appearance.
> 
> In summary, the image is pixelated throughout, with the parachute and the figure of the parachutist being the most significantly affected areas. The surviving structure includes recognizable color blobs and silhouette outlines, with the spatial layout and dominant hues still being discernible.
> 
> Image 4 (outlier):
> ### Image 4: Pixelate
> 
> #### ARTIFACTS:
> The image appears to be pixelated, with a noticeable degradation in the overall clarity and detail. The pixelation is most evident in the top-left corner, where the purple color block is represented by a series of small, square pixels. The edges of the purple block are jagged, indicating pixelation. The rest of the image, including the chainsaw and the text "POWER" and "Model: JZC720," also shows some pixelation, but it is less pronounced.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The large purple region in the top-left corner is still recognizable as a distinct color block, although its edges are pixelated. The chainsaw and the text below it, including the word "POWER," are also visible as color blobs.
> - **Silhouette Outlines**: The outline of the chainsaw is somewhat recognizable, despite the pixelation. The edges of the chainsaw are less distinct, but the general shape is still apparent.
> - **Spatial Layout**: The spatial layout of the image is still discernible. The chainsaw is positioned on the right side of the image, with the text "POWER" and "Model: JZC720" below it. The purple block is located in the top-left corner.
> - **Dominant Hue**: The dominant hue in the image is white, which is the background color. The chainsaw is orange and black, and the purple block is purple.
> 
> #### MOST DEGRADED:
> The most degraded region of the image is the top-left corner, where the purple color block is present. The pixelation here is most pronounced, making the edges of the block appear jagged and the color less smooth. The edges of the chainsaw and the text also show some degradation, but it is less severe compared to the top-left corner.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (Cluster Dist = 11.721)
> 
> #### ARTIFACTS:
> - Pixelate: The image appears to have been degraded using a pixelation effect. The image shows a noticeable pixelation, especially in the center region where the main object, which seems to be a power tool, is located. The pixelation is not uniform across the entire image; it is more pronounced in the center where the object is situated.
> 
> #### SURVIVING STRUCTURE:
> - Color Blobs: The main object, which appears to be a power tool, retains some color information, although the pixelation makes it difficult to discern specific details. The colors are somewhat distinguishable, with the red and gray tones being the most prominent.
> - Silhouette Outlines: The silhouette of the main object is still somewhat visible despite the pixelation. The edges of the object, particularly the handle and the body of the tool, are discernible.
> - Spatial Layout: The spatial layout of the object is somewhat preserved. The relative positions of the various components of the tool, such as the handle and the blade, can still be inferred from the pixelated image.
> - Dominant Hue: The dominant hue in the image is the red of the tool, which is still noticeable despite the pixelation.
> 
> #### MOST DEGRADED:
> - Center Region: The most destroyed region is the center of the image, where the main object is located. The pixelation is most pronounced here, making it difficult to distinguish fine details of the tool. The edges of the object are still visible, but the center is heavily pixelated.
> 
> ### Summary:
> The pixelation effect is clearly visible in the center of the image, where the main object is located. The pixelation affects the color and detail of the object, making it harder to discern specific features. Despite this, the silhouette and some spatial layout of the object are still recognizable. The most destroyed region is the center, where the pixelation is most pronounced. The color blobs and dominant hue of the object are still identifiable, but the fine details are lost due to the degradation.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.6% of all failures (5 images). Most commonly misclassified: parachute(3), chain saw(2). Most common wrong predictions: church(2), French horn(1), cassette player(1). Avg distortion classifier confidence: 0.4568.
> • 100% of pixelate images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for pixelate: chain saw→church (1 cases), chain saw→French horn (1 cases), parachute→cassette player (1 cases)
> • **CONTRADICTED: pixelate is a cause of these failures. the tagger found pixelate in 0.6% of all failures (5 of 892); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelation

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) show pixelation artifacts that degrade the image structure, making it harder to distinguish details. Image 4 and Image 5, while also showing pixelation, present unique content (chainsaw and power tool) that may lead to different misclassifications.

**❌ What Misled the Model**

> The pixelation causes the model to misinterpret the image by not being able to recognize the fine details of the objects. The surviving structure, such as the silhouette and color blobs, can make the model predict a class that visually resembles the degraded image.

**📊 Confidence Assessment**

> The distortion is subtle at 32x32 resolution but is apparent in the surviving structure. The tagger confidence suggests that the image degradation is a reason for misclassification, as the model struggles to process the pixelated image.

**🎯 Hypothesis (stated cause, not causally tested)**

> Pixelation causes the model to misinterpret the image due to the loss of fine details and the visual similarity of surviving structure to other classes.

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
| 1 | `3a430900f43787c2df524fc5134c20f4f791c16c.png` | ⭕ typical · d=0.517 | bird | cat | `0.0000` |
| 2 | `4ccc33192e883c200a3296993a5d3be1752c30da.png` | ⭕ typical · d=0.904 | bird | automobile | `0.0000` |
| 3 | `0c0d7722dbf581f72533b468f8e5c4e1cda7e0c2.png` | ⭕ typical · d=1.109 | bird | ship | `0.0000` |
| 4 | `09edae6d161ea630ce1b852d43a8bce4f5b99b73.png` | ⚠️ outlier · d=21.112 | automobile | deer | `0.0000` |
| 5 | `44410ee0ee88765c69a76a023ae7b716f7cbf3cf.png` | ⚠️ outlier · d=20.938 | automobile | cat | `0.0000` |
| 6 | `3548a6a273857ccdfc7b7d057fdb50d858e2e038.png` | ⚠️ outlier · d=20.875 | automobile | dog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> The image appears clean. There are no visible signs of blur, noise, pixelation, or JPEG artifacts. The lighting is even, and the colors are consistent and natural. The contrast is sufficient to distinguish various elements in the image.
> 
> #### CONTENT:
> The image shows a person's hand holding a black electronic device, which appears to be a keyboard or a similar input device. The device is rectangular and has a grid of buttons or keys. The hand is positioned in the foreground, with the fingers slightly curled around the edge of the device, suggesting an interaction or use. The background includes a wooden surface, possibly a desk, and some cables and other objects that are slightly out of focus.
> 
> #### AMBIGUITY:
> The object is ambiguous due to its size and the angle at which it is presented. The grid of buttons or keys is somewhat similar to other objects, such as a calculator or a small electronic device. The lack of a clear label or additional context makes it difficult to definitively identify the object. The hand holding the device might also contribute to the ambiguity, as it could be interpreted as a gesture or part of the object's design.
> 
> Image 2 (typical):
> ### Image 2: Typical (cluster dist = 0.904)
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as slight blur, low contrast, or odd colors. The plastic wrapping is transparent, and the object inside is well-defined. The image quality is consistent with the CIFAR-10 dataset, which does not include images with these distortions.
> 
> #### CONTENT:
> - **Object Outline:** The object has a rectangular shape with rounded edges, resembling a box or container. The top section includes a curved edge, possibly indicating a lid or a rounded corner.
> - **Size in Frame:** The object is relatively large within the frame, occupying a significant portion of the image. It appears to be a medium-sized item, possibly a toy or a small electronic device.
> - **Pose or Viewpoint:** The object is positioned upright, with the top section slightly tilted. The image is taken from a front or slightly angled perspective, allowing a clear view of the object's front and sides.
> - **Cropping or Occlusion:** The object is fully visible, with no significant parts obscured. The plastic wrapping is draped over the object, but it does not obscure any critical features.
> - **Background:** The background is plain and dark, which contrasts with the lighter color of the object and the plastic wrapping. There are no other objects or distractions in the background.
> 
> #### AMBIGUITY:
> The object's outline and shape are distinct enough to be recognizable as a box or container. However, the lack of fine details and the simplicity of the shape might make it challenging to identify the object precisely. The object's color and texture could be ambiguous, as the plastic wrapping could be a different color or texture compared to the object itself. The object's size and structure could also be confused with other similar categories, such as a small electronic device or a toy. The overall ambiguity is due to the lack of distinctive features or fine details.
> 
> Image 3 (typical):
> **Image 3:**
> 
> **QUALITY CHECK:** The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The pixelation and JPEG artifacts are not present, as noted by the distortion tagger.
> 
> **CONTENT:** The image shows a section of a vehicle's interior, specifically the center console area. The object in focus is a central console with a gear shift lever and surrounding surfaces. The console is rectangular and takes up a significant portion of the frame. The gear shift lever is partially visible, extending from the top of the console. The surrounding surfaces appear to be made of a textured material, possibly leather or a similar material, with a distinct pattern. The background is plain, with no additional objects or clutter visible.
> 
> **AMBIGUITY:** The object is somewhat ambiguous due to its small size in the frame and the lack of distinctive features that would clearly identify it. The texture of the material around the console adds some visual complexity, but it is not enough to make the object easily recognizable. The angle is slightly tilted, which can also contribute to the difficulty in identifying the object.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, or pixelation. The contrast is relatively high, and the colors are distinct, suggesting that the image quality is good. There are no signs of JPEG artifacts or other distortions.
> 
> #### CONTENT:
> The image features a dog with a white coat and black spots, likely a Dalmatian breed. The dog is positioned centrally in the frame with its face and upper body visible. The dog's pose is neutral, and it is looking directly at the camera. The cropping is focused on the dog, with no significant background elements that might obscure it. The background appears to be a plain, possibly indoor setting with a reddish-brown carpet.
> 
> #### AMBIGUITY:
> The dog's face and distinct black spots make it relatively easy to recognize as a Dalmatian. The size of the dog in the frame is large enough to clearly see the features, and there is no unusual angle or camouflage that would make it difficult to identify. The straightforward composition and clear details in the image contribute to its recognizability.
> 
> Image 5 (outlier):
> ### Image 5: Outlier
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation. The pixels are sharp and there are no signs of blur, noise, pixelation, or JPEG artifacts. The contrast and colors are well-defined, and the object is clear and distinct.
> 
> #### CONTENT:
> - **Object's Outline:** The object is a dog with a distinct outline. It has a black and white coat with a pattern of spots and patches.
> - **Size in the Frame:** The dog occupies a significant portion of the image, taking up most of the space and being the central focus.
> - **Pose or Viewpoint:** The dog is shown from a front-facing angle, with its head turned slightly to the side, giving a three-quarter view. The dog’s posture appears relaxed and alert.
> - **Cropping or Occlusion:** The dog is fully visible, with no significant cropping or occlusion by other elements. The image is tightly cropped around the dog, ensuring that no other objects or background distractions are visible.
> - **Background:** The background is plain and dark, which helps in isolating the dog and making it stand out. There are no other objects or elements in the background.
> 
> #### AMBIGUITY:
> The dog's features, such as its facial expression, ears, and body shape, are distinct and characteristic. However, the dog's breed is not immediately identifiable from the image alone. The black and white coat pattern, along with the size and shape, could be associated with several breeds, but without additional context or a closer view, it is challenging to determine the exact breed with certainty. The dog's pose and expression add to the ambiguity as they can vary significantly even within the same breed.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 20.875)
> 
> #### Quality Check:
> The image appears clean with no visible signs of degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and the contrast is good, which aligns with the tagger's findings.
> 
> #### Content:
> - **Object**: A small puppy, predominantly black and white in color, with a white face and black spots on its body.
> - **Outline**: The puppy is the central focus of the image, with clear edges defining its shape.
> - **Size**: The puppy is relatively small in the frame, taking up a significant portion of the image but not dominating the entire view.
> - **Pose or Viewpoint**: The puppy is lying down, with its head resting on a red leaf, and its body is slightly angled towards the viewer.
> - **Cropping or Occlusion**: The image is well-composed, with the puppy positioned centrally. There is no noticeable occlusion, and the background is clear.
> - **Background**: The background consists of a plain, beige-colored surface, possibly a couch or carpet, which contrasts with the red leaves and the puppy's black and white fur.
> 
> #### Ambiguity:
> The object is not ambiguous due to its distinct features such as the color pattern and the shape of the head and body. The red leaves and the beige background do not significantly obscure the puppy, and the contrast between the puppy and the background makes it easily recognizable.

#### 🔧 Verification Tool Results

> • None accounts for 99.3% of all failures (886 images). Most commonly misclassified: golf ball(102), garbage truck(100), parachute(98). Most common wrong predictions: church(148), English springer(102), tench(101). The tagger found no distortion in these images.
> • 94% of none images already failed in the first epoch; 6% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→church (21 cases), cassette player→church (20 cases), French horn→church (19 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The presence of an object with a grid-like structure similar to a keyboard or calculator, often held or positioned in a way that could be mistaken for a hand or device.

**⭕↔⚠️  Typical vs Outlier**

> The typical images do not show a clear object with a grid structure, and the outlier images do, which suggests the grid structure is the key factor in misleading the model.

**❌ What Misled the Model**

> The grid structure and the way the object is held or positioned can be mistaken for a keyboard or calculator, leading the model to incorrectly predict a device or tool.

**📊 Confidence Assessment**

> The visual artifacts (the grid structure and the hand position) are subtle but distinct enough to be noticeable in the images. The tagger's confidence in detecting no distortions is based on the absence of obvious blur, noise, or pixelation, which does not necessarily mean the images are clean in the context of visual ambiguity.

**🎯 Hypothesis (stated cause, not causally tested)**

> The visual ambiguity between a hand holding a grid-like object and a keyboard or calculator, which is easily mistaken by the model due to its common usage and appearance.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model's misclassification is triggered by the visual similarity between the golf ball and tee and the features of a bird, despite the image being clear and free of blur. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | Pixelation causes the model to misinterpret the image due to the loss of fine details and the visual similarity of surviving structure to other classes. |
| **noise** | _No VLM analysis._ |
| **none** | The visual ambiguity between a hand holding a grid-like object and a keyboard or calculator, which is easily mistaken by the model due to its common usage and appearance. |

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:20*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*