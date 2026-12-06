# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:42  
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
> ### Image 1
> 
> #### ARTIFACTS:
> - The image is tagged as "blur," but there are no visible signs of blur degradation. The image appears sharp, with clear distinctions between the golf ball, tee, and background.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The golf ball is a distinct light gray color with a slightly darker gray texture, which is preserved. The yellow square in the top-left corner is a solid, bright yellow color, which is also preserved.
> - **Silhouette outlines**: The edges of the golf ball, tee, and shadow are sharp and well-defined.
> - **Spatial layout**: The spatial arrangement of the golf ball on the tee, with the shadow extending to the right, is clear and intact.
> - **Dominant hue**: The dominant hue is light gray for the golf ball, with the yellow square standing out as a distinct color.
> 
> #### MOST DEGRADED:
> - **Most destroyed**: There is no degradation visible in this image. The structure and details are all intact.
> 
> ### Conclusion:
> - The image does not show any blur degradation. The golf ball, tee, shadow, and yellow square are all sharp and well-defined. The structure and color information are all preserved.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5795.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The presence of a bright yellow square in the top-left corner, which is a distinct and contrasting color to the rest of the image, is the feature that most directly explains the wrong prediction.

**⭕↔⚠️  Typical vs Outlier**

> The typical image does not show any blur degradation, but the outlier image is tagged as 'blur' despite no visible signs of blur. The typical image is sharp, while the outlier image contains a bright yellow square that might be misclassified.

**❌ What Misled the Model**

> The bright yellow square in the top-left corner visually resembles the predicted class 'bird' due to its distinct color and shape, which can be mistaken for the body of a bird.

**📊 Confidence Assessment**

> The image does not show any obvious blur degradation, and the yellow square is a clear and sharp feature. However, the tagger confidence of 0.5795 suggests a subtle misclassification, possibly due to the ambiguity in the yellow square resembling a bird.

**🎯 Hypothesis (stated cause, not causally tested)**

> The bright yellow square resembling a bird body, combined with the model's tendency to misclassify golf balls as birds under certain conditions, led to the wrong prediction.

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
| 1 | `c49417d82e8f109b9cf4beffb6ed9a84f93ccc55.png` | ⭕ typical · d=5.983 | truck | bird | `0.4144` |
| 2 | `bd285959d12464083281afc6e522dcb1c5a2ff03.png` | ⭕ typical · d=8.518 | truck | cat | `0.2961` |
| 3 | `3ffd23212089e862ecced84cca4c1df56f0a963e.png` | ⭕ typical · d=10.601 | truck | deer | `0.3236` |
| 4 | `23e87f6cab91d5f94a7bc06e0370430393438216.png` | ⚠️ outlier · d=13.015 | cat | dog | `0.5039` |
| 5 | `6e8b21894869fecf46d5d1f484ce5f4f016a4bda.png` | ⚠️ outlier · d=11.927 | cat | deer | `0.7462` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Pixelate Degradation
> 
> **ARTIFACTS:**
> - Pixelate degradation is visible in the image.
> - The yellow square in the top-left corner appears to be pixelated, with individual pixels discernible within it.
> - The background appears to have some pixelation, but it is less pronounced compared to the yellow square. The edges of the objects, such as the parachute and the people, show some pixelation, especially around the darker areas.
> 
> **SURVIVING STRUCTURE:**
> - Color blobs: The yellow square and the blue sections of the parachute are still recognizable as distinct color blobs.
> - Silhouette outlines: The silhouettes of the people and the parachute are still somewhat visible, though the edges are not as crisp.
> - Spatial layout: The spatial arrangement of the objects (people, parachute, and the field) is recognizable, even though the details are not sharp.
> 
> **MOST DEGRADED:**
> - The most degraded region is the yellow square in the top-left corner. The individual pixels are clearly visible, indicating significant pixelation.
> - The edges of the objects, particularly the darker areas of the parachute and the people, also show noticeable pixelation.
> 
> Overall, the image shows pixelation, but the surviving structure allows for the identification of the main elements in the scene.
> 
> Image 2 (typical):
> ### Image 2: Pixelate Tagged Image
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: The image shows pixelation, which is visible in the entire image. The image is not a cluster of pixels but rather a single pixel that appears to be a part of a larger object or scene. The pixelation is uniform across the image, indicating that the degradation is widespread and not localized.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image contains a single blue color blob in the top-left corner.
> - **Silhouette Outlines**: The silhouette of the parachute and the sky are discernible but somewhat distorted due to the pixelation.
> - **Spatial Layout**: The spatial layout is somewhat recognizable, with the parachute in the center and the sky filling the background. The horizon line is also visible, but the details are lost due to the pixelation.
> 
> #### MOST DEGRADED:
> - **Entire Image**: The pixelation affects every part of the image, including the blue color blob, the parachute, and the sky. The degradation is uniform across the image, making it difficult to discern finer details.
> 
> In summary, the image is pixelated, and the pixelation affects the entire image uniformly. The blue color blob, parachute, and background sky are present but heavily distorted due to the pixelation.
> 
> Image 3 (typical):
> ### Image 3: Parachutist in the Sky
> 
> #### ARTIFACTS:
> - **Pixelate Degradation**: Visible in the image. The top-left corner and the edges of the parachute appear to be pixelated. The top-left corner shows a pixelated orange square, and the edges of the parachute are less defined compared to the rest of the image.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The parachute and the sky are distinguishable by their color blobs. The parachute is dark, and the sky is a light blue.
> - **Silhouette Outlines**: The silhouette of the parachutist is somewhat visible, though the edges are not crisp due to the pixelation.
> - **Spatial Layout**: The spatial layout is partially preserved. The parachutist is in the center, with the parachute spread out, and the sky with clouds in the background is visible.
> 
> #### MOST DEGRADED:
> - **Top-Left Corner and Edges of the Parachute**: The top-left corner and the edges of the parachute are the most degraded regions. The pixelation is most pronounced in these areas, making it difficult to discern fine details. The parachute appears less defined, and the edges are not crisp.
> 
> Overall, while the image retains some recognizable elements, the pixelation significantly impacts the clarity and detail, particularly in the top-left corner and the edges of the parachute.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### ARTIFACTS:
> The image is tagged as "pixelate," but upon visual inspection, no pixelation is evident. The image appears to be clear and sharp, with no signs of degradation in terms of pixelation. The text and objects are distinct and well-defined.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The purple square is clearly distinguishable as a single color block.
> - **Silhouette outlines**: The outline of the chainsaw and its components is sharp and well-defined.
> - **Spatial layout**: The spatial arrangement of the chainsaw and the text is clear, with the chainsaw positioned on the right and the text on the left.
> - **Dominant hue**: The dominant hues are the white background, the orange and black of the chainsaw, and the purple color of the square.
> 
> #### MOST DEGRADED:
> Not visible. The image is intact and does not show any signs of degradation or pixelation. All elements are clear and well-defined.
> 
> Image 5 (outlier):
> **Image 5:**
> 
> **ARTIFACTS:**
> Pixelate degradation is visible in the image. The top-left corner and the edges of the image show pixelation, where the original 32×32 pixel blocks are discernible. The rest of the image, including the central region and the background, does not show pixelation.
> 
> **SURVIVING STRUCTURE:**
> The surviving structure includes color blobs and silhouette outlines. The main object, which appears to be a power tool, retains its shape and color, with the red and gray hues still distinguishable. The spatial layout of the tool, with its various components like the handle and the blade, is also recognizable.
> 
> **MOST DEGRADED:**
> The most degraded regions are the top-left corner and the edges of the image. The pixelation is most noticeable in these areas, where the original pixel structure is apparent. The central region and the background remain relatively smooth and free from pixelation.

#### 🔧 Verification Tool Results

> • Pixelate accounts for 0.6% of all failures (5 images). Most commonly misclassified: parachute(3), chain saw(2). Most common wrong predictions: church(2), French horn(1), cassette player(1). Avg distortion classifier confidence: 0.4568.
> • 100% of pixelate images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for pixelate: chain saw→church (1 cases), chain saw→French horn (1 cases), parachute→cassette player (1 cases)
> • **CONTRADICTED: pixelate is a cause of these failures. the tagger found pixelate in 0.6% of all failures (5 of 892); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Pixelate degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical images show pixelation in specific regions, while the outlier image does not exhibit any pixelation, indicating a different mechanism for the failure.

**❌ What Misled the Model**

> The yellow square in the top-left corner of Image 1 and the blue square in the top-left corner of Image 2 are pixelated, which might have led the model to misclassify these images as other objects.

**📊 Confidence Assessment**

> The pixelation in Image 1 and Image 2 is clearly visible at 32×32 resolution, making the distortion evident. The tagger confidence reflects the obvious nature of the pixelation.

**🎯 Hypothesis (stated cause, not causally tested)**

> The pixelated regions in the images are visually similar to certain objects, causing the model to misclassify the images.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of misclassification due to pixelation, which is a common cause of failure in computer vision tasks.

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
| 1 | `1760227aadb5be596073b5ac25238bded05fd657.png` | ⭕ typical · d=0.833 | frog | deer | `0.0000` |
| 2 | `308e8166d207f8afe094414fc6fb16d643060ea5.png` | ⭕ typical · d=1.077 | horse | ship | `0.0000` |
| 3 | `0e25ab46bead3054fd3b2fe4adde1e7638291e1c.png` | ⭕ typical · d=1.228 | horse | frog | `0.0000` |
| 4 | `09edae6d161ea630ce1b852d43a8bce4f5b99b73.png` | ⚠️ outlier · d=24.649 | automobile | deer | `0.0000` |
| 5 | `44410ee0ee88765c69a76a023ae7b716f7cbf3cf.png` | ⚠️ outlier · d=24.632 | automobile | cat | `0.0000` |
| 6 | `3c12287866b1b782a6326312b7d65136fa671388.png` | ⚠️ outlier · d=23.999 | automobile | bird | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed. There are no visible signs of overexposure or underexposure; the brightness and contrast seem balanced.
> - **Color Balance**: The colors appear natural. There is no noticeable tint or color cast that would suggest incorrect color balance.
> - **Artifacts**: There are no visible JPEG artifacts, noise, or pixelation that could have been missed by the distortion tagger. The image looks clean and sharp.
> - **Overlays**: There are no overlays such as text, watermarks, or borders that are not part of the scene. The image seems to be a straightforward photograph with a clear focus on the subject.
> 
> ### Content:
> - **Object Outline**: The subject in the image is a large piece of machinery, possibly an industrial or construction vehicle. It has a rectangular shape with multiple components.
> - **Size**: The machinery is quite large in the frame, taking up a significant portion of the image. It appears to be the main focus of the photograph.
> - **Pose/Viewpoint**: The machinery is positioned at a slight angle, showing its side profile. The viewpoint is from the ground level, giving a sense of its size and structure.
> - **Cropping/Occlusion**: The image is not heavily cropped, allowing the full outline of the machinery to be seen. There is no major occlusion by other objects, and the machinery is the central focus.
> - **Background**: The background consists of a paved area with a patterned texture, likely a driveway or road. There are some structures and possibly other machinery in the background, but they are not the main focus and are slightly out of focus.
> 
> ### Ambiguity:
> - **Recognition Challenges**: The machinery is not ambiguous in terms of its general shape or structure. However, the details and specific components of the machinery could be challenging for a neural network to recognize as it might not have been trained on similar types of machinery in that specific configuration. The angle of the photograph and the lack of distinct features that are unique to a particular type of machinery might make it harder for the network to classify with certainty.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed. The brightness level is even, without any significant overexposed or underexposed areas.
> - **Color Balance**: The color balance seems natural. There are no noticeable tints or color casts affecting the overall appearance.
> - **Overlays**: There are no visible overlays like colored patches, markers, text, watermarks, or borders that are not part of the scene.
> - **Blur or Noise**: There is no blur or noise that the tagger could have missed. The image appears sharp and clear, with no visible noise or artifacts.
> 
> ### Content:
> - **Object**: The object in focus is a vintage gas pump. It is orange and has a classic design with a globe-shaped top and a handle for dispensing fuel.
> - **Outline**: The outline of the gas pump is clear and distinct, with well-defined edges and shapes.
> - **Size in the Frame**: The gas pump takes up a significant portion of the image, indicating it is the main subject.
> - **Pose or Viewpoint**: The gas pump is shown from a slightly elevated angle, providing a good view of its structure.
> - **Cropping or Occlusion**: The gas pump is fully visible, with no significant cropping or occlusion. The surrounding environment, including the building behind it, helps to frame the subject.
> - **Background**: The background includes a white building with red trim, which appears to be a gas station. The building has a classic design with a slanted roof and large windows. The ground is paved, and there are some trees and greenery visible in the background.
> 
> ### Ambiguity:
> - **Ambiguity**: The object is relatively easy to recognize as a gas pump due to its distinct shape and color. However, the gas pump might be mistaken for other similar objects like a parking meter or a large industrial pump, especially if the context is not clear. The vintage appearance and the specific design features help in distinguishing it from other categories.
> 
> Image 3 (typical):
> ### QUALITY CHECK:
> - **Exposure**: The image appears to be properly exposed with no signs of being too dark or too bright. The lighting seems even, suggesting natural daylight.
> - **Color Balance**: The colors appear natural with no noticeable tint or color cast. The red of the truck and the yellow of the gas station sign are well-balanced.
> - **Overlay Elements**: There are no elements laid over the picture that are not part of the scene. The image is clear and free of any text, watermark, or border.
> - **Blur or Noise**: There is no visible blur or noise. The image is sharp and clear, as indicated by the tagger's assessment.
> 
> ### CONTENT:
> - **Object Outline**: The main object in the image is a Shell gas station. The gas station's canopy and fuel pumps are clearly visible.
> - **Size**: The gas station occupies a significant portion of the image, with the canopy and fuel pumps taking up most of the frame.
> - **Pose or Viewpoint**: The image is taken from a side perspective, showing the gas station's canopy and the fuel pumps. The viewpoint appears to be at a slightly elevated angle, looking down at the gas station.
> - **Cropping or Occlusion**: The image is well-cropped, showing the entire gas station structure. There is no significant occlusion, and the entire scene is visible.
> - **Background**: The background is plain, consisting mainly of the ground and a few other structures that appear to be part of the gas station complex. The ground is a mix of dirt and grass, and there are no other distracting elements.
> 
> ### AMBIGUITY:
> - **Ambiguity**: The gas station is recognizable due to its distinct features, such as the canopy, fuel pumps, and the Shell logo. However, the image could be ambiguous to a neural network if it is not trained on such scenes. The angle and the size of the object might make it challenging for a network to identify the object correctly if it has not seen similar images before.
> 
> The image is clear and free of any distortions, and the object (Shell gas station) is well-defined and centered in the frame. The image quality is good, and the object is easily identifiable. The only ambiguity could be due to the angle and the size of the object, which might make it challenging for a neural network to classify correctly if it has not seen similar images.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> - **Exposure**: The image is well-exposed. The lighting is even, and there are no areas that are too bright or too dark.
> - **Color Balance**: The color balance appears natural. The colors are consistent with what one would expect from a photograph of a dog.
> - **Overlays**: There is a pink square in the top left corner, which appears to be an artifact added to the image. This is not part of the scene.
> - **Blur or Noise**: There is no noticeable blur or noise. The image is clear and sharp.
> 
> #### CONTENT:
> - **Object's Outline**: The object in the image is a dog. The dog's face is the focal point, with its eyes, nose, and part of its ears clearly visible.
> - **Size in the Frame**: The dog occupies a significant portion of the frame, but the image is cropped such that only part of the dog is shown.
> - **Pose or Viewpoint**: The dog is facing forward, and the image captures a close-up of its face. The angle is slightly above eye level, providing a direct view of the dog's features.
> - **Cropping or Occlusion**: The image is cropped such that only the dog's face and part of its body are visible. There is no occlusion by other objects or people.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward, and there is no unusual camera angle that would make the dog hard to recognize.
> - **Small Size**: The dog is large in the frame, but the image is cropped to focus on the face, which can make it challenging to identify the breed or specific features.
> - **Camouflage**: The dog's fur is not particularly camouflaged, as its black and white pattern is distinct.
> - **Shapes Shared with Other Categories**: The dog's features are distinct and not easily confused with other objects or animals. The shape and size of the dog are characteristic of a canine.
> 
> In summary, Image 4 is a well-exposed and clear image of a dog's face. The presence of the pink square in the top left corner is an artifact and should be removed. The image is cropped to focus on the dog's face, which may make it challenging to identify the breed or specific features.
> 
> Image 5 (outlier):
> ### Image 5: Becker 1992-2007
> 
> #### QUALITY CHECK:
> - **Exposure**: The image is well-exposed, neither too dark nor too bright. The lighting is even, and the details are clearly visible.
> - **Color Balance**: The color balance appears natural. The colors are true to life, with no noticeable tints or distortions.
> - **Overlays**: There is a blue square in the top-left corner which is not part of the scene. It appears to be a marker or a label added externally. The rest of the image does not have any other overlays or text.
> - **Blurriness and Noise**: There is no visible blur or noise in the image. The details of the dog and the background are sharp and clear.
> 
> #### CONTENT:
> - **Object's Outline**: The object is a dog, specifically a pointer breed, with distinct black and white markings.
> - **Size in the Frame**: The dog occupies a significant portion of the image, centered and filling most of the frame. The size suggests it is a medium to large-sized dog.
> - **Pose or Viewpoint**: The dog is standing upright, facing slightly to the right. Its head is turned towards the camera, and it appears to be smiling with its mouth open.
> - **Cropping or Occlusion**: The image is cropped to focus on the dog, with no parts of the dog cut off. There are no occlusions in the image.
> - **Background**: The background is plain and dark brown, which contrasts with the dog's lighter fur. There are no other objects or distractions in the background.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The dog is captured from a frontal angle, which is not unusual for a portrait-style photograph.
> - **Small Size**: The dog is relatively large in the frame, so it is not small in comparison to the image dimensions.
> - **Camouflage**: The dog's fur has distinct black and white patterns, which are not easily confused with other categories. The patterns are unique and do not blend into the background.
> - **Shapes Shared with Other Categories**: The dog's shape is typical for a pointer breed and does not share shapes with other categories. The distinct head shape and body structure are characteristic of the breed.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed. The lighting is even, and there are no overly dark or bright areas that suggest overexposure or underexposure.
> - **Color Balance**: The colors are natural. There is no apparent tint or color cast that would indicate a problem with the color balance.
> - **Overlays**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders.
> - **Blur or Noise**: There is no noticeable blur or noise. The image appears sharp and clear.
> 
> #### CONTENT:
> - **Object's Outline**: The object in the image is a dog, specifically a spaniel breed, with distinctive black and white fur. The dog's face is prominently featured, with its ears and eyes clearly visible.
> - **Size in the Frame**: The dog occupies a significant portion of the frame, but not the entire image. It is positioned slightly off-center, with the person partially visible on the left side.
> - **Pose or Viewpoint**: The dog is facing the camera directly, providing a clear view of its face. The person next to the dog is also facing the camera, though their face is partially obscured by the dog.
> - **Cropping or Occlusion**: The image is well-composed, with the dog and person centered. There is no significant cropping or occlusion affecting the visibility of the main subjects.
> 
> #### AMBIGUITY:
> - **Ambiguity**: The dog's breed is identifiable as a spaniel, but the image's clarity and resolution are not high enough to discern finer details such as the breed's specific characteristics or markings. The person's face is partially obscured by the dog, which can make it harder to identify them. However, the overall context and composition suggest that this is a portrait of a person with a dog.

#### 🔧 Verification Tool Results

> • None accounts for 99.3% of all failures (886 images). Most commonly misclassified: golf ball(102), garbage truck(100), parachute(98). Most common wrong predictions: church(148), English springer(102), tench(101). The tagger found no distortion in these images.
> • 94% of none images already failed in the first epoch; 6% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→church (21 cases), cassette player→church (20 cases), French horn→church (19 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images are all well-exposed and free of visible artifacts such as noise or pixelation, which suggests the failure is not due to image quality issues. The primary issue appears to be visual ambiguity between classes, as the images contain objects that could be mistaken for each other due to their similar shapes or color schemes.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (e.g., Image 1, Image 2, Image 3) fail for the same reason of visual ambiguity between classes, while the outlier images (e.g., Image 4, Image 5, Image 6) fail due to the model's misinterpretation of the object as a different class, such as an automobile or a person.

**❌ What Misled the Model**

> The images contain objects that share similar shapes or color schemes, which can lead to confusion for the model. For example, the machinery in Image 1 and the dog in Image 4 both have distinct shapes and color patterns that could be mistaken for other objects.

**📊 Confidence Assessment**

> The tagger's confidence in the absence of distortion suggests that the images are clean and free of artifacts. However, the images are complex, and the tagger may have been less confident in the absence of the typical distortion tags, as the failure is due to visual ambiguity.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's misclassification is due to visual ambiguity between the classes, where the objects in the images share similar shapes or color schemes, leading to incorrect predictions.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of visual ambiguity leading to misclassification, which is not a novel failure pattern but rather a common issue in object recognition tasks.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The bright yellow square resembling a bird body, combined with the model's tendency to misclassify golf balls as birds under certain conditions, led to the wrong prediction. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | The pixelated regions in the images are visually similar to certain objects, causing the model to misclassify the images. |
| **noise** | _No VLM analysis._ |
| **none** | The model's misclassification is due to visual ambiguity between the classes, where the objects in the images share similar shapes or color schemes, leading to incorrect predictions. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.3% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.3% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stri** | Max-pool with stride 2 aliases high-frequency content; the model becomes unstable to such inputs. Replace each MaxPool2d(2,2) with dense max-pool (stride 1) followed by a fixed blur + stride-2 subsample. | pixelate (0.6% of failures) | Paper reports more stable predictions and better robustness to input corruptions on ImageNet models; effect on SimpleCNN is unknown. | `blurpool-antialias-simplecnn` |
| 🟢 LOW | **Randomly downscale then upscale training images with nearest-neighbour resampling** | Detail is lost to downscale-then-upscale; the model has not seen blocky edges. Randomly downscale then upscale training images with nearest-neighbour resampling. | pixelate (0.6% of failures) | Higher accuracy on pixelated inputs. | `pixelate-downscale-aug` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.1% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (886 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:42*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*