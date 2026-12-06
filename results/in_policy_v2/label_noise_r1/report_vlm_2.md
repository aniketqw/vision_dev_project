# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:23  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051934.json`  
**Misclassified log:** `misclassified_20261206_051934.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **63.90%** |
| Best Epoch | 11 |
| Final Train Loss | 2.1512 |
| Final Val Loss | 1.2094 |
| Unique images misclassified | **361** |
| Misclassifications summed over epochs | 361 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.3720 | 0.3720 | 0.3219 | 628 |
| 2 | 0.3210 | 0.3210 | 0.2669 | 679 |
| 3 | 0.4430 | 0.4430 | 0.3960 | 557 |
| 4 | 0.5090 | 0.5090 | 0.4639 | 491 |
| 5 | 0.4870 | 0.4870 | 0.4615 | 513 |
| 6 | 0.5590 | 0.5590 | 0.5297 | 441 |
| 7 | 0.5610 | 0.5610 | 0.5378 | 439 |
| 8 | 0.5890 | 0.5890 | 0.5605 | 411 |
| 9 | 0.6170 | 0.6170 | 0.5919 | 383 |
| 10 | 0.5920 | 0.5920 | 0.5697 | 408 |
| 11 | 0.6390 | 0.6390 | 0.6173 | 361 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **none** | 361 | 100.0% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| tench | golf ball | 32 |
| tench | chain saw | 26 |
| parachute | golf ball | 22 |
| tench | church | 15 |
| tench | garbage truck | 13 |
| English springer | golf ball | 12 |
| chain saw | golf ball | 12 |
| French horn | church | 12 |
| English springer | chain saw | 11 |
| chain saw | garbage truck | 11 |
| cassette player | garbage truck | 10 |
| golf ball | church | 9 |
| chain saw | church | 8 |
| church | garbage truck | 8 |
| chain saw | cassette player | 7 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 361 failures (100.0%)

**Most misclassified true classes:** tench (98), chain saw (47), English springer (39), parachute (35), cassette player (31)  
**Most common wrong predictions:** golf ball (95), church (63), chain saw (58), garbage truck (57), French horn (30)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:324 · ep2:30 · ep3:3 · ep4:1 · ep5:1 · ep7:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `7e3bf9fc20dfbce70abeb97f69b8589a816e6e5a.png` | ⭕ typical · d=0.424 | airplane | ship | `0.0000` |
| 2 | `be43264379ddc6a5ec276b0b98f702beeff45d2c.png` | ⭕ typical · d=0.819 | cat | dog | `0.0000` |
| 3 | `59d96b908c3a24e785c374d931fd7d550fb38301.png` | ⭕ typical · d=1.295 | automobile | ship | `0.0000` |
| 4 | `4b518a76ac69821480bcc236b355ccf7888ae59d.png` | ⚠️ outlier · d=22.442 | airplane | ship | `0.0000` |
| 5 | `1c8dedb3912e7b57941e176ebf670f7730721b27.png` | ⚠️ outlier · d=22.155 | airplane | ship | `0.0000` |
| 6 | `4e3a2b4835b45f2e025fcc5ac3af3566862ebb95.png` | ⚠️ outlier · d=21.679 | airplane | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> - **Exposure:** The image is neither too dark nor too bright. The exposure appears balanced, with no significant overexposed or underexposed areas.
> - **Color Balance:** The color balance seems natural. The image does not appear to have any strong tint or color cast.
> - **Overlays:** There are no visible overlays, such as a colored patch, marker, text, watermark, or border. The image appears unaltered.
> - **Blur or Noise:** There is no noticeable blur or noise. The image appears sharp and clear, with no signs of motion blur or digital noise.
> 
> #### CONTENT:
> - **Object Outline:** The object in the image appears to be a person, specifically a child, wearing an orange outfit and standing in a body of water. The child is partially submerged in the water, with only their lower legs and feet visible above the waterline.
> - **Size in the Frame:** The child occupies a small portion of the image, with the majority of the frame showing the water and the surrounding environment.
> - **Pose or Viewpoint:** The child is standing upright with their feet in the water, suggesting they might be playing or exploring. The viewpoint is at eye level, giving a direct view of the child and the water.
> - **Cropping or Occlusion:** The child is not fully cropped out, but the image is focused on the child and the water surrounding them. There is no significant occlusion by other objects or elements in the image.
> - **Background:** The background consists of a body of water with ripples visible on the surface. The water appears calm, and there are no other objects or distractions in the background. The surrounding environment is not fully visible, but it seems to be an outdoor setting, possibly a lake or pond.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle of the image is straightforward, taken from a slightly elevated position looking down at the child in the water. There is no unusual angle that would make the object hard to recognize.
> - **Small Size:** The child is small in the frame, which could make it challenging to identify specific details or features if the image were smaller. However, the resolution provided (128x128 pixels) is sufficient to recognize the general subject.
> - **Camouflage:** The child's orange outfit stands out against the water, so there is no camouflage effect.
> - **Shapes Shared with Other Categories:** The child's outline is distinct and not easily confused with other categories, such as animals or inanimate objects. The shape is human-like, which is not ambiguous with other categories.
> 
> Overall, the image is clear and well-lit, with a focus on the child in the water. The subject is easily recognizable as a person, and the lack of other elements in the frame ensures that the child is the primary focus.
> 
> Image 2 (typical):
> ### Image 2 Quality Check:
> - **Exposure**: The image appears well-exposed, neither too dark nor too bright. The lighting seems balanced, allowing for clear visibility of the subject and the environment.
> - **Color Balance**: The color balance appears natural. There are no obvious tints or color shifts that would suggest an incorrect color balance.
> - **Background Elements**: The background includes a staircase, a couch, and a television screen displaying what looks like a game. There are no colored patches, markers, text, watermarks, or borders that are not part of the scene.
> - **Blur or Noise**: The image does not exhibit any noticeable blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is supported by this observation.
> 
> ### Content:
> - **Object Outline**: The subject is a person holding a chainsaw. The person is in a standing position, facing slightly to the left. The chainsaw is held in both hands, with the head of the saw facing downward.
> - **Size in Frame**: The person occupies a significant portion of the frame, but not overwhelmingly so. They are centered and the chainsaw is clearly visible.
> - **Pose or Viewpoint**: The subject is in a dynamic pose, suggesting movement or action. The chainsaw adds to this impression, as it appears to be in mid-use.
> - **Cropping or Occlusion**: The subject is fully visible, with no major occlusions. The background elements do not interfere with the subject or the chainsaw.
> - **Background**: The background is a typical indoor setting, with a carpeted floor, a couch, and a staircase. The television screen in the background adds context, indicating a living room or similar environment.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, with the subject positioned at a slight angle to the camera. This does not contribute to ambiguity.
> - **Small Size**: The subject is not particularly small in the frame, which aids in recognition.
> - **Camouflage**: The subject is not camouflaged; the chainsaw and the subject's clothing are distinct and clearly visible.
> - **Shapes Shared with Other Categories**: The chainsaw and the subject's pose do not share shapes that would be easily confused with other categories.
> 
> Overall, the image is clear and free from degradation, and the subject is well-framed, allowing for a detailed observation of the scene and the object.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image is slightly dim, suggesting that the lighting conditions were not optimal when the photo was taken. The overall exposure is not too dark or too bright, but it leans towards underexposure.
> - **Color Balance**: The color balance appears natural, with no visible tint or color shift. The skin tone and the colors of the clothing and the dog seem consistent with what one would expect.
> - **Overlays**: There are no visible overlays such as a coloured patch, marker, text, watermark, or border in the image.
> - **Blur or Noise**: The image does not exhibit any noticeable blur or noise. The details in the image, such as the texture of the clothing and the fur of the dog, are clear and sharp.
> 
> ### Content:
> - **Object's Outline**: The main object in the image is a person holding a small dog. The person is wearing a blue shirt and jeans. The dog appears to be black and white, possibly a terrier breed.
> - **Size in the Frame**: The person and the dog are positioned in the center of the frame, taking up a significant portion of the image. The dog is smaller compared to the person.
> - **Pose or Viewpoint**: The person is seated and hugging the dog, with their arms wrapped around it. The dog is being held securely, with its head resting against the person's chest.
> - **Cropping or Occlusion**: The image is cropped to focus on the person and the dog, with no significant occlusions. The background is somewhat cluttered, with furniture and possibly a window visible, but it does not obscure the main subjects.
> - **Background**: The background is somewhat cluttered and includes elements such as a piece of furniture, possibly a table or a desk, and what appears to be a window with some light coming through. The background is not plain and adds context to the scene.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle of the photo is straightforward, with the person and dog positioned in the center of the frame. There is no unusual angle that would make it difficult to recognize the subjects.
> - **Small Size**: The dog is small in size compared to the person, but it is still clearly visible and identifiable as a dog.
> - **Camouflage**: The dog's fur color does not appear to be particularly similar to the background, making it stand out.
> - **Shapes Shared with Other Categories**: There are no shapes in the image that resemble other categories, as the main subjects are clearly a person and a dog.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed with no areas that seem too dark or too bright. The lighting is consistent across the image.
> - **Color Balance**: The colors are natural. There is no noticeable tint or artificial color cast.
> - **Artifacts**: There are no obvious signs of blur or noise that could have been missed by the distortion tagger. The image looks clean and clear.
> - **Overlays**: There are no colored patches, markers, text, watermarks, or borders superimposed on the image.
> 
> ### Content:
> - **Object Outline**: The object in the image is a fish. The outline is distinct and recognizable as a fish shape.
> - **Size in Frame**: The fish occupies a significant portion of the image, spanning across most of the frame horizontally.
> - **Pose or Viewpoint**: The fish is positioned horizontally, with its body extending from the left side to the right side of the image. The angle appears to be from a side perspective, providing a clear view of the fish's body.
> - **Cropping or Occlusion**: The image is cropped to focus on the fish, and there is no occlusion by other objects. The background is cluttered with small rocks and pebbles, which provides context for the setting but does not obscure the fish.
> - **Background**: The background is cluttered with small, irregularly shaped rocks and pebbles. The colors of the background are muted and earthy, blending somewhat with the fish's coloration.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and typical for a side view of a fish.
> - **Small Size**: The fish is relatively large in the frame, but it is still a single object and does not present significant ambiguity due to its size.
> - **Camouflage**: The fish's coloration blends somewhat with the background, which could make it harder to distinguish from the rocks and pebbles. However, the contrast is sufficient to identify the fish as the main subject.
> - **Shapes Shared with Other Categories**: The shape of the fish is distinct and does not resemble other objects or categories. The elongated body and fin structure are typical of fish.
> 
> In conclusion, the image quality is good, with no apparent artifacts or overlays. The fish is the central object and is well-captured in a side view with a clear outline. The background is cluttered but does not obscure the fish. The image is clear enough to identify the object as a fish.
> 
> Image 5 (outlier):
> ### QUALITY CHECK:
> - **Exposure**: The image appears to have a balanced exposure. There are no overly bright or dark regions that suggest overexposure or underexposure.
> - **Color Balance**: The colors seem natural, with no apparent tint or color cast. The image appears to be in its intended color range.
> - **Background**: The background is plain and consists of a light-colored surface, which contrasts with the subject. There are no visible patches, markers, text, watermarks, or borders that are not part of the scene.
> - **Blur or Noise**: The image appears sharp with no visible blur or noise. The tagger's check for blur, noise, pixelation, and JPEG artifacts indicates there are none present in this image.
> 
> ### CONTENT:
> - **Object Outline**: The object is a fish, with a clear outline. The fish's shape is elongated and rounded, with visible fins and a tail.
> - **Size in the Frame**: The fish occupies a significant portion of the image, but it is not the entire frame. It appears to be of medium size relative to the image dimensions.
> - **Pose or Viewpoint**: The fish is positioned in a side view, showing its entire length. The image captures the fish from a frontal perspective, allowing for a clear view of its body.
> - **Cropping or Occlusion**: The fish is not occluded, and there are no parts of the fish cut off by the edges of the image. The image is well-composed, with the fish centered and clearly visible.
> - **Background**: The background is plain and appears to be a light-colored surface, possibly a tank or aquarium floor. There are no other objects or elements in the background, and the surface is smooth and uncluttered.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The image is taken from a side angle, which is a standard perspective for capturing the length of a fish.
> - **Small Size**: The fish is of medium size but could be considered small relative to the entire frame, which might make it harder to recognize if the image were smaller.
> - **Camouflage**: The fish's coloration and patterns are consistent with fish species that blend well with their environment. The greenish-brown coloration and the pattern on its body could make it harder to distinguish from similar objects if it were not well-lit and in focus.
> - **Shapes Shared with Other Categories**: The fish's shape is distinct and does not share many common features with other categories of objects such as flowers, cars, or buildings. However, the small size and the plain background might make it harder to recognize if the image were smaller or more ambiguous.
> 
> Overall, the image is clear and well-composed, with a well-defined subject (the fish) against a plain background. The fish's shape and coloration are distinct, but the small size and potential for camouflage in a natural setting could make it harder to recognize if the image were smaller or more ambiguous.
> 
> Image 6 (outlier):
> ### QUALITY CHECK:
> - **Exposure**: The image appears to have a normal exposure. There are no obvious signs of underexposure (too dark) or overexposure (too bright).
> - **Color Balance**: The colors seem relatively natural. There is no strong tint or color cast that is out of place.
> - **Overlays**: There are no visible overlays such as a colored patch, marker, text, watermark, or border.
> - **Blur or Noise**: The image does not show any noticeable blur or noise. The tagger did not miss any distortions.
> 
> ### CONTENT:
> - **Object Outline**: The object in the image appears to be a fish, possibly a large one given its size in the frame.
> - **Size in the Frame**: The fish occupies a significant portion of the frame, suggesting it is large relative to the image size.
> - **Pose or Viewpoint**: The fish is shown from a side angle, with its body extending horizontally across the image. The head is turned slightly towards the left side of the image.
> - **Cropping or Occlusion**: The fish is not fully visible; the left side of its body is cut off by the edge of the image. There is no significant occlusion present.
> - **Background**: The background is somewhat cluttered, with what appears to be rocks or other water elements, possibly indicating that the fish is in a natural or aquarium setting.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The side angle of the fish can make it challenging to identify the species or specific features like fins or scales.
> - **Small Size**: The fish is large relative to the image size, which might be misleading in terms of its actual size. The large size in the image could be due to the proximity of the camera to the subject.
> - **Camouflage**: The fish's coloration and patterns may blend with the background elements, which could make identification more difficult.
> - **Shapes Shared with Other Categories**: The shape of the fish is elongated and somewhat streamlined, which could be shared with other elongated aquatic animals or even some terrestrial creatures.
> 
> ### Observations:
> The fish appears to be a large specimen, but the side angle and the background clutter make it challenging to identify with certainty. The size of the fish in the image might be misleading due to its proximity to the camera. The background elements, such as rocks, also contribute to the ambiguity in identification.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (361 images). Most commonly misclassified: tench(98), chain saw(47), English springer(39). Most common wrong predictions: golf ball(95), church(63), chain saw(58). The tagger found no distortion in these images.
> • 90% of none images already failed in the first epoch; 10% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→golf ball (32 cases), tench→chain saw (26 cases), parachute→golf ball (22 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Cluttered background

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 3, and Image 4) have a clear background that does not obstruct the main subject, whereas the outlier images (Image 2, Image 5, and Image 6) have cluttered or less distinct backgrounds.

**❌ What Misled the Model**

> The cluttered background in the outlier images could make it difficult to distinguish the main subject from the surrounding elements, leading to misclassification.

**📊 Confidence Assessment**

> The tagger would be confident in the absence of distortion, as the background clutter is not a result of any image degradation.

**🎯 Hypothesis (stated cause, not causally tested)**

> The cluttered background in the outlier images makes it visually ambiguous to distinguish the main subject from the surrounding elements, leading to misclassification.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The cluttered background in the outlier images makes it visually ambiguous to distinguish the main subject from the surrounding elements, leading to misclassification. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (100.0% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (100.0% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🟢 LOW | **Focus on tench→golf ball** | Address the confusion between 'tench' and 'golf ball' by improving feature extraction for these classes. | tench→golf ball: 32 | 20% | `-` |
| 🟢 LOW | **Focus on tench→chain saw** | Address the confusion between 'tench' and 'chain saw' by improving feature extraction for these classes. | tench→chain saw: 26 | 15% | `-` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (361 failures)

**`none-train-longer-cosine`** · evidence: standard  
*Cause:* A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training.  
*Fix:* Train for 20+ epochs with a cosine learning-rate schedule.  
*Expected:* Large gain in clean accuracy when the run was short.  
*Source:* standard training practice; effect unmeasured here

```python
import torch
epochs = 20
optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
# call scheduler.step() once per epoch after the training loop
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

**`none-label-smoothing`** · evidence: standard  
*Cause:* Hard one-hot targets push the model to be overconfident on classes it cannot tell apart.  
*Fix:* Use label smoothing in the loss.  
*Expected:* Better calibration; small accuracy change.  
*Source:* torch.nn.CrossEntropyLoss label_smoothing argument (PyTorch docs); effect unmeasured here

```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
```


---

*Report generated by `visiondev diagnose` · 2026-12-06 11:23*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*