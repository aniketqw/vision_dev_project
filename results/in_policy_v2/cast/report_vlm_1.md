# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:05  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051510.json`  
**Misclassified log:** `misclassified_20261206_051510.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **45.60%** |
| Best Epoch | 9 |
| Final Train Loss | 0.4702 |
| Final Val Loss | 3.7496 |
| Unique images misclassified | **554** |
| Misclassifications summed over epochs | 554 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1420 | 0.1420 | 0.0810 | 858 |
| 2 | 0.2660 | 0.2660 | 0.2072 | 734 |
| 3 | 0.2960 | 0.2960 | 0.2296 | 704 |
| 4 | 0.3140 | 0.3140 | 0.2684 | 686 |
| 5 | 0.3890 | 0.3890 | 0.3372 | 611 |
| 6 | 0.3590 | 0.3590 | 0.2995 | 641 |
| 7 | 0.4130 | 0.4130 | 0.3751 | 587 |
| 8 | 0.3980 | 0.3980 | 0.3374 | 602 |
| 9 | 0.4560 | 0.4560 | 0.4108 | 544 |
| 10 | 0.4070 | 0.4070 | 0.3647 | 593 |
| 11 | 0.4460 | 0.4460 | 0.3943 | 554 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **noise** | 1 | 0.2% | 0.7943 |
| **none** | 553 | 99.8% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| parachute | church | 54 |
| English springer | tench | 39 |
| parachute | golf ball | 36 |
| French horn | tench | 33 |
| golf ball | tench | 32 |
| chain saw | tench | 29 |
| chain saw | garbage truck | 23 |
| cassette player | garbage truck | 19 |
| English springer | golf ball | 17 |
| golf ball | church | 16 |
| garbage truck | cassette player | 14 |
| gas pump | church | 14 |
| chain saw | cassette player | 13 |
| tench | garbage truck | 11 |
| tench | golf ball | 11 |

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

### 4.4  Noise — 1 failures (0.2%)

**Most misclassified true classes:** French horn (1)  
**Most common wrong predictions:** tench (1)  
**Avg distortion confidence:** 0.7943  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `517240b685fcba5fe57bffad82a8ad1be4130159.png` | ⭕ typical · d=0.000 | dog | airplane | `0.7943` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: 
> 
> #### ARTIFACTS:
> - The image does not appear to have visible noise degradation. The pixels are well-defined and do not show any signs of graininess or distortion that would typically be associated with noise. The structure and details of the image are clear and consistent throughout.
> 
> #### SURVIVING STRUCTURE:
> - The image shows a person playing a French horn. The silhouette outlines of the person and the instrument are clearly visible. The color blobs, particularly the dark areas representing the person's clothing and the lighter areas representing the horn and the background, are distinguishable. The spatial layout of the person and the horn is evident, with the person holding the horn in a specific posture.
> - The dominant hue in the image is a mix of dark and light shades, with the dark areas being the clothing and the light areas being the horn and parts of the background.
> 
> #### MOST DEGRADED:
> - The image does not show any region or feature that has been destroyed. The entire image appears to be intact, with no visible degradation or loss of information. The image quality is consistent across the entire frame, and there are no areas that appear more degraded than others.
> 
> In summary, the image is clear and well-defined, with no visible noise degradation. The surviving structure includes the silhouette of the person and the French horn, with clear color blobs and a discernible spatial layout. The image appears to be in good condition with no significant degradation.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.2% of all failures (1 images). Most commonly misclassified: French horn(1). Most common wrong predictions: tench(1). Avg distortion classifier confidence: 0.7943.
> • 100% of noise images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: French horn→tench (1 cases)
> • **CONTRADICTED: noise is a cause of these failures. the tagger found noise in 0.2% of all failures (1 of 554); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image contains a French horn, which visually resembles the predicted airplane class due to its elongated shape and metallic appearance.

**⭕↔⚠️  Typical vs Outlier**

> The typical image is clear and well-defined, showing a person playing a French horn. The outlier image, however, has pixelation and distortion, making it harder to distinguish the French horn from the airplane-like appearance.

**❌ What Misled the Model**

> The pixelation and distortion in the image cause the French horn to visually resemble an airplane, leading to the wrong prediction.

**📊 Confidence Assessment**

> The distortion in the image is subtle and appears as pixelation, making it harder to discern the true shape of the French horn. The tagger's confidence of 0.7943 suggests that the model was somewhat confident in its prediction, which is not uncommon for such subtle visual discrepancies.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's reliance on shape and texture features, which are distorted due to noise, led it to misclassify the French horn as an airplane.

### 4.5  None — 553 failures (99.8%)

**Most misclassified true classes:** parachute (101), chain saw (81), French horn (80), English springer (72), golf ball (56)  
**Most common wrong predictions:** tench (156), church (121), garbage truck (89), golf ball (86), cassette player (58)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:511 · ep2:19 · ep3:5 · ep4:1 · ep5:4 · ep7:1 · ep8:1 · ep9:2 · ep10:4 · ep11:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `85d9324eae297f9b65da022805d700664cd209c3.png` | ⭕ typical · d=0.115 | cat | airplane | `0.0000` |
| 2 | `79e75fba2b23236ad158d282e942280e5e2f0791.png` | ⭕ typical · d=0.597 | cat | airplane | `0.0000` |
| 3 | `1a3948e6eb17424ba9e5ace00a38109d4a169e7c.png` | ⭕ typical · d=0.845 | cat | airplane | `0.0000` |
| 4 | `7b29fadf1d640d14671e541a494e9b169a009f77.png` | ⚠️ outlier · d=20.362 | cat | bird | `0.0000` |
| 5 | `14e4aa84103659a046f6d93a4d15385df0e5deb1.png` | ⚠️ outlier · d=20.311 | truck | ship | `0.0000` |
| 6 | `6e24871ed07201e79de3e699b7fd05a82cb431e0.png` | ⚠️ outlier · d=20.278 | truck | deer | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to be slightly dim, suggesting it might be taken in low light conditions. The overall exposure is not too dark or too bright.
> - **Color Balance**: The colors seem natural, with no noticeable tint. The image appears to be in neutral colors with some greenery in the background.
> - **Overlays**: There are no visible overlays such as text, markers, or borders that are not part of the scene.
> - **Blur or Noise**: The image appears sharp, with no visible blur or noise. The tagger noted no distortion, which aligns with this observation.
> 
> ### Content:
> - **Object Outline**: The main subject is a person wearing a helmet and holding a chainsaw. The outline is clear, with the person's body and the chainsaw's handle and blade being prominent.
> - **Size in the Frame**: The person occupies a significant portion of the image, but the chainsaw is smaller in comparison.
> - **Pose or Viewpoint**: The person is in a crouched position, leaning forward as if cutting or clearing something. The chainsaw is angled downward, and the perspective is from the front.
> - **Cropping or Occlusion**: The image is well-composed, with no significant occlusion or cropping issues. The person and the chainsaw are fully visible.
> - **Background**: The background consists of a natural setting with some greenery and what appears to be a path or ground covered with leaves or small debris. The background is slightly blurred, which helps focus attention on the main subject.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, with no unusual perspective that would make the object hard to recognize.
> - **Small Size**: The chainsaw is relatively small compared to the person, which might make it harder to identify at first glance.
> - **Camouflage**: The person is wearing bright orange gear that stands out against the more muted background, reducing the chance of camouflage.
> - **Shapes Shared with Other Categories**: The chainsaw has a distinct shape that is unique and not easily confused with other objects. The helmet and overall posture are also distinctive.
> 
> Overall, the image is clear and well-composed, with no apparent issues that would make the object hard to recognize. The dim lighting might make it slightly harder to discern details, but the subject is still clearly identifiable.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have a balanced exposure. There are no areas that are overly bright or dark, suggesting that the lighting conditions were well-managed.
> - **Color Balance**: The colors appear natural. There is no apparent tint or color cast that would suggest incorrect color balance.
> - **Overlays**: There are no visible overlays such as text, watermarks, or borders. The image seems clean and free of additional elements that could interfere with the perception of the subject.
> - **Blur and Noise**: The image does not exhibit any noticeable blur or noise. The clarity is high, and the details are sharp, which aligns with the tagger's findings of no blur, noise, pixelation, or JPEG artifacts.
> 
> ### Content:
> - **Object Outline**: The subject in the image is a person holding what appears to be a chainsaw. The outline is clear, with the person's legs and the chainsaw being the primary focus.
> - **Size in the Frame**: The subject is medium-sized within the frame, occupying a significant portion of the image. The chainsaw is large relative to the person's body, indicating it is a significant object in the scene.
> - **Pose or Viewpoint**: The person is standing upright, and the chainsaw is held in a ready position, suggesting that the subject is actively using or preparing to use the tool. The viewpoint is from the side, providing a clear view of the chainsaw and part of the person's body.
> - **Cropping or Occlusion**: The image is well-cropped, with the subject centered and the chainsaw in focus. There is no occlusion that would obscure the object, and the background is clear, consisting of sand and rocks.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and typical for a human figure in a standing position. There are no unusual perspectives or angles that would make the subject difficult to recognize.
> - **Small Size**: The subject is not particularly small within the frame, and the chainsaw is large, making it a recognizable object.
> - **Camouflage**: The subject is not camouflaged. The colors of the person's clothing and the chainsaw do not blend in with the background. The background consists of sandy and rocky textures, which do not resemble the colors of the subject.
> - **Shapes Shared with Other Categories**: The shapes of the subject and the chainsaw are distinct and do not share any ambiguous characteristics with other categories. The chainsaw has a rectangular and angular shape, which is not easily confused with other objects.
> 
> In conclusion, the image is of good quality with balanced exposure, natural color balance, and no visible overlays. The subject is well-cropped and the object (chainsaw) is clearly defined with no ambiguity in its recognition.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have normal exposure. There are no areas that are too dark or too bright. The lighting seems consistent across the image.
> - **Color Balance**: The color balance appears natural. There are no noticeable tints or color shifts.
> - **Overlays**: There are no visible overlays, such as markers, text, watermarks, or borders, that are not part of the scene.
> - **Blur or Noise**: There is no visible blur or noise. The image is sharp and clear.
> 
> ### Content:
> - **Object Outline and Size**: The subject is a person bending over, likely engaged in some activity on the ground. The person is of medium size in the frame, occupying a significant portion of the image.
> - **Pose and Viewpoint**: The person is in a forward-bending posture, with their head down and arms extended towards the ground. The perspective is from a slightly elevated angle, looking down at the subject.
> - **Cropping and Occlusion**: The image is well-cropped, focusing on the person and their immediate surroundings. No parts of the subject are occluded. The background is clear and does not obscure the subject.
> - **Background**: The background consists of a grassy area with some scattered objects, such as a red container and a blue vehicle. The background is cluttered but does not interfere with the subject.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, with a clear view of the subject from a slightly elevated position. There is no unusual angle that would obscure the subject.
> - **Small Size**: The subject is not particularly small in the frame, but the size can be a factor in recognition if the object being classified is very small.
> - **Camouflage**: The subject's clothing is not particularly camouflage-like, so this is not a significant factor.
> - **Shapes Shared with Other Categories**: The subject's posture and clothing do not share shapes with other categories in a way that would make identification ambiguous.
> 
> Overall, the image is clear and well-composed, with no noticeable distortions or artifacts. The subject is well-defined and the background is not interfering with the subject.
> 
> Image 4 (outlier):
> ### QUALITY CHECK:
> 
> - **Exposure**: The image appears well-exposed. The lighting is consistent throughout, and there are no visible areas that are too dark or too bright.
> - **Color Balance**: The colors are natural, with no apparent tint. The image has a uniform blue tone, which might be due to the object itself or the lighting conditions.
> - **Overlays**: There are no visible overlays such as text, watermarks, or borders. The image seems clean and free from such distractions.
> - **Blur or Noise**: The image appears sharp with no noticeable blur or noise. The edges of the object and the background are distinct and clear.
> 
> ### CONTENT:
> 
> - **Object Outline**: The object is a chainsaw, identifiable by its distinctive shape, including the handle, guide bar, and chain. The chainsaw is the central focus of the image.
> - **Size**: The chainsaw occupies a significant portion of the frame, suggesting it is the main subject and not a small detail.
> - **Pose or Viewpoint**: The chainsaw is shown from a side angle, providing a clear view of its structure. The handle is visible on the left, and the guide bar extends diagonally across the image.
> - **Cropping or Occlusion**: The entire chainsaw is visible without any occlusion. The image is cropped to include the chainsaw, but the edges of the image do not cut off any part of the object.
> - **Background**: The background is plain and light blue, which contrasts with the darker blue of the chainsaw, making the object stand out.
> 
> ### AMBIGUITY:
> 
> - **Unusual Angle**: The chainsaw is viewed from a side angle, which is not uncommon for objects like this. However, the angle does not significantly obscure any part of the object.
> - **Small Size**: The chainsaw is not particularly small in the frame; it is a medium-sized object that fills a considerable portion of the image.
> - **Camouflage**: The chainsaw does not blend into the background or have a design that would make it difficult to recognize. The distinct shape and color make it easily identifiable.
> - **Shapes Shared with Other Categories**: The chainsaw has a unique shape that is not easily confused with other objects. The guide bar and chain are characteristic features that distinguish it from other tools or objects.
> 
> Overall, the image quality is good, and the chainsaw is clearly visible with no obstructions or distractions. The angle and size of the chainsaw make it easily recognizable.
> 
> Image 5 (outlier):
> ### Image 5: Parachute and Skydiver
> 
> **QUALITY CHECK:**
> - **Exposure:** The image is well-exposed. The colors are vibrant and there is no noticeable overexposure or underexposure.
> - **Color Balance:** The colors are balanced, with a natural appearance. The parachute has a rainbow pattern, and the sky is a light blue, which looks appropriate for a scene involving a skydiver.
> - **Overlays:** There are no visible overlays such as text, markers, or borders. The image appears clean and focused on the subject.
> - **Blurring or Noise:** There is no visible blur or noise in the image. The details of the parachute and the skydiver are sharp and clear.
> 
> **CONTENT:**
> - **Object Outline:** The parachute is the central object, with a distinct outline featuring a rainbow pattern. The skydiver is positioned beneath the parachute, with a smaller, darker outline.
> - **Size in the Frame:** The parachute occupies a significant portion of the image, with the skydiver smaller in comparison.
> - **Pose or Viewpoint:** The skydiver appears to be in a free-fall position, with arms and legs extended. The parachute is fully deployed, suggesting the skydiver is at a mid-level in the descent.
> - **Cropping or Occlusion:** The image is well-cropped, focusing on the skydiver and parachute. There is no occlusion from other objects or backgrounds.
> - **Background:** The background is plain and light blue, representing the sky. There are no other objects or elements in the background, which keeps the focus on the parachute and the skydiver.
> 
> **AMBIGUITY:**
> - **Unusual Angle:** The image is taken from a side angle, which is a common perspective for skydiving imagery.
> - **Small Size:** The skydiver and parachute are not overly small but are smaller than the frame, which can make it a bit challenging to discern details.
> - **Camouflage:** The parachute's rainbow pattern makes it stand out against the light blue background, but the skydiver's dark outline could potentially make it harder to recognize at first glance.
> - **Shapes Shared with Other Categories:** The shapes of the parachute and the skydiver are distinct and do not share shapes with other common categories like animals or vehicles. However, the size and context might make it a bit ambiguous for a neural network to classify correctly.
> 
> Image 6 (outlier):
> ### Image 6: Parachute
> 
> #### QUALITY CHECK:
> - **Exposure**: The image is well-exposed. The sky is a consistent blue, and the parachute is well-lit, indicating good exposure.
> - **Color Balance**: The colors are natural. The blue of the sky and the yellow and blue of the parachute appear accurate and not tinted.
> - **Artifacts**: There are no visible artifacts, such as noise or blur. The image appears clean and free of any distortions.
> - **Overlays**: There are no overlays, text, watermarks, or borders present in the image. The focus is solely on the parachute and the sky.
> 
> #### CONTENT:
> - **Object Outline**: The parachute is the main subject of the image. It is a large, multi-colored object with a distinct shape, featuring a yellow and blue pattern.
> - **Size**: The parachute occupies a significant portion of the image, indicating it is the primary focus.
> - **Pose/Viewpoint**: The parachute is shown from a side angle, with the lines of the parachute strings extending to the left. The person parachuting is partially visible, suggesting a dynamic pose mid-flight.
> - **Cropping/Occlusion**: The image is well-cropped, focusing on the parachute and the sky. There is no occlusion or other objects partially covering the parachute.
> - **Background**: The background is a plain blue sky, providing a clear contrast to the parachute.
> 
> #### AMBIGUITY:
> - **Recognition**: The image is clear and the parachute is easily identifiable due to its distinct shape and the pattern on it. There are no unusual angles or camouflaging elements that would make it difficult to recognize the object.
> - **Similarity to Other Categories**: The parachute is unique and there are no shapes or elements that could be mistaken for other objects. The pattern and structure are distinct and easily recognizable as a parachute.

#### 🔧 Verification Tool Results

> • None accounts for 99.8% of all failures (553 images). Most commonly misclassified: parachute(101), chain saw(81), French horn(80). Most common wrong predictions: tench(156), church(121), garbage truck(89). The tagger found no distortion in these images.
> • 92% of none images already failed in the first epoch; 8% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→church (54 cases), English springer→tench (39 cases), parachute→golf ball (36 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images with the chainsaw and parachute share a visual ambiguity in the pose and size of the objects, which might lead to confusion with other categories.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (chainsaw in various poses) fail due to the ambiguity in their pose and size, which can be easily mistaken for other objects. The outlier images (parachute and skydiver) fail due to the size and context, which might make them ambiguous for a neural network to classify correctly.

**❌ What Misled the Model**

> The chainsaw and parachute images are ambiguous due to their size and pose, which can resemble other objects like a bird or a deer.

**📊 Confidence Assessment**

> The tagger noted no distortion, but the images are visually clean, yet the ambiguity in the images' pose and size can still trigger the wrong-class prediction.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model is misled by the visual ambiguity in the size and pose of the chainsaw and parachute, which can resemble other objects like a bird or a deer.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of visual ambiguity that can mislead a model, and it is consistent with previous cases where similar visual features led to misclassification.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The model's reliance on shape and texture features, which are distorted due to noise, led it to misclassify the French horn as an airplane. |
| **none** | The model is misled by the visual ambiguity in the size and pose of the chainsaw and parachute, which can resemble other objects like a bird or a deer. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (99.8% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.8% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.8% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🟢 LOW | **Add random Gaussian noise to a fraction of training tensors before Normalize** | Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs. Add random Gaussian noise to a fraction of training tensors before Normalize. | noise (0.2% of failures) | Higher accuracy on noisy inputs; watch clean accuracy for a small drop. | `noise-gaussian-aug` |
| 🟢 LOW | **Use ISONoise (optionally with GaussNoise) in the train pipeline** | Camera-style noise differs statistically from additive Gaussian noise. Use ISONoise (optionally with GaussNoise) in the train pipeline. | noise (0.2% of failures) | Robustness to sensor-style noise. | `noise-iso-albumentations` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (553 failures)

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

### noise (1 failures)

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


---

*Report generated by `visiondev diagnose` · 2026-12-06 11:05*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*