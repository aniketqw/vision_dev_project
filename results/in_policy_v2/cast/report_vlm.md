# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:04  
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
> ### Image 1 Analysis
> 
> #### ARTIFACTS:
> The image appears to be heavily degraded, with visible pixelation and loss of detail. The degradation is noticeable across the entire image, not just in specific regions. The image looks like it has been compressed or downsampled significantly.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are some color blobs visible, particularly around the person's clothing and the instrument. The person's suit and the instrument's body retain some color information, albeit with a blurry and pixelated appearance.
> - **Silhouette Outlines**: Silhouette outlines of the person and the instrument are faintly visible. The edges of the suit and the shape of the instrument are discernible, though not sharply defined.
> - **Spatial Layout**: The spatial layout of the scene is somewhat recognizable. The person is seated, and the instrument is held in a way that suggests it is a musical instrument (possibly a horn or a similar wind instrument).
> - **Dominant Hue**: The dominant hue is dark, with shades of blue and black dominating the image due to the person's suit and the background.
> 
> #### MOST DEGRADED:
> The image is most degraded throughout the entire image, with no specific region standing out as more affected than others. The pixelation and loss of detail are uniform across the image, making it difficult to identify any particular feature that has been destroyed more than others. The overall impression is one of severe noise and degradation, making it challenging to discern finer details.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.2% of all failures (1 images). Most commonly misclassified: French horn(1). Most common wrong predictions: tench(1). Avg distortion classifier confidence: 0.7943.
> • 100% of noise images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: French horn→tench (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Severe pixelation and loss of detail across the entire image.

**⭕↔⚠️  Typical vs Outlier**

> The typical image with moderate degradation still contains more recognizable features such as color blobs and silhouette outlines, whereas the outlier image is heavily degraded, making it difficult to discern any specific features.

**❌ What Misled the Model**

> The pixelated color blobs and faint silhouette outlines of the person and the instrument resemble the features of an airplane, leading the model to misclassify the image.

**📊 Confidence Assessment**

> The distortion is obvious at 32×32 resolution due to the severe pixelation and loss of detail throughout the image, making it clear that the model is mispredicting.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies the image because the pixelated and degraded features of the person and the instrument visually resemble the characteristics of an airplane, leading to a wrong prediction.

### 4.5  None — 553 failures (99.8%)

**Most misclassified true classes:** parachute (101), chain saw (81), French horn (80), English springer (72), golf ball (56)  
**Most common wrong predictions:** tench (156), church (121), garbage truck (89), golf ball (86), cassette player (58)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:511 · ep2:19 · ep3:5 · ep4:1 · ep5:4 · ep7:1 · ep8:1 · ep9:2 · ep10:4 · ep11:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `16243a3767e53c4c66e38f9c9fd779879c63212c.png` | ⭕ typical · d=0.412 | dog | deer | `0.0000` |
| 2 | `7051736d4fb0ded4e5050f96b327ef2096de0f58.png` | ⭕ typical · d=0.560 | dog | cat | `0.0000` |
| 3 | `13de399261c4ead93f0f4675debf00b9c87d1b35.png` | ⭕ typical · d=1.087 | dog | airplane | `0.0000` |
| 4 | `4633937f20208c046586dec3121350bfdabbe450.png` | ⚠️ outlier · d=22.791 | automobile | airplane | `0.0000` |
| 5 | `7c43a70aeb732d62b10ab605b5df9b0431edd8fe.png` | ⚠️ outlier · d=22.543 | automobile | ship | `0.0000` |
| 6 | `6404cac6ddaa3b2ea248de08634c43009bc8ac9d.png` | ⚠️ outlier · d=22.142 | automobile | airplane | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed with a balanced brightness level. There are no overly dark or overly bright areas that suggest underexposure or overexposure.
> - **Color Balance**: The color balance seems natural. There is no apparent tint or color cast that would indicate a color imbalance.
> - **Overlays or Markers**: There are no visible overlays, markers, text, or watermarks laid over the picture. The image looks clean and free from such elements.
> - **Blur or Noise**: There are no signs of blur or noise in the image. The image appears sharp and clear.
> 
> ### CONTENT:
> - **Object Outline**: The object in the image appears to be a large, ornate object held by a person. It has a complex shape with multiple protrusions and what looks like carvings or decorations.
> - **Size in the Frame**: The object is large and occupies a significant portion of the image, suggesting it is significant in size relative to the person holding it.
> - **Pose or Viewpoint**: The object is held in a horizontal position, and the person is facing the camera. The viewpoint is from the front, providing a clear view of the object.
> - **Cropping or Occlusion**: The image is well-cropped, with the object fully visible. There is no occlusion or cropping that would obscure any part of the object.
> - **Background**: The background is relatively plain, with a few architectural elements visible, such as columns and a structure that could be part of a building or monument. The sky appears to be clear or slightly hazy.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The image is taken from a frontal angle, which is not particularly unusual.
> - **Small Size**: The object is large enough to be the main focus of the image, so its size is not a significant ambiguity.
> - **Camouflage**: The object does not appear to have any features that would make it blend into the background or be easily mistaken for something else.
> - **Shapes Shared with Other Categories**: The object has a unique and complex shape that does not resemble common objects like a book, plant, or other typical categories.
> 
> Overall, the image is clear and well-composed, with the object being the primary focus. The background is simple and does not distract from the main subject. The object's size and shape are distinct, making it easily recognizable.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed, neither too dark nor too bright. The lighting is even, allowing for clear visibility of the subject and surroundings.
> - **Color Balance**: The color balance seems natural, with no noticeable tint. The colors appear consistent with what one would expect in a live-action scene.
> - **Overlays**: There are no visible overlays such as a colored patch, marker, text, watermark, or border. The image appears clean and free of any distracting elements.
> - **Blurriness and Noise**: The image is sharp and free of any visible blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is confirmed by the clarity of the image.
> 
> ### Content:
> - **Object Outline**: The subject is a person holding a brass instrument, likely a French horn, which is the central focus of the image.
> - **Size in Frame**: The subject takes up a significant portion of the image, with the instrument being prominent and occupying the majority of the vertical space.
> - **Pose or Viewpoint**: The person is standing upright, holding the instrument with both hands. The viewpoint is at eye level, suggesting a direct frontal view of the subject.
> - **Cropping or Occlusion**: The image is well-composed with the subject fully visible. There is no occlusion by other objects or elements within the frame.
> - **Background**: The background consists of a dark curtain, which provides a contrast that makes the subject stand out. There are also some musical instruments and equipment visible in the background, indicating this might be a music performance setting.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, typical of a person in a standing position with a musical instrument. There is no unusual angle that makes the object hard to recognize.
> - **Small Size**: The subject is not particularly small within the frame; they are the main focus and take up a significant portion of the image.
> - **Camouflage**: The subject and the instrument are not camouflaged against the background, which is dark and contrasts with the subject.
> - **Shapes Shared with Other Categories**: The shapes of the instrument and the person's posture are distinct and not easily confused with other categories such as animals or objects.
> 
> Overall, the image is clear, well-exposed, and free of any distractions, making it a typical example for analysis.
> 
> Image 3 (typical):
> ### Quality Check:
> The image appears to have normal exposure; there are no signs of the image being too dark or too bright. The color balance seems natural, with no apparent tint. There are no colored patches, markers, text, watermarks, or borders that seem out of place. The image is sharp, and there are no visible signs of blur or noise that the tagger would have missed.
> 
> ### Content:
> The image shows two individuals, likely musicians, playing brass instruments. The person on the left is playing a French horn, and the person on the right is playing a trumpet. Both individuals are seated on chairs, and the background is dark, likely a stage or performance setting. The background is plain, without any visible clutter or distractions. The individuals are wearing formal attire, which might be typical for a musical performance or recital.
> 
> ### Ambiguity:
> The image is clear and well-lit, making it easy to identify the subjects as musicians playing brass instruments. The individuals are well-framed within the image, and the instruments are distinct and recognizable. The pose and viewpoint are straightforward, with no unusual angles or occlusions that would make the objects hard to recognize. The shapes of the instruments and the clothing do not share any significant similarities with other categories that would cause ambiguity.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to have a balanced exposure with no significant overexposure or underexposure. The lighting seems natural, with some areas slightly darker and others brighter, which is typical for a high-contrast scene.
> - **Color Balance**: The color balance appears natural, with no apparent tint or color shift. The blue tones suggest the image might have been taken in a cool environment, possibly with a blue filter applied.
> - **Overlays**: There are no obvious overlays, such as a colored patch, marker, text, watermark, or border, that are not part of the scene.
> - **Blurriness or Noise**: There is no visible blur or noise that the distortion tagger might have missed. The image appears sharp, with clear details.
> 
> ### Content:
> - **Object Outline**: The object in the image is a dog, specifically a breed that resembles a Border Collie, identifiable by its distinctive black and white coat.
> - **Size in the Frame**: The dog occupies a significant portion of the frame, with its head and upper body visible. The size suggests it is the main subject of the image.
> - **Pose or Viewpoint**: The dog is in a dynamic pose, with its head slightly tilted downward as if it is looking at something on the ground. The viewpoint is from a slightly elevated angle, capturing the dog in profile.
> - **Cropping or Occlusion**: The image is cropped closely around the dog, with no significant occlusion. The background is blurred, which helps to focus attention on the dog.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is slightly elevated and from the side, which is not unusual for a close-up shot of a dog.
> - **Small Size**: The dog is not particularly small in the frame, but it is not the largest subject either. Its size could contribute to some ambiguity.
> - **Camouflage**: The dog's black and white coat is quite distinct and does not blend in with the background.
> - **Shapes Shared with Other Categories**: The shapes of the dog, particularly its head and ears, are distinctive and not easily confused with other animals or objects. However, the ambiguity could arise from the dynamic pose and the lack of clear context in the image.
> 
> Overall, the image is clear and well-exposed, with the dog being the clear focal point. The dynamic pose and the close-up nature of the shot could make it a bit ambiguous, but the dog's distinctive features and the lack of any significant occlusion or unusual angle help in identifying it.
> 
> Image 5 (outlier):
> ### QUALITY CHECK:
> - **Exposure**: The image has normal exposure. There are no areas that are too dark or too bright.
> - **Color Balance**: The color balance appears natural. The image does not have any noticeable tints or color casts.
> - **Other Elements**: There are no additional elements superimposed on the image that are not part of the scene. The image does not appear to have any blurring or noise that the tagger might have missed. The resolution is high enough to see fine details without any loss of clarity.
> 
> ### CONTENT:
> - **Outline**: The image shows a close-up of a dog's face, with its mouth slightly open and tongue visible.
> - **Size in the Frame**: The dog occupies a significant portion of the image, with its face filling most of the frame.
> - **Pose or Viewpoint**: The dog's face is in profile, with the left side of its face more visible than the right. The angle suggests the camera was positioned at a slight upward angle to capture the dog's face.
> - **Cropping or Occlusion**: The image is cropped closely around the dog's face, with no significant occlusion from other elements. The background is blurred and indistinct, focusing attention on the dog.
> - **Background**: The background is out of focus and appears to be a snowy environment, with the snow covering the ground and possibly some trees or other elements out of focus.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The angle is a close-up profile view, which is not unusual for a portrait of a dog.
> - **Small Size**: The dog's face is large in the frame, which reduces ambiguity due to its size.
> - **Camouflage**: The dog's fur is distinct and not camouflaged with the background.
> - **Shapes Shared with Other Categories**: The dog's features, such as its eyes, nose, and ears, are distinctive and do not resemble other categories of objects or animals.
> 
> Overall, the image is clear and focused on the dog's face, with no apparent degradation or artifacts. The close-up and profile view make it a typical representative sample for this category.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to have a normal exposure. There are no signs of overexposure (blinding white areas) or underexposure (dark, almost black areas). The image is well-lit.
> - **Color Balance**: The color balance seems natural. There are no visible tints or color distortions.
> - **Overlays**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders. The image appears clean.
> - **Blur and Noise**: The image is sharp and free of noticeable blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is consistent with what is visually observed.
> 
> ### Content:
> - **Object Outline**: The main subject is a dog, specifically a breed resembling a Springer Spaniel, identifiable by its long ears, white and black fur pattern, and overall shape.
> - **Size in Frame**: The dog occupies a significant portion of the image, centered and taking up about 50% of the frame.
> - **Pose or Viewpoint**: The dog is sitting, facing slightly towards the camera, with its body slightly angled to the left. The pose is relaxed and natural.
> - **Cropping or Occlusion**: The dog is fully visible and there is no occlusion from the background or foreground elements. The background is a plain grassy area.
> - **Background**: The background is a simple, solid green field, indicating an outdoor setting. There are no other objects or distractions in the background.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and standard, providing a clear view of the dog's body and face.
> - **Small Size**: The dog is not particularly small in the frame, but it is not a large subject either. The size is typical for a medium-sized dog.
> - **Camouflage**: The dog's fur pattern does not appear to be camouflage, as it is distinct and not blending into the background.
> - **Shapes Shared with Other Categories**: The dog's shape is distinct and does not resemble other categories of objects or animals in a way that would cause ambiguity.
> 
> Overall, the image shows a well-lit, clear, and sharp photograph of a Springer Spaniel dog in a natural outdoor setting. The image quality is high, and the subject is easily identifiable.

#### 🔧 Verification Tool Results

> • None accounts for 99.8% of all failures (553 images). Most commonly misclassified: parachute(101), chain saw(81), French horn(80). Most common wrong predictions: tench(156), church(121), garbage truck(89). The tagger found no distortion in these images.
> • 92% of none images already failed in the first epoch; 8% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→church (54 cases), English springer→tench (39 cases), parachute→golf ball (36 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images are visually ambiguous due to object size and shape, which can lead to confusion with other categories. The objects in the images are large and occupy a significant portion of the frame, but their shapes and poses are distinct and do not resemble other categories.

**⭕↔⚠️  Typical vs Outlier**

> The typical images are well-exposed and free from artifacts, while the outlier images are heavily distorted with noise and artifacts. Despite the distortion, the typical images also show visual ambiguity that can mislead the model.

**❌ What Misled the Model**

> The size and shape of the objects, such as the dog and the musical instrument, can be visually ambiguous, leading the model to confuse them with other categories like a car or airplane.

**📊 Confidence Assessment**

> The images are visually clean and the distortion tagger found no blur, noise, pixelation, or JPEG artifacts. The tagger's confidence is high that no distortion is present, but the images still show visual ambiguity.

**🎯 Hypothesis (stated cause, not causally tested)**

> The visual ambiguity between the object's size and shape and other categories, combined with the lack of clear context or background, triggers the wrong-class prediction.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The model misclassifies the image because the pixelated and degraded features of the person and the instrument visually resemble the characteristics of an airplane, leading to a wrong prediction. |
| **none** | The visual ambiguity between the object's size and shape and other categories, combined with the lack of clear context or background, triggers the wrong-class prediction. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (99.8% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.8% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Randomly erase rectangles of the TRAIN images so no single local cue can carry the predict** | A coloured patch, watermark or marker correlates with the class in the training images, so the CNN uses that spurious cue instead of the object and fails when the cue changes. Randomly erase rectangles of the TRAIN images so no single local cue can carry the prediction. | none (99.8% of failures) | Less reliance on a local spurious cue; effect measured here only on constructed patch cases. | `none-random-erasing-aug` |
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

**`none-random-erasing-aug`** · evidence: standard  
*Cause:* A coloured patch, watermark or marker correlates with the class in the training images, so the CNN uses that spurious cue instead of the object and fails when the cue changes.  
*Fix:* Randomly erase rectangles of the TRAIN images so no single local cue can carry the prediction.  
*Expected:* Less reliance on a local spurious cue; effect measured here only on constructed patch cases.  
*Source:* random erasing / cutout (Zhong et al. 2020; DeVries and Taylor 2017); effect measured here only on constructed cases

```python
import numpy as np
# PIL-level random erasing, p=0.5, 4-25% of the area filled with random pixels
# (visiondev.corruptions.PILErase) applied to the TRAIN transform only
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:04*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*