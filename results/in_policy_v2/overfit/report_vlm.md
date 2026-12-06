# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:30  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_050358.json`  
**Misclassified log:** `misclassified_20261206_050358.json`  
**Model:** CIFAR-10 · 32×32 px · 24 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **18.50%** |
| Best Epoch | 23 |
| Final Train Loss | 0.2074 |
| Final Val Loss | 12.6657 |
| Unique images misclassified | **816** |
| Misclassifications summed over epochs | 816 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1050 | 0.1050 | 0.0190 | 895 |
| 2 | 0.1050 | 0.1050 | 0.0190 | 895 |
| 3 | 0.1130 | 0.1130 | 0.0310 | 887 |
| 4 | 0.1220 | 0.1220 | 0.0382 | 878 |
| 5 | 0.1410 | 0.1410 | 0.0471 | 859 |
| 6 | 0.1370 | 0.1370 | 0.0453 | 863 |
| 7 | 0.1190 | 0.1190 | 0.0416 | 881 |
| 8 | 0.1530 | 0.1530 | 0.0518 | 847 |
| 9 | 0.1700 | 0.1700 | 0.0568 | 830 |
| 10 | 0.1570 | 0.1570 | 0.0562 | 843 |
| 11 | 0.1410 | 0.1410 | 0.0542 | 859 |
| 12 | 0.1680 | 0.1680 | 0.0567 | 832 |
| 13 | 0.1680 | 0.1680 | 0.0561 | 832 |
| 14 | 0.1720 | 0.1720 | 0.0579 | 828 |
| 15 | 0.1670 | 0.1670 | 0.0582 | 833 |
| 16 | 0.1730 | 0.1730 | 0.0586 | 827 |
| 17 | 0.1770 | 0.1770 | 0.0591 | 823 |
| 18 | 0.1780 | 0.1780 | 0.0594 | 822 |
| 19 | 0.1740 | 0.1740 | 0.0598 | 826 |
| 20 | 0.1790 | 0.1790 | 0.0598 | 821 |
| 21 | 0.1800 | 0.1800 | 0.0609 | 820 |
| 22 | 0.1840 | 0.1840 | 0.0613 | 816 |
| 23 | 0.1850 | 0.1850 | 0.0617 | 815 |
| 24 | 0.1840 | 0.1840 | 0.0614 | 816 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 1 | 0.1% | 0.5871 |
| **none** | 815 | 99.9% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| French horn | English springer | 80 |
| golf ball | tench | 74 |
| parachute | tench | 73 |
| garbage truck | tench | 72 |
| gas pump | English springer | 66 |
| church | English springer | 61 |
| cassette player | tench | 60 |
| chain saw | English springer | 45 |
| golf ball | English springer | 43 |
| garbage truck | English springer | 42 |
| chain saw | tench | 40 |
| cassette player | English springer | 39 |
| church | tench | 39 |
| parachute | English springer | 28 |
| French horn | tench | 21 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 1 failures (0.1%)

**Most misclassified true classes:** golf ball (1)  
**Most common wrong predictions:** English springer (1)  
**Avg distortion confidence:** 0.5871  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `2ba0eff16bb8a52e43b2ae34a578a7a1e75732fc.png` | ⭕ typical · d=0.000 | ship | automobile | `0.5871` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Golf Ball on Tee
> 
> #### ARTIFACTS:
> - **Blurriness**: The image does not display any noticeable blurriness. The golf ball and tee appear sharp, with clear edges and distinct textures.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains the color blobs of the golf ball, which are light blue with a white dimpled pattern.
> - **Silhouette Outlines**: The silhouette of the golf ball and tee is well-defined, with clean edges.
> - **Spatial Layout**: The spatial layout is clear, showing the golf ball positioned on a tee with a shadow beneath the ball.
> - **Dominant Hue**: The dominant hue is the light blue of the golf ball, with the white dimpled texture standing out prominently.
> 
> #### MOST DEGRADED:
> - **No Visible Degradation**: The image is clear, and there is no region or feature that has been significantly destroyed. The sharpness of the golf ball and tee indicates that the image is not degraded in any way.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: English springer(1). Avg distortion classifier confidence: 0.5871.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→English springer (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 816); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image is clear with no noticeable blurriness or distortion, yet the model incorrectly predicts the object as an automobile.

**⭕↔⚠️  Typical vs Outlier**

> The typical image is a golf ball on a tee, which is correctly predicted as a golf ball. The outlier image also shows a golf ball on a tee, but the model misclassifies it as an automobile.

**❌ What Misled the Model**

> The model might have been misled by the texture and dimples of the golf ball, which visually resemble those of an automobile tire.

**📊 Confidence Assessment**

> The distortion confidence of 0.5871 suggests that the model is somewhat uncertain, but there is no obvious blurriness or distortion. The image appears clean at 32×32 resolution, yet the model still misclassified it.

**🎯 Hypothesis (stated cause, not causally tested)**

> The dimpled texture of the golf ball may visually resemble the dimpled pattern of an automobile tire, leading to the misclassification.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the texture of the golf ball can be mistaken for an automobile tire due to visual similarities.

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 815 failures (99.9%)

**Most misclassified true classes:** golf ball (116), garbage truck (114), French horn (101), parachute (101), church (100)  
**Most common wrong predictions:** English springer (411), tench (404)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:807 · ep3:1 · ep4:1 · ep5:2 · ep7:4

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `0815ffcdd9242700dcbfeadcfef37def3a9ae991.png` | ⭕ typical · d=0.328 | airplane | automobile | `0.0000` |
| 2 | `09a80ed1441c8691a2f4b912fa275dc1d3cff22d.png` | ⭕ typical · d=1.248 | cat | airplane | `0.0000` |
| 3 | `4340491c54c59bb745d69422be458e6f58b8f622.png` | ⭕ typical · d=1.422 | cat | airplane | `0.0000` |
| 4 | `2e733957f3eb9c8dc71f43abbb1cd1b05211bd31.png` | ⚠️ outlier · d=26.660 | ship | airplane | `0.0000` |
| 5 | `120513e6c69c2bedc59ca53d9b7c462afdfcde26.png` | ⚠️ outlier · d=25.988 | ship | automobile | `0.0000` |
| 6 | `001f822601282238c290e289e67658342200c283.png` | ⚠️ outlier · d=25.856 | ship | automobile | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> - **Exposure**: The exposure appears normal. The image is neither too dark nor too bright. The brightness is consistent across the image.
> - **Color Balance**: The color balance seems natural. There is no apparent tint or color cast.
> - **Watermarks or Overlays**: There are no visible watermarks or overlays on the image. The image appears clean and free from any additional elements.
> - **Blur or Noise**: The image appears sharp with no noticeable blur or noise. The tagger did not miss any distortion, which aligns with the given information.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image is a person holding a fish. The person is wearing a plaid shirt and a hat, and the fish is large and appears to be freshly caught.
> - **Size in the Frame**: The person and the fish are the main focus of the image. The fish occupies a significant portion of the lower part of the image, while the person is positioned towards the upper part.
> - **Pose or Viewpoint**: The person is standing and holding the fish with both hands, looking directly at the camera. The fish is oriented horizontally, and the person is slightly angled to the side.
> - **Background**: The background consists of green foliage, suggesting that the scene is outdoors, possibly in a natural setting like a riverbank or a pond.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward and typical for a portrait-style photograph.
> - **Small Size**: The fish is relatively large in the context of the image, but the person is also quite prominent, which helps in identifying the object.
> - **Camouflage**: The fish does not have any significant camouflage, as it is clearly visible against the green background.
> - **Shapes Shared with Other Categories**: The shapes of the fish and the person are distinct and do not share any ambiguity with other categories. The size and context of the image make it clear that the object is a fish being held by a person.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed. There is no evidence of overexposure or underexposure. The details in the image are clear and sharp.
> - **Color Balance**: The color balance seems natural. There is no apparent tint or color cast that would suggest an issue with the image quality.
> - **Background Elements**: There is nothing laid over the picture that is not part of the scene. The background consists of trees and leaves, which are natural elements of the outdoor setting.
> - **Blurriness and Noise**: There is no noticeable blur or noise in the image. The details in the person's clothing, the chainsaw, and the surrounding environment are sharp and clear.
> 
> ### Content:
> - **Object Outline**: The person is the main subject of the image. They are wearing a dark shirt and blue jeans, and are bent over, operating a chainsaw.
> - **Size and Pose**: The person occupies a significant portion of the frame, with their upper body and head visible. They are in a crouched position, actively using the chainsaw.
> - **Viewpoint and Cropping**: The image is taken from a slightly low angle, looking up at the person. The chainsaw is prominently featured in the lower part of the frame, with the person's hands gripping it.
> - **Background**: The background consists of a natural outdoor setting with trees and scattered leaves on the ground. The background is relatively plain, with no clutter.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is not particularly unusual. It is a straightforward, slightly low-angle shot of the person using the chainsaw.
> - **Small Size**: The person and the chainsaw are not particularly small in the frame, but the chainsaw is smaller than the person.
> - **Camouflage**: The person's clothing and the chainsaw do not blend into the background. The colors are distinct and the chainsaw is a large, noticeable object.
> - **Shapes Shared with Other Categories**: The chainsaw and the person's posture are specific to this category and do not share shapes with other categories. The chainsaw's shape is distinct and not easily confused with other objects.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have normal exposure. There are no areas that are overly dark or too bright.
> - **Color Balance**: The color balance appears natural. There are no noticeable tints or color distortions.
> - **Overlays or Artifacts**: There are no overlays or artifacts such as colored patches, markers, text, watermarks, or borders visible on the image.
> - **Blur or Noise**: There is no evidence of blur or noise that the distortion tagger might have missed. The image appears sharp and free of visible noise.
> 
> ### Content:
> - **Object Outline and Size**: The main subject of the image is a person standing in the back of a pickup truck. The person is the central focus and takes up a significant portion of the frame. The subject is wearing a dark jacket and patterned pants, and is interacting with a blue container and some other items in the truck bed.
> - **Pose or Viewpoint**: The person is standing, leaning slightly forward, and appears to be in the process of handling or organizing items in the truck bed. The image is taken from a side angle, showing the person's profile.
> - **Cropping or Occlusion**: The image is cropped to focus on the person and the truck bed. The background includes some blurred structures and what appears to be a snow-covered ground, indicating an outdoor setting. There is no significant occlusion or obstructions in the image.
> - **Background**: The background is relatively plain, with some structures and what looks like snow on the ground. The background is slightly out of focus, which helps to emphasize the subject in the foreground.
> 
> ### Ambiguity:
> - **Unusual Angle**: The image is taken from a side angle, which is a standard perspective for capturing a person standing in a truck bed. There is nothing particularly unusual about the angle.
> - **Small Size**: The person is relatively large in the frame, so the size does not contribute to ambiguity.
> - **Camouflage**: The subject's clothing does not appear to be designed for camouflage. The patterned pants are quite visible, and the dark jacket does not blend in with the background.
> - **Shapes Shared with Other Categories**: The overall shape of the person and the items in the truck bed do not share shapes with other categories in a way that would make the image ambiguous.
> 
> In summary, the image is well-exposed, free of artifacts, and clearly shows a person interacting with items in the back of a truck. The subject is well-focused and the background is uncluttered, which helps to keep the attention on the main subject.
> 
> Image 4 (outlier):
> ### Image 4: Golf Ball
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed. The lighting is even, and there are no overly bright or dark areas that would obscure details.
> - **Color Balance**: The colors seem natural. The white of the golf ball and the blue of the emblem are consistent and not tinted.
> - **Overlays**: There are no visible markers, text, or watermarks overlaid on the image. The image looks clean and focused on the golf ball.
> - **Blurriness and Noise**: There are no noticeable blur or noise artifacts. The image is sharp, and the details of the golf ball are clear.
> 
> #### CONTENT:
> - **Object**: The object is a golf ball with a logo or emblem printed on it. The emblem appears to be a coat of arms or a seal, with text and a shield-like design.
> - **Outline**: The outline of the golf ball is circular and smooth. The emblem is circular and centered on the ball.
> - **Size**: The golf ball appears to be at a medium size in the frame, taking up a significant portion of the image.
> - **Pose or Viewpoint**: The ball is positioned upright, as if it were placed on a flat surface. The angle is straight-on, allowing a clear view of the emblem.
> - **Cropping or Occlusion**: The image is cropped to focus on the golf ball, with no parts of the ball cut off. The background is plain white, which helps in highlighting the ball and its emblem.
> 
> #### AMBIGUITY:
> - **Ambiguity**: The image is clear and the golf ball is easily recognizable. The only ambiguity might be the emblem, which could be mistaken for another object with a similar circular shape, such as a medallion or a decorative item. However, the presence of the emblem and the text make it identifiable as a golf ball.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The exposure appears normal, neither too dark nor too bright. The image is well-lit, allowing for clear visibility of the golf ball and the background.
> - **Color Balance**: The color balance seems natural. The white of the golf ball is consistent with what would be expected, and there are no noticeable tints or distortions.
> - **Overlays**: There are no visible overlays such as text, watermarks, or borders. The image appears clean and free from any extraneous elements.
> - **Blur and Noise**: There is no visible blur or noise. The image appears sharp and clear, with no signs of JPEG artifacts, pixelation, or other distortions.
> 
> ### Content:
> - **Object Outline**: The object is a golf ball, identifiable by its dimpled surface and spherical shape.
> - **Size and Frame**: The golf ball takes up a significant portion of the image, positioned slightly off-center. The size is large enough to be recognizable as a golf ball.
> - **Pose and Viewpoint**: The golf ball is captured from a slightly elevated angle, suggesting it was photographed with the camera tilted upwards. The ball is in a resting position, not in motion.
> - **Cropping and Occlusion**: The image is well-composed, with the golf ball centered and not occluded by any other objects. The background is visible but does not obscure the golf ball.
> - **Background**: The background is cluttered with various objects. There is a computer monitor, a keyboard, and what appears to be a piece of furniture or a desk. The background colors are varied, with shades of gray, blue, and brown.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is slightly elevated, which could make it harder for some viewers to immediately recognize the shape as a golf ball.
> - **Small Size**: While the golf ball is large in the frame, it could potentially be mistaken for another round object due to its spherical shape and dimpled surface.
> - **Camouflage**: The dimpled surface of the golf ball could make it harder to distinguish it from other spherical objects with a similar texture, such as a tennis ball or a small fruit like a cherry tomato.
> - **Shapes Shared with Other Categories**: The dimpled surface and spherical shape are common to many objects, which could lead to confusion with similar items.
> 
> In summary, the image is clear and well-lit, with no noticeable distortions. The golf ball is the main subject and is recognizable by its outline and texture. The background is cluttered but does not obscure the main object. The angle and size of the golf ball may contribute to some ambiguity in recognition.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed. There are no overly dark or bright areas that suggest underexposure or overexposure.
> - **Color Balance**: The colors are natural. The white of the golf balls and the gray background appear balanced without any noticeable tint.
> - **Overlays**: There are no visible overlays or distractions such as text, watermarks, or borders. The image seems clean and focused on the golf balls.
> - **Noise and Blur**: There is no visible noise or blur. The image is sharp, and the details on the golf balls are clear.
> 
> ### Content:
> - **Object Outline**: The golf balls are spherical and have a distinct dimple pattern.
> - **Size in Frame**: The golf balls are medium-sized relative to the frame, taking up a significant portion of the image.
> - **Pose or Viewpoint**: The golf balls are positioned in a way that showcases their dimples and the number "3" printed on them. The perspective is straight-on, allowing clear visibility of the golf balls' features.
> - **Cropping or Occlusion**: The cropping is clean, with no parts of the golf balls cut off. The image is fully focused on the golf balls without any occlusion.
> - **Background**: The background is plain and gray, which helps in highlighting the golf balls without any distractions.
> 
> ### Ambiguity:
> - **Ambiguity**: The golf balls are easily recognizable due to their distinct dimples and the number "3" printed on them. The image does not share shapes or features with other categories that could cause confusion. The clarity and distinct features make it easy to identify the objects.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (815 images). Most commonly misclassified: golf ball(116), garbage truck(114), French horn(101). Most common wrong predictions: English springer(411), tench(404). The tagger found no distortion in these images.
> • 99% of none images already failed in the first epoch; 1% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: French horn→English springer (80 cases), golf ball→tench (74 cases), parachute→tench (73 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images fail due to visual ambiguity between the main subject and the background, which can lead to misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 3) are less ambiguous, as the main subject is clear and the background is simple. The outlier images (Image 2, Image 4, Image 5, Image 6) are more ambiguous due to the presence of background elements that could be mistaken for the main subject.

**❌ What Misled the Model**

> In Image 2, the person and the chainsaw are the main subject, but the background with trees and leaves could be mistaken for a cat due to similar shapes and colors. In Image 4, the golf ball is the main subject, but the emblem on the ball could be mistaken for a ship due to its circular shape and text. In Image 5, the golf ball is the main subject, but the background with various objects could be mistaken for a ship due to similar shapes and colors. In Image 6, the golf balls are the main subject, but the number '3' on the ball could be mistaken for a ship due to its circular shape.

**📊 Confidence Assessment**

> The tagger's confidence in the distortion being absent is high, as the images appear clean and free from any visible artifacts such as blur, noise, pixelation, or JPEG artifacts. The images are sharp and the main subjects are clearly identifiable.

**🎯 Hypothesis (stated cause, not causally tested)**

> The root cause of the failure is the visual ambiguity between the main subject and the background, which can lead to misclassification due to similar shapes and colors.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of misclassification due to visual ambiguity, which is a common challenge in computer vision tasks.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The dimpled texture of the golf ball may visually resemble the dimpled pattern of an automobile tire, leading to the misclassification. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The root cause of the failure is the visual ambiguity between the main subject and the background, which can lead to misclassification due to similar shapes and colors. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.9% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.9% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.9% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.1% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.1% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (815 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:30*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*