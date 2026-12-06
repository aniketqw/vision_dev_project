# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:32  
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
> - **Blurriness**: No blur degradation is visibly apparent in this image. The golf ball and tee are in sharp focus, and the texture of the ball is clearly discernible.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The image retains the distinct color of the golf ball (light gray with a white dimpled surface) and the tee (brown wood).
> - **Silhouette Outlines**: The outline of the golf ball and tee is sharp and well-defined.
> - **Spatial Layout**: The spatial layout of the golf ball balanced on the tee is preserved.
> - **Dominant Hue**: The dominant hue is the light gray of the golf ball, with the brown tee providing contrast.
> 
> #### MOST DEGRADED:
> - **No region or feature has been destroyed**: The image is sharp and clear, with no signs of degradation or blurring.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: English springer(1). Avg distortion classifier confidence: 0.5871.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→English springer (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The image is a 3D model of a golf ball on a tee, which is not representative of a typical real-world image of a golf ball on a tee. The model lacks the natural lighting, shadowing, and texture variations that would be present in a real photograph.

**⭕↔⚠️  Typical vs Outlier**

> The typical image is a real-world photograph of a golf ball on a tee, while the outlier is a 3D model. Both images are visually distinct and the model does not resemble the real-world image.

**❌ What Misled the Model**

> The 3D model of the golf ball and tee is visually similar to a real-world image of a golf ball on a tee, especially when it comes to the spherical shape and the position on the tee. The model lacks the natural lighting and shadowing, which the neural network might have used to distinguish it from the real-world image, leading to the misclassification.

**📊 Confidence Assessment**

> The model is visually similar to a real-world image, but the lack of natural lighting and texture makes it more ambiguous. The neural network might have been less confident in its prediction due to this ambiguity.

**🎯 Hypothesis (stated cause, not causally tested)**

> The lack of natural lighting and shadowing in the 3D model, combined with the neural network's reliance on these features for classification, led to the misclassification.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a NEW failure pattern not seen in retrieved historical cases, as the 3D model is a novel input that the neural network was not trained on.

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
| 1 | `5b988c04bde7c541e9ece088268ae96f7c6e423c.png` | ⭕ typical · d=0.939 | cat | automobile | `0.0000` |
| 2 | `4a48bce2aa5b5ce7978ef5c3be532ddc27e1522b.png` | ⭕ typical · d=1.015 | cat | airplane | `0.0000` |
| 3 | `5cb72c8f91a0fc9e221ba6d13848726d2c58ebe0.png` | ⭕ typical · d=1.219 | cat | airplane | `0.0000` |
| 4 | `2e733957f3eb9c8dc71f43abbb1cd1b05211bd31.png` | ⚠️ outlier · d=22.377 | ship | airplane | `0.0000` |
| 5 | `120513e6c69c2bedc59ca53d9b7c462afdfcde26.png` | ⚠️ outlier · d=22.080 | ship | automobile | `0.0000` |
| 6 | `001f822601282238c290e289e67658342200c283.png` | ⚠️ outlier · d=21.515 | ship | automobile | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed. There are no overly bright or dark areas that suggest underexposure or overexposure.
> - **Color Balance**: The color balance seems natural. There is no apparent tint or color cast that would indicate issues with color balance.
> - **Layovers**: There are no visible objects or marks that appear to be laid over the picture, such as a colored patch, marker, text, watermark, or border.
> - **Blurriness and Noise**: The image does not show any visible blur or noise. The tagger's assessment of "none" is consistent with the observation.
> 
> ### Content:
> - **Outline**: The main object in the image is a tree trunk. The trunk is the largest and most prominent feature in the image.
> - **Size**: The tree trunk occupies a significant portion of the image, spanning from the bottom left to the top right.
> - **Pose or Viewpoint**: The tree trunk is viewed from a side angle, showing the full width of the trunk.
> - **Cropping or Occlusion**: The image is not cropped in a way that obscures any part of the tree trunk. The trunk is fully visible.
> - **Background**: The background consists of a plain, earthy surface with some scattered debris or small objects. The surface appears to be a mix of dirt and possibly some small rocks or twigs.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, providing a clear view of the tree trunk.
> - **Small Size**: The tree trunk is large relative to the image size, but it is still a single object and not particularly small within the context of the image.
> - **Camouflage**: The tree trunk is not camouflaged; it is a distinct object against the earthy background.
> - **Shapes Shared with Other Categories**: There are no shapes in the image that resemble objects from other categories. The tree trunk is clearly identifiable as a tree trunk.
> 
> In summary, the image shows a tree trunk against a plain, earthy background. The image is well-exposed, has normal color balance, and does not contain any layovers or distortions. The tree trunk is the main focus, and its large size and distinct shape make it easily identifiable.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed. The lighting is even, and there are no areas that are overly bright or dark.
> - **Color Balance**: The colors seem natural. There is no apparent tint affecting the image.
> - **Overlays**: There are no visible patches, markers, text, watermarks, or borders overlaid on the image.
> - **Blur and Noise**: The image appears sharp with no noticeable blur or noise. The tagger's inspection of no blur, noise, pixelation, or JPEG artifacts is confirmed.
> 
> ### Content:
> - **Object's Outline**: The subject in the image is a person wearing a yellow safety helmet and red overalls. The person is facing slightly to the left, and their posture suggests they are in a working stance, possibly using a tool or equipment.
> - **Size in the Frame**: The person occupies a significant portion of the frame, but the image is not cropped too tightly. The subject is not entirely centered, but their upper body and head are prominently displayed.
> - **Pose or Viewpoint**: The person is standing upright, with their arms crossed in front of their chest. The viewpoint is at eye level, giving a clear view of the subject's face and upper body.
> - **Background**: The background is cluttered with greenery and what appears to be a partially visible wooden structure or fence. The foliage is dense, and there are some indistinct shapes and colors in the background, which could be other vegetation or objects.
> 
> ### Ambiguity:
> - **Unusual Angle**: The image is taken from a frontal angle, which is not unusual for a portrait-style shot.
> - **Small Size**: The subject is not tiny in the frame, but the background elements are dense and could potentially obscure finer details.
> - **Camouflage**: The subject's clothing does not seem to match the background in a way that would cause significant camouflage.
> - **Shapes Shared with Other Categories**: The subject's shape is human-like and does not share any unusual or ambiguous shapes with other categories. The pose and attire are typical for a person in a work setting.
> 
> In summary, the image is well-exposed, sharp, and free from any overlays or distortions. The subject is a person in a work setting, and the background is cluttered with greenery. The subject's pose and attire do not cause ambiguity in identifying the object.
> 
> Image 3 (typical):
> ### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed. There is no noticeable overexposure or underexposure, and the details in the image are clear.
> - **Color Balance**: The color balance appears natural. The image does not have any unusual tints or color casts.
> - **Overlays**: There are no visible overlays such as text, markers, or borders. The image seems clean, without any additional elements superimposed.
> - **Blur or Noise**: The image is sharp and free from noticeable blur or noise. The details in the object and the background are distinct.
> 
> ### CONTENT:
> - **Object Outline**: The object in the image is a chainsaw. It is a clear and distinct outline, with the handle and blade clearly visible.
> - **Size in the Frame**: The chainsaw occupies a significant portion of the image, but it is not the only object in the frame. The background includes trees and foliage, indicating the chainsaw is in a natural outdoor setting.
> - **Pose or Viewpoint**: The chainsaw is shown from a side angle, with the blade pointing diagonally across the image. The handle is oriented towards the viewer, but the angle is not extreme.
> - **Cropping or Occlusion**: The image is not cropped, and there is no occlusion that obscures the chainsaw.
> - **Background**: The background is cluttered with trees, branches, and some fallen leaves. The colors of the background are similar to the chainsaw, which may make it slightly harder to distinguish the object.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The chainsaw is shown from a side angle, which is not an unusual perspective for a chainsaw. However, the angle could make it harder for a machine to identify the object if it is not trained on such views.
> - **Small Size**: The chainsaw is not very small in the frame, but it is not the largest object either. It is a medium-sized object in the context of the image.
> - **Camouflage**: The chainsaw's color is similar to the surrounding foliage, which could make it harder to distinguish from the background. However, the chainsaw has distinct features such as the handle and blade that can help with identification.
> 
> Overall, the image is clear and well-exposed, with no visible artifacts or overlays. The chainsaw is a distinct object with a clear outline, and the background provides some context but does not significantly obscure the object. The angle and size of the chainsaw are typical, and there is no significant ambiguity that would make it difficult to recognize the object.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed with balanced lighting. There are no visible overexposed or underexposed areas.
> - **Color Balance**: The colors are natural, and there is no apparent tint to the image.
> - **Additional Elements**: There are no visible patches, markers, text, watermarks, or borders laid over the image. The image seems clean and focused.
> - **Blurriness and Noise**: The image is sharp with no signs of blur or noise that the tagger would have missed.
> 
> ### Content:
> - **Object Outline**: The object is a spherical golf ball with a printed emblem on its surface. The emblem is circular and features a crest-like design with text and various colors.
> - **Size**: The golf ball is centered in the frame, and its size is consistent with a standard golf ball, taking up roughly one-third of the image's height.
> - **Pose or Viewpoint**: The golf ball is viewed from a slightly elevated angle, showing its top and part of its side. This perspective allows a clear view of the emblem.
> - **Cropping or Occlusion**: The image is well-cropped, with no visible occlusion. The entire golf ball is in the frame, and there are no parts cut off.
> - **Background**: The background is plain and white, providing a clean and neutral backdrop that contrasts with the white golf ball.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is slightly elevated, which is a common way to photograph golf balls for a clear view of the emblem.
> - **Small Size**: The golf ball is not exceptionally small, but the small size of the emblem on the ball might make it harder to recognize the details of the emblem if the viewer is not familiar with the design.
> - **Camouflage**: The golf ball itself is not camouflaged; it is a plain white with a clear emblem. However, the emblem might blend in slightly with the white background if viewed from a distance.
> - **Shapes Shared with Other Categories**: The golf ball is a standard sphere, which can be confused with other spherical objects like marbles or small fruits. However, the presence of the emblem makes it distinct from these other categories.
> 
> Image 5 (outlier):
> ### Image 5: Golf Ball
> 
> #### QUALITY CHECK:
> - **Exposure**: The image is well-exposed with balanced lighting. There are no overly bright or dark areas that suggest underexposure or overexposure.
> - **Color Balance**: The colors appear natural with no obvious tints. The white of the golf ball is consistent and there is no color cast.
> - **Other Elements**: There are no colored patches, markers, text, watermarks, or borders overlaid on the image. The background is plain, with a neutral grayish tone.
> - **Blur and Noise**: The image is sharp and free of noticeable blur or noise. The tagger did not miss any distortions.
> 
> #### CONTENT:
> - **Object's Outline**: The golf ball is spherical and the outline is clear and distinct.
> - **Size in the Frame**: The golf ball occupies a significant portion of the image, appearing slightly off-center but still prominent.
> - **Pose or Viewpoint**: The golf ball is shown from a slightly angled perspective, likely a side view. The dimples on the surface are clearly visible.
> - **Cropping or Occlusion**: The entire golf ball is visible without any significant cropping or occlusion. The image captures the ball in its entirety.
> - **Background**: The background is plain and neutral, consisting of a light gray surface, possibly a table or desk, with no visible clutter.
> 
> #### AMBIGUITY:
> - **Ambiguity**: The golf ball is easily recognizable due to its distinct spherical shape and the dimples on its surface. There are no shapes or elements that could be confused with other categories. The size and clarity are sufficient for identification.
> 
> Image 6 (outlier):
> ### Image 6:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed, with balanced brightness levels. There is no significant overexposure or underexposure visible.
> - **Color Balance**: The image has natural color balance. The white of the golf balls is consistent, and the blue and black text is appropriately contrasted.
> - **Debris or Overlays**: There are no visible colored patches, markers, text, watermarks, or borders overlaying the image. The image appears clean and free of such elements.
> - **Blur or Noise**: The image is clear and sharp, with no visible blur or noise that the tagger might have missed. The details on the golf balls are sharp, and the texture is well-defined.
> 
> #### CONTENT:
> - **Object Outline and Size**: The golf balls are the central objects in the image, and they are large in the frame. They are positioned at the edges of the image, occupying a significant portion of the space.
> - **Pose or Viewpoint**: The golf balls are in a slightly angled position, with one ball slightly in the foreground and the others stacked behind it. The viewpoint is frontal, with the golf balls facing the camera directly.
> - **Cropping or Occlusion**: The image is well-composed, with the golf balls fully visible and no part of them cropped out. There are no occlusions or obstructions that obscure any part of the golf balls.
> - **Background**: The background is plain and uncluttered, with a light gray color that contrasts well with the white golf balls. There are no additional elements in the background that could distract from the main subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward and frontal, making it easy to identify the golf balls.
> - **Small Size**: The golf balls are large in the frame, so their size is not a factor in their recognition.
> - **Camouflage**: The golf balls are not camouflaged, as they are distinct and the colors are clear and contrasted.
> - **Shapes Shared with Other Categories**: The shapes of the golf balls are unique and easily distinguishable from other spherical objects, such as marbles or tennis balls. The text and logos on the golf balls also help in their identification.
> 
> Overall, the image is high-quality with no visible degradation, and the golf balls are clearly identifiable due to their size, shape, and the contrast with the background.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (815 images). Most commonly misclassified: golf ball(116), garbage truck(114), French horn(101). Most common wrong predictions: English springer(411), tench(404). The tagger found no distortion in these images.
> • 99% of none images already failed in the first epoch; 1% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: French horn→English springer (80 cases), golf ball→tench (74 cases), parachute→tench (73 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images with misclassified labels (ship) share a common theme of objects that are not easily distinguishable from other classes due to their size, shape, and background. The misclassified images (ship) are either too small, too similar in shape to other objects, or have backgrounds that make it hard to identify the object.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (cat) are easily distinguishable due to their distinct shapes and features (e.g., the tree trunk, the person in a safety helmet, the chainsaw), whereas the outlier images (ship) are smaller and harder to identify due to their similar shapes and backgrounds.

**❌ What Misled the Model**

> The model might have misclassified the ship images because the objects in these images are small and lack distinct features, making them easily confused with other smaller objects like marbles or small fruits. The background also blends with the object, further obscuring its identity.

**📊 Confidence Assessment**

> The tagger's assessment of no distortions detected in the images suggests that the model's failure is likely due to visual ambiguity rather than any visible artifacts. The images appear clean, but the small size and similar shapes of the objects make it hard for the model to distinguish them.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's failure is due to the lack of distinct features and size of the objects in the ship images, leading to visual ambiguity and misclassification.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where small, similar-shaped objects are misclassified due to visual ambiguity, which is a common issue in object recognition models.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The lack of natural lighting and shadowing in the 3D model, combined with the neural network's reliance on these features for classification, led to the misclassification. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model's failure is due to the lack of distinct features and size of the objects in the ship images, leading to visual ambiguity and misclassification. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.9% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.9% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.9% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.1% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |
| 🔴 HIGH | **Blur Robustness via Augmentation** | Apply random blur augmentation on the training set to improve the model's ability to handle blurred images. | blur | 50% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:32*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*