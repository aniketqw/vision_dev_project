# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:12  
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
> - **Blur Degradation**: Not visible. The image appears sharp, with clear edges and distinct features.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The golf ball and tee show distinct color blobs. The ball is white with a pattern, and the tee is brown.
> - **Silhouette Outlines**: The edges of the golf ball and tee are well-defined, indicating that the image is not blurred.
> - **Spatial Layout**: The spatial layout is clear, with the golf ball positioned on the tee and a shadow cast underneath the ball.
> - **Dominant Hue**: The dominant hue is white for the golf ball, brown for the tee, and gray for the shadow.
> 
> #### MOST DEGRADED:
> - **Most Degraded**: Not applicable, as the image does not exhibit any blur degradation. The image is sharp and clear throughout.
> 
> This image does not show any blur degradation. The golf ball, tee, and shadow are all distinct and well-defined, indicating a clear and sharp image.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: English springer(1). Avg distortion classifier confidence: 0.5871.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→English springer (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 816); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Blur Degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical image (Image 1) does not exhibit blur degradation, whereas the outlier image shows a lack of sharpness and detail, which could be due to blur or other distortion. The typical image is sharp, while the outlier image lacks clarity.

**❌ What Misled the Model**

> The golf ball's texture and shadow are visually similar to the features of an automobile, especially in terms of shape and contrast. The model might have been misled by the overall shape and the shadow cast by the ball.

**📊 Confidence Assessment**

> The distortion confidence of 0.5871 suggests that the model was moderately confident in its prediction, indicating that the image may have been subject to a subtle form of degradation, which could have contributed to the misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The subtle blur or degradation in the outlier image caused the model to misidentify the golf ball as an automobile by confusing the ball's shape and shadow with the features of an automobile.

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
| 1 | `5a26951825e638eb91d42ead4959e5aa793e953d.png` | ⭕ typical · d=0.445 | cat | automobile | `0.0000` |
| 2 | `035b875b9927eab70f3083a78f5d8e88d564f3be.png` | ⭕ typical · d=0.456 | cat | airplane | `0.0000` |
| 3 | `5cb72c8f91a0fc9e221ba6d13848726d2c58ebe0.png` | ⭕ typical · d=0.812 | cat | airplane | `0.0000` |
| 4 | `001f822601282238c290e289e67658342200c283.png` | ⚠️ outlier · d=24.603 | ship | automobile | `0.0000` |
| 5 | `2e733957f3eb9c8dc71f43abbb1cd1b05211bd31.png` | ⚠️ outlier · d=24.575 | ship | airplane | `0.0000` |
| 6 | `245bbbfcaefdf28ba5e5d710e1e1f6542c935631.png` | ⚠️ outlier · d=24.256 | ship | automobile | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, low contrast, or odd colors. The image resolution is high enough to discern details, and the colors are natural without any artifacts from JPEG compression.
> 
> #### CONTENT:
> - **Outline:** The person is standing upright, facing the camera. They are holding a chainsaw in their right hand, with their left hand resting on their hip. The chainsaw is positioned at a slight angle, with the blade pointing upwards and to the left.
> - **Size in the frame:** The person and the chainsaw take up a significant portion of the frame, indicating that the subject is not occluded and is fully visible.
> - **Pose or viewpoint:** The person is standing in a natural pose, with their body slightly turned to the left. The chainsaw is held in a ready position, suggesting a moment of pause or preparation.
> - **Cropping or occlusion:** The image is not cropped, and the subject is fully visible without any occlusion. The background and the subject are in focus, and there are no parts of the image that are obscured.
> - **Background:** The background is a wooded area with trees and some stacked wood on the right side. The trees are green, and the wood appears brown. The background is somewhat cluttered with trees and branches, but there are no other objects or people that could be mistaken for the subject.
> 
> #### AMBIGUITY:
> The object (person holding a chainsaw) is not ambiguous in terms of its outline or size in the frame. The chainsaw and the person's stance are clear, and the background does not share any shapes with other categories. The image provides enough detail to identify the subject and the object they are holding.
> 
> Image 2 (typical):
> ### Image 2
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there are no indications of low contrast or unusual color tones.
> 
> #### CONTENT:
> - **Outline**: The image shows a person in the foreground, wearing a red and black plaid shirt and jeans. The person appears to be holding or cutting a Christmas tree.
> - **Size in the frame**: The person is about half the size of the image, indicating they are not the main focus of the image. The tree is also relatively small but takes up a significant portion of the frame.
> - **Pose or viewpoint**: The person is in a crouching or bending position, likely to cut or trim the tree. The viewpoint is slightly elevated, as the person is not fully at eye level with the camera.
> - **Cropping or occlusion**: The image is well-framed to include the person and the tree. There is no occlusion that obscures the main subject.
> - **Background**: The background consists of a wooden fence and some trees. The ground is covered with leaves, suggesting an outdoor setting, possibly in a backyard or garden.
> 
> #### AMBIGUITY:
> The object is not ambiguous due to unusual angles or small size. The person and the tree are clearly visible, and the context of the image (cutting a tree) is easily recognizable. The only potential ambiguity could be related to the person’s attire or the tree itself, but these elements are not unclear or shared with other categories in a way that would cause misclassification. The image is clear enough to identify the subject and the action being performed.
> 
> Image 3 (typical):
> ### Image 3: 
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger has correctly identified that there are no distortions in the image.
> 
> #### CONTENT:
> - **Outline and Size:** The image shows a chainsaw, which is a small object in the frame. The chainsaw is positioned in the lower left corner, with a significant portion of it extending beyond the edge of the image. The chainsaw appears to be in use, as it is pointed towards a tree trunk.
> - **Pose or Viewpoint:** The chainsaw is shown from a slightly angled perspective, with the blade and part of the handle visible. The image captures the chainsaw in action, suggesting it is being used to cut or trim the tree.
> - **Cropping or Occlusion:** The chainsaw is not fully cropped, but there is some occlusion with the tree trunk and some leaves in the foreground. The background consists mainly of tree trunks and branches, with some foliage visible, indicating an outdoor setting.
> - **Background:** The background is primarily natural, consisting of tree trunks, branches, and leaves. The background is somewhat cluttered, with various shades of green and brown, which could make it harder to focus on the chainsaw itself.
> 
> #### AMBIGUITY:
> The chainsaw is identifiable due to its distinct shape and the context of the image. However, the background clutter and the natural setting could potentially make it harder to distinguish the chainsaw from other objects in the scene, such as branches or leaves. The small size of the chainsaw compared to the surrounding environment might also contribute to the ambiguity, as it is not immediately obvious that it is a chainsaw without context.
> 
> Image 4 (outlier):
> ### Image 4: Golf Balls
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible subtle degradation such as blur, low contrast, or odd colors. The image quality is good, and the objects are well-lit and in focus.
> 
> #### CONTENT:
> - **Outline**: The golf balls have a spherical shape with visible dimples and logos. The outline is distinct and clear.
> - **Size in the Frame**: The golf balls are medium-sized, occupying a significant portion of the frame. They are evenly spaced and centered.
> - **Pose or Viewpoint**: The golf balls are positioned at slightly different angles, which gives a sense of depth. The viewpoint is frontal, allowing for a clear view of the logos and dimples.
> - **Cropping or Occlusion**: The image is well-cropped, with no occlusion. The golf balls are fully visible, and the image does not show any part of the golf balls being cut off.
> - **Background**: The background is plain and light gray, which provides a neutral backdrop that does not distract from the golf balls.
> 
> #### AMBIGUITY:
> - The golf balls have a distinct outline and texture, which makes them easy to recognize. However, the logos and dimples on the golf balls could potentially be confused with other similar spherical objects, such as marbles or small toys. The logos are clear but may not be enough to definitively classify the object without further context. The size and shape of the golf balls are standard and not ambiguous in this image.
> 
> Image 5 (outlier):
> ### Quality Check:
> The image appears clean. There is no visible blur, low contrast, or odd colors that the tagger might have missed. The lighting is even, and the colors are consistent, suggesting that the image is of good quality.
> 
> ### Content:
> - **Object Outline**: The object is a spherical golf ball with a printed design on its surface. The design includes text and a logo, which appears to be a seal or emblem. The ball is centered in the frame, with the design facing forward.
> - **Size in Frame**: The golf ball occupies a significant portion of the image, taking up most of the frame. It is not occluded or partially hidden by any other objects.
> - **Pose or Viewpoint**: The golf ball is shown from a slightly elevated angle, with the top of the ball facing the viewer. The viewpoint is straightforward, with no unusual angles or perspectives.
> - **Background**: The background is plain and white, which contrasts with the golf ball and makes it stand out clearly. There are no other objects or distractions in the background.
> 
> ### Ambiguity:
> The golf ball is recognizable due to its spherical shape and the distinct design on its surface. The design includes text and a seal-like emblem, which makes it less ambiguous. However, the small size of the ball and the detailed design could make it harder to recognize if it were part of a larger image with many objects. The design itself is not easily confused with other categories, as it is unique to a golf ball.
> 
> Image 6 (outlier):
> ### Image 6: Golf Balls
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast is good, and the colors are distinct and natural, with no signs of degradation that the tagger might have missed.
> 
> #### CONTENT:
> - **Object Outline and Size:** The image features three golf balls prominently in the foreground. The balls are spherical and have a consistent size relative to each other.
> - **Pose or Viewpoint:** The golf balls are shown from a slightly elevated angle, with the top of the balls visible and the brand logos slightly tilted. The viewpoint is direct, providing a clear view of the objects.
> - **Cropping or Occlusion:** The golf balls are the main focus, and no other objects are obscuring them. The image is well-composed, with the golf balls centered and the branding clearly visible.
> - **Background:** The background is plain and dark, likely a table or a surface with a dark cloth or mat. There are no other elements or distractions in the background.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is standard for product photography, neither too high nor too low, providing a clear view of the golf balls.
> - **Small Size:** The golf balls are relatively small in the frame, which might make them appear less prominent compared to larger objects. However, the image is clear enough to identify the objects.
> - **Camouflage:** The golf balls do not have a camouflage pattern. They have a uniform white surface with a logo, which is typical for golf balls.
> - **Shapes Shared with Other Categories:** The spherical shape is unique to golf balls and does not resemble other common categories such as fruits or sports equipment.
> 
> Overall, the image is clean and well-composed, with the golf balls clearly identifiable despite their small size in the frame.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (815 images). Most commonly misclassified: golf ball(116), garbage truck(114), French horn(101). Most common wrong predictions: English springer(411), tench(404). The tagger found no distortion in these images.
> • 99% of none images already failed in the first epoch; 1% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: French horn→English springer (80 cases), golf ball→tench (74 cases), parachute→tench (73 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Cluttered background

**⭕↔⚠️  Typical vs Outlier**

> The typical images show a person using a chainsaw in a natural outdoor setting, which is visually consistent with the predicted class (cat). The outlier images show golf balls, which are clear and isolated with a plain background, making the visual ambiguity less pronounced.

**❌ What Misled the Model**

> The cluttered background in the typical images creates an ambiguous environment that could lead to misclassification. The presence of trees and branches in the background of the chainsaw images may be mistaken for the cat's natural habitat.

**📊 Confidence Assessment**

> The tagger's confidence is high in the absence of distortions, as the images appear clean and the objects are well-lit and in focus. The background clutter is subtle and may not have been immediately noticeable to the tagger.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies these images due to the visual similarity between the cluttered natural background and the environment typical of a cat's habitat, leading to the false prediction of a cat.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The subtle blur or degradation in the outlier image caused the model to misidentify the golf ball as an automobile by confusing the ball's shape and shadow with the features of an automobile. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model misclassifies these images due to the visual similarity between the cluttered natural background and the environment typical of a cat's habitat, leading to the false prediction of a cat. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.9% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.9% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.9% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.1% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.1% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:12*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*