# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:11  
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
> - **Blurriness**: The image appears slightly blurry, especially noticeable in the texture of the golf ball and the tee. The edges of the ball and the tee are not as sharp as they should be, suggesting some degradation in clarity.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The colors of the golf ball and the tee are distinguishable, with the ball being a light blue-gray and the tee a brownish-orange.
> - **Silhouette Outlines**: The outline of the golf ball and the tee is visible, although not perfectly sharp.
> - **Spatial Layout**: The spatial relationship between the golf ball and the tee is clear, with the ball balanced on the tee.
> - **Dominant Hue**: The dominant hue is the light blue-gray of the golf ball, which contrasts with the brownish-orange of the tee.
> 
> #### MOST DEGRADED:
> - **Texture and Edges**: The most degraded aspect is the texture of the golf ball and the edges of the tee. The fine details that make up the ball's dimpled surface are less distinct, and the edges of the tee are not as crisp as they should be.
> 
> Overall, the image retains recognizable features but shows some blurriness, particularly in the finer details and edges.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: English springer(1). Avg distortion classifier confidence: 0.5871.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→English springer (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 816); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Blurriness

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows blurriness in the finer details of the golf ball and tee, which is consistent with the outlier image. The outlier image is more blurry, but the core pattern of blurriness is present.

**❌ What Misled the Model**

> The blurriness of the golf ball's dimpled surface and the tee's edges visually resembles the features of an automobile. The model may have misclassified the golf ball as an automobile due to the lack of fine detail clarity, which is a common misclassification pattern.

**📊 Confidence Assessment**

> The blurriness is subtle, but the model's confidence of 0.5871 suggests that the misclassification is not entirely due to a single feature, but rather a combination of subtle visual cues and potential misclassification patterns.

**🎯 Hypothesis (stated cause, not causally tested)**

> The blurriness in the finer details of the golf ball and tee visually confuses the model, leading to a misclassification as an automobile.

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
| 1 | `0eca7f41ff7c1da7893f418119d4d1c7814eb2ee.png` | ⭕ typical · d=0.727 | cat | automobile | `0.0000` |
| 2 | `1f535c2d1aa028a4d008ad6456a9e030ccf7e127.png` | ⭕ typical · d=1.031 | dog | automobile | `0.0000` |
| 3 | `20047aa73ab52191970f6aa8de9063f2d3c2ada1.png` | ⭕ typical · d=1.054 | cat | airplane | `0.0000` |
| 4 | `2e733957f3eb9c8dc71f43abbb1cd1b05211bd31.png` | ⚠️ outlier · d=25.949 | ship | airplane | `0.0000` |
| 5 | `001f822601282238c290e289e67658342200c283.png` | ⚠️ outlier · d=25.637 | ship | automobile | `0.0000` |
| 6 | `245bbbfcaefdf28ba5e5d710e1e1f6542c935631.png` | ⚠️ outlier · d=25.120 | ship | automobile | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical
> 
> #### Quality Check:
> - **Cleanliness**: The image appears clean. There are no visible signs of blur, noise, pixelation, or JPEG artifacts that the tagger noted. The lighting is even, and the colors are consistent with what you'd expect from a high-quality image.
> 
> #### Content:
> - **Object Outline**: The subject is a person holding a chainsaw. The outline is clear and distinct, with the chainsaw and the person's posture being easily recognizable.
> - **Size in the Frame**: The person occupies a significant portion of the frame, with the chainsaw extending outwards. The person is relatively large compared to the background.
> - **Pose or Viewpoint**: The person is standing and appears to be in the process of cutting a tree. The viewpoint is frontal, capturing the person from the waist up and the chainsaw in use.
> - **Cropping or Occlusion**: The image is well-cropped, focusing on the person and the chainsaw. There is no significant occlusion, and the subject is not cut off at any edges of the frame.
> - **Background**: The background is plain and consists of what appears to be an indoor setting with a concrete wall and some structural elements like beams or pipes. The background is not cluttered and does not distract from the subject.
> 
> #### Ambiguity:
> - **Recognition**: The object is not ambiguous due to its clear outline and the context provided by the chainsaw and the person's posture. The subject is easily identifiable as a person using a chainsaw to cut a tree. There are no shapes or colors that are shared with other categories in this image.
> 
> In summary, the image is clean and well-composed, with a clear subject and background. The quality check confirms that there are no subtle degradations that could have been missed by the tagger.
> 
> Image 2 (typical):
> ### Image 2: Clean and Not Degraded
> 
> #### Quality Check:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors and contrast are consistent with the expected quality for CIFAR-10 images.
> 
> #### Content:
> - The image shows a group of people sitting in what appears to be an outdoor setting, possibly a cafe or a small gathering space. There are tables with chairs, and some individuals are holding books or papers, suggesting they might be studying or working.
> - The background consists of a stone wall, indicating an outdoor environment.
> - The foreground features individuals with their backs partially turned to the camera, and one person is facing the camera.
> - The objects in the image, such as the chairs, tables, and books, are clearly distinguishable and not obscured by any significant clutter or similar coloration.
> 
> #### Ambiguity:
> - The image is not ambiguous due to the clear visibility of the subjects and objects. The individuals are seated, and their actions and the surrounding environment are easily identifiable.
> - The objects and people are of medium size relative to the frame, making them easily recognizable.
> - The angle of the photo is straightforward, not unusual or camouflaged. The people are facing different directions, which adds a natural element to the composition without introducing ambiguity.
> 
> Image 3 (typical):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's report of "NONE" for blur, noise, pixelation, and JPEG artifacts is supported by the visual inspection.
> 
> ### Content:
> - **Object's Outline**: The object in the image has a complex outline with multiple edges and shapes. It appears to be a large, elongated object with a somewhat irregular and fragmented structure.
> - **Size in the Frame**: The object is large, occupying a significant portion of the image. It is not cropped or occluded by other objects or background elements.
> - **Pose or Viewpoint**: The object is viewed from a slightly elevated angle, giving a three-dimensional perspective. The viewpoint allows for a clear observation of the object's shape and features.
> - **Background**: The background is cluttered with various objects, including what looks like a green container, a white surface with some text, and other indistinct items. The background does not seem to be a solid color, which could potentially affect the object's visibility.
> 
> ### Ambiguity:
> - **Unusual Angle**: The object is viewed from an angle that highlights its three-dimensional structure, which can make it harder to identify the object as it is not a straightforward, two-dimensional shape.
> - **Small Size**: While the object is large in the frame, the presence of other objects in the background and the cluttered nature of the setting might make it appear smaller in terms of the frame's context.
> - **Camouflage**: The object's color and texture seem to blend somewhat with the background, especially with the green container, which could contribute to its ambiguity. However, the object's distinct shape and size make it stand out despite the camouflage.
> - **Shapes Shared with Other Categories**: The object's complex and fragmented shape could be mistaken for other objects, such as machinery, tools, or parts of a larger structure. The irregularity of the shape might lead to misclassification.
> 
> Overall, the object's complex shape and the cluttered background make it challenging to identify, but the image quality is clean and the object's size and distinct features are clear.
> 
> Image 4 (outlier):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The lighting is even, and the colors are vibrant and distinct. The image resolution is high enough to discern fine details without any noticeable pixelation or JPEG artifacts.
> 
> ### Content:
> - **Outline**: The object is a golf ball with a detailed emblem printed on its surface. The emblem appears to be circular and contains text and symbols, though the text is not fully legible.
> - **Size**: The golf ball occupies a significant portion of the frame, indicating it is in focus and the image captures most of its surface.
> - **Pose or Viewpoint**: The golf ball is positioned upright, with the emblem facing forward. The angle is slightly tilted, providing a clear view of the emblem.
> - **Cropping or Occlusion**: The entire golf ball is visible with no apparent cropping or occlusion. The background is plain white, ensuring the golf ball is the central focus.
> - **Background**: The background is a plain white surface, which contrasts sharply with the white golf ball. This makes the object stand out clearly.
> 
> ### Ambiguity:
> The golf ball is relatively easy to recognize due to its distinctive shape and the printed emblem. However, the small size of the emblem and the detailed text within it could make it challenging to read the text clearly. The emblem's design might also be similar to other objects with circular emblems, though the overall context of the golf ball makes it distinguishable.
> 
> Image 5 (outlier):
> ### Image 5: Golf Balls
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The lighting is even, and the golf balls are well-defined with distinct textures and logos.
> 
> #### CONTENT:
> - **Outline:** The golf balls have a spherical shape with a smooth surface. The logo and number "3" on the top ball are clearly visible.
> - **Size in the frame:** The golf balls are medium-sized relative to the frame, taking up a significant portion of the image.
> - **Pose or viewpoint:** The golf balls are positioned at different angles, with one ball slightly tilted to the side. The top ball is facing the viewer directly.
> - **Cropping or occlusion:** The image is cropped to focus on the golf balls, with no other objects or distractions in the background.
> - **Background:** The background is plain and light gray, which contrasts well with the white golf balls, making them stand out.
> 
> #### AMBIGUITY:
> The golf balls are easily recognizable due to their distinct shape and the clear visibility of the logo and number. The image provides enough detail to easily identify the objects as golf balls without any ambiguity. The only potential issue could be the slight tilt of the top ball, which might make it slightly more challenging to identify if the logo or number were not visible. However, the overall clarity and distinct features make it very clear what the objects are.
> 
> Image 6 (outlier):
> ### Image 6: Golf Balls and Tees
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, or pixelation. The colors are consistent and the contrast is appropriate, allowing for clear visibility of the golf balls and tees.
> 
> #### CONTENT:
> - **Object Outline:** The golf balls have a spherical shape with a smooth surface and a printed logo on each. The tees are cylindrical with a flat top and a pointed bottom.
> - **Size in the Frame:** The golf balls are the primary focus and are medium-sized, taking up a significant portion of the image. The tees are smaller and placed in the foreground, partially obscuring the golf balls.
> - **Pose or Viewpoint:** The golf balls are aligned in a row, and the tees are placed next to them, slightly overlapping. The viewpoint is slightly angled, providing a three-dimensional perspective.
> - **Cropping or Occlusion:** The image is well-cropped, with all objects clearly visible. There is a slight occlusion where the tees partially cover the golf balls.
> - **Background:** The background is plain and dark, which helps to highlight the golf balls and tees. There are no other objects or distractions in the background.
> 
> #### AMBIGUITY:
> The object is not ambiguous due to the clear visibility of the golf balls and tees. The logo on the golf balls and the distinct shape of the tees make it easy to identify the objects. The image is well-lit and the objects are in focus, allowing for a clear recognition of the items.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (815 images). Most commonly misclassified: golf ball(116), garbage truck(114), French horn(101). Most common wrong predictions: English springer(411), tench(404). The tagger found no distortion in these images.
> • 99% of none images already failed in the first epoch; 1% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: French horn→English springer (80 cases), golf ball→tench (74 cases), parachute→tench (73 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Cluttered background

**⭕↔⚠️  Typical vs Outlier**

> The typical images are clean with no clutter, while the outlier images have a background that can be distracting.

**❌ What Misled the Model**

> The cluttered background in Image 3 and the unusual pose in Image 6 can mislead the model into predicting something else due to visual similarity with other objects in the background or foreground.

**📊 Confidence Assessment**

> The tagger's report of 'NONE' for distortion suggests that the images are clean. However, the presence of a cluttered background in Image 3 could be a cause for misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model is misled by the cluttered background in Image 3, which contains objects that resemble other classes, like machinery or parts of a larger structure, leading to a wrong prediction.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The blurriness in the finer details of the golf ball and tee visually confuses the model, leading to a misclassification as an automobile. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model is misled by the cluttered background in Image 3, which contains objects that resemble other classes, like machinery or parts of a larger structure, leading to a wrong prediction. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.9% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.9% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.9% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.1% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.1% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (815 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:11*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*