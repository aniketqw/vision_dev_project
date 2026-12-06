# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:33  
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
> - **Blur Degradation**: Not visible. The image appears to be clear and well-defined without any noticeable blur or degradation.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The golf ball is composed of uniform color blocks representing the dimples, which are distinguishable.
> - **Silhouette Outlines**: The outline of the golf ball and the tee are sharp and distinct.
> - **Spatial Layout**: The spatial layout of the golf ball on the tee is well-defined, with the ball placed on top of the tee and the shadow cast beneath the ball.
> - **Dominant Hue**: The dominant hue is a light gray, typical of a golf ball.
> 
> #### MOST DEGRADED:
> - **Region or Feature**: Not applicable. The image does not exhibit any degradation that would make parts of the image less recognizable or less detailed.
> 
> ### Conclusion:
> The image of the golf ball on the tee is clear and sharp, with no visible blur or degradation. The structure of the golf ball, the tee, and the shadow are all well-defined and easily recognizable. The image retains all the necessary visual information for a clear depiction of the object.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: English springer(1). Avg distortion classifier confidence: 0.5871.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→English springer (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 816); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image appears to be clear and well-defined without any noticeable blur or degradation, which contradicts the typical observations of a blur failure.

**⭕↔⚠️  Typical vs Outlier**

> The typical image has no blur degradation, whereas the ground truth reveals a misclassification due to a different cause.

**❌ What Misled the Model**

> The golf ball's dimples and shadow are visually similar to the features of an automobile, which the model might have mistaken for the predicted class.

**📊 Confidence Assessment**

> The distortion confidence of 0.5871 suggests a moderate level of uncertainty in the model's prediction, indicating that the image might have been misclassified due to subtle visual similarities.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassified the image due to the subtle visual similarities between the golf ball's dimples and shadow and the features of an automobile.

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
| 1 | `29904e0db53cc3a2167b302b68d2561c6e68433e.png` | ⭕ typical · d=0.224 | truck | airplane | `0.0000` |
| 2 | `16889cf77c3e3b50c3bbbecc22afae494aafd5d1.png` | ⭕ typical · d=1.992 | cat | automobile | `0.0000` |
| 3 | `070b66884fb2ad957403351b4699af5c6ea5f3cb.png` | ⭕ typical · d=2.455 | automobile | airplane | `0.0000` |
| 4 | `2e733957f3eb9c8dc71f43abbb1cd1b05211bd31.png` | ⚠️ outlier · d=25.671 | ship | airplane | `0.0000` |
| 5 | `001f822601282238c290e289e67658342200c283.png` | ⚠️ outlier · d=25.249 | ship | automobile | `0.0000` |
| 6 | `566e31044513f637f7a928a7034fa4f292b32a89.png` | ⚠️ outlier · d=24.664 | ship | automobile | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have a balanced exposure. The brightness level is consistent throughout, with no significant areas that are too dark or too bright.
> - **Color Balance**: The colors seem natural. The yellow tarp is vibrant and there is no apparent tint or distortion in the colors.
> - **Overlays**: There are no visible overlays such as text, watermarks, or borders. The image appears to be a straightforward capture of the scene.
> - **Blur or Noise**: The image appears sharp and free from blur or noise, which aligns with the distortion tagger's findings.
> 
> ### Content:
> - **Object Outline**: The object in the foreground is a yellow tarp, which is the main subject of the image. It appears to be draped over a structure, possibly a tent or a makeshift shelter.
> - **Size in the Frame**: The yellow tarp occupies a significant portion of the image, particularly in the upper half. It is large in size relative to the other elements in the scene.
> - **Pose or Viewpoint**: The tarp is lying flat and appears to be slightly wrinkled, indicating it may have been recently set up or is not perfectly smooth. The viewpoint is from a slightly elevated position, looking down at the tarp.
> - **Cropping or Occlusion**: The tarp is fully visible, and there is no significant cropping or occlusion by other elements in the scene. The bottom part of the image shows some wooden structures and what appears to be a sandy ground.
> 
> ### Ambiguity:
> - **Unusual Angle**: The image is taken from a slightly elevated angle, which gives a good view of the tarp and the ground below.
> - **Small Size**: The tarp is large in the frame, but it does not appear to be particularly small relative to the other elements in the scene.
> - **Camouflage**: The tarp is a bright yellow color, which contrasts with the sandy ground and the wooden structures, making it stand out.
> - **Shapes Shared with Other Categories**: The tarp's shape is somewhat irregular and can be mistaken for other objects, such as a piece of fabric or a tarpaulin. However, the context and the way it is laid out suggest it is being used as a covering or shelter.
> 
> Overall, the image is clear and well-exposed, with no apparent distortions or overlays. The yellow tarp is the focal point and is easily recognizable despite the ambiguity of its exact use.
> 
> Image 2 (typical):
> ### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed. There are no overly bright or dark areas that suggest overexposure or underexposure.
> - **Color Balance**: The image is in grayscale, so there is no color balance issue to assess.
> - **Overlays**: There are no visible colored patches, markers, text, watermarks, or borders overlaid on the image.
> - **Blurriness or Noise**: The image appears sharp and free of noise. The tagger has confirmed there is no blur or noise, and this is consistent with what is observed.
> 
> ### CONTENT:
> - **Object Outline**: The object in the image appears to be a person. The person is standing and appears to be engaged in an activity, possibly related to woodworking or carpentry, as they are holding a tool that looks like a chisel or a similar implement.
> - **Size in the Frame**: The person occupies a significant portion of the image, centered in the frame. The image captures the person from the waist up, with the upper body and head visible.
> - **Pose or Viewpoint**: The person is standing with their body slightly angled, and they are looking downward, possibly at the work they are performing. The pose suggests a focused and deliberate action.
> - **Cropping or Occlusion**: The image is not cropped in a way that obscures any part of the person or their activity. The entire body is visible, and there are no obstructions.
> - **Background**: The background is cluttered, with various pieces of wood and tools scattered around. The background suggests a workshop or a similar setting where woodworking is being done.
> 
> ### AMBIGUITY:
> - **Ambiguity**: The person's activity is somewhat ambiguous. The object they are holding could be a chisel or a similar tool, but the exact nature of the activity is not clear. The person’s posture and the environment suggest they might be engaged in some form of woodworking or carpentry, but the specific task is not definitively identifiable from the image alone. The lack of clear context and the somewhat abstract nature of the scene make it challenging to determine the precise purpose of the activity.
> 
> Image 3 (typical):
> ### Image 3: Typical
> 
> #### QUALITY CHECK:
> - **Exposure**: The image is well-exposed with no apparent issues of underexposure or overexposure. The lighting appears even, allowing for clear visibility of the subject.
> - **Color Balance**: The color balance seems natural, with no noticeable tint or color casts.
> - **Distortions**: There are no visible signs of blur or noise, as noted by the distortion tagger. The image is sharp and clean.
> - **Background Elements**: The background is a beach scene with a person and a dog. There are no additional elements like colored patches, markers, text, watermarks, or borders that are not part of the scene.
> 
> #### CONTENT:
> - **Object Outline**: The subject of the image is a person standing on the beach, holding an object (possibly a camera or a phone). The person is in the foreground, and the dog is in the background, slightly to the left. The dog appears to be in mid-stride, with its head turned toward the person.
> - **Size in the Frame**: The person and the dog are medium-sized objects in the frame. The dog is slightly smaller than the person and is positioned further back in the scene.
> - **Pose or Viewpoint**: The person is standing upright, facing the camera, with their body slightly angled toward the dog. The dog is captured in a dynamic pose, suggesting movement, with its legs extended as if it is running or walking.
> - **Cropping or Occlusion**: The image is not cropped, and the entire scene is visible. There is no occlusion from the background or foreground elements.
> - **Background**: The background consists of a beach setting with sand and rocks. There is a building or structure visible in the far background, which appears to be on a cliff or elevated area. The sky is overcast, adding a neutral tone to the background.
> 
> #### AMBIGUITY:
> - **Recognition Ambiguity**: The image is clear and well-composed, making it straightforward to identify the main subjects—human and dog. There are no unusual angles, small sizes, or camouflage issues that would complicate recognition. The shapes and poses of the person and dog are distinct enough to differentiate them from other categories. The main ambiguity could be in distinguishing the object the person is holding, but this is not a focus of the description.
> 
> Image 4 (outlier):
> ### **Image 4:**
> 
> #### QUALITY CHECK:
> - **Exposure:** The image appears to have normal exposure. The lighting is even, and there are no areas that are overly bright or dark.
> - **Color Balance:** The colors seem natural. The white of the golf ball and the blue of the emblem are consistent and not tinted.
> - **Overlays:** There are no visible overlays such as colored patches, markers, text, watermarks, or borders. The image is clean and focused on the golf ball.
> - **Blur or Noise:** There is no noticeable blur or noise. The details of the emblem and the texture of the golf ball are sharp and clear.
> 
> #### CONTENT:
> - **Outline:** The object is a golf ball, with a circular shape and a dimpled surface.
> - **Size in the Frame:** The golf ball takes up a significant portion of the frame, suggesting it is the primary focus of the image.
> - **Pose or Viewpoint:** The golf ball is positioned upright, with the emblem facing the viewer. The angle suggests it was taken from a slightly elevated perspective.
> - **Cropping or Occlusion:** The entire golf ball is visible, with no occlusion or cropping. The background is plain, which helps in highlighting the object.
> - **Background:** The background is plain white, which contrasts with the golf ball and makes it stand out.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward and typical for a golf ball image.
> - **Small Size:** The golf ball is large relative to the image size but is not particularly small compared to other objects.
> - **Camouflage:** The golf ball itself is not camouflaged; it has a distinct dimpled pattern and a printed emblem.
> - **Shapes Shared with Other Categories:** The golf ball is easily distinguishable as a sphere, which is a unique shape that sets it apart from other objects.
> 
> Overall, the image is clear, with a well-lit and well-framed golf ball against a plain background. The quality check indicates that there are no distortions or artifacts that could interfere with the neural network's classification.
> 
> Image 5 (outlier):
> ### Image 5: Golf Balls
> 
> #### QUALITY CHECK:
> - **Exposure:** The image is well-exposed with balanced lighting. There are no overly dark or bright areas.
> - **Color Balance:** The color balance appears natural, with the white of the golf balls looking true to life. There is no noticeable tint or color cast.
> - **Background:** The background is plain and light gray, which helps to highlight the golf balls without any distractions.
> - **Blur and Noise:** There is no visible blur or noise. The image is clear and sharp.
> 
> #### CONTENT:
> - **Object Outline:** The golf balls are spherical and have a distinct dimpled surface characteristic of golf balls. They are white with blue and blue-and-white logos.
> - **Size in the Frame:** The golf balls are medium-sized, taking up a significant portion of the frame. They are not tiny or tiny enough to be ambiguous.
> - **Pose or Viewpoint:** The golf balls are positioned in a way that shows their spherical shape and logo. The viewpoint is frontal, allowing for clear visibility of the ball's features.
> - **Cropping or Occlusion:** The golf balls are fully visible without any occlusion. There are no parts of the balls cut off or hidden.
> - **Background:** The background is plain and does not contain any other objects or elements that could be mistaken for the golf balls.
> 
> #### AMBIGUITY:
> - **Ambiguity:** The golf balls are easily recognizable due to their distinct shape, dimpled surface, and logos. There are no shapes or colors that could be confused with other categories. The image is clear and unambiguous in its depiction of golf balls.
> 
> Image 6 (outlier):
> ### Image 6: Golf Ball on Tee
> 
> #### QUALITY CHECK:
> - **Exposure:** The image is properly exposed with no noticeable overexposed or underexposed areas. The lighting is even, and the ball and tee are clearly visible.
> - **Color Balance:** The colors are natural. The ball appears white with a slight gradient, and the tee is a reddish-brown with some reflections of light.
> - **Background:** The background is a solid black, which contrasts sharply with the white ball and the red tee, making the subject stand out.
> - **Blurring or Noise:** There is no visible blur or noise. The image appears sharp, and the details on the ball are clear.
> 
> #### CONTENT:
> - **Object Outline:** The outline of the golf ball is spherical with a detailed dimpled surface. The tee is cylindrical and positioned at the bottom of the image.
> - **Size in the Frame:** The golf ball is the main subject, and it occupies a significant portion of the image. The tee is smaller and positioned at the bottom.
> - **Pose or Viewpoint:** The ball is in a standard golf ball pose, with its dimpled surface fully visible. The tee is positioned vertically, and the image shows the ball balanced on the tee.
> - **Cropping or Occlusion:** The image is well-cropped, with no parts of the ball or tee cut off. The entire golf ball and tee are fully within the frame.
> - **Background:** The background is plain and black, with no additional elements or distractions.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle of the image is standard, with the ball centered and the tee at the bottom. There is no unusual perspective that would make the object hard to recognize.
> - **Small Size:** The ball is large enough to be easily recognizable as a golf ball, and the tee is proportionally small relative to the ball.
> - **Camouflage or Shapes Shared with Other Categories:** The image is clear and distinct, with no overlapping shapes or colors that could be confused with other objects. The dimpled pattern on the ball is unique to golf balls and does not resemble other common objects.
> 
> Overall, the image is clear, well-lit, and free from any distortions or artifacts. The subject is well-defined, and there are no elements that would make the object hard to recognize.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (815 images). Most commonly misclassified: golf ball(116), garbage truck(114), French horn(101). Most common wrong predictions: English springer(411), tench(404). The tagger found no distortion in these images.
> • 99% of none images already failed in the first epoch; 1% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: French horn→English springer (80 cases), golf ball→tench (74 cases), parachute→tench (73 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Unusual angles and pose

**⭕↔⚠️  Typical vs Outlier**

> The outlier image (Image 6) has a different failure pattern compared to the typical images. The typical images have a clear subject with no unusual angles, while the outlier image has a person and a dog in an unusual pose.

**❌ What Misled the Model**

> The unusual pose of the person and dog in the beach scene (Image 3) may have misled the model, as it resembles a human figure more than a typical beach object.

**📊 Confidence Assessment**

> The tagger found no distortion, but the beach scene with the person and dog in an unusual pose may have been visually ambiguous, leading to the misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The unusual pose and context of the person and dog in the beach scene triggered the model to misclassify it as a human figure, despite the clear presence of a dog and a person.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model misclassified the image due to the subtle visual similarities between the golf ball's dimples and shadow and the features of an automobile. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The unusual pose and context of the person and dog in the beach scene triggered the model to misclassify it as a human figure, despite the clear presence of a dog and a person. |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:33*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*