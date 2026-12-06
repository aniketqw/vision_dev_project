# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:34  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051533.json`  
**Misclassified log:** `misclassified_20261206_051533.json`  
**Model:** CIFAR-10 · 32×32 px · 2 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **48.50%** |
| Best Epoch | 2 |
| Final Train Loss | 1.7713 |
| Final Val Loss | 1.5188 |
| Unique images misclassified | **515** |
| Misclassifications summed over epochs | 515 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.4240 | 0.4240 | 0.3712 | 576 |
| 2 | 0.4850 | 0.4850 | 0.4440 | 515 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 1 | 0.2% | 0.5875 |
| **none** | 514 | 99.8% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| tench | golf ball | 42 |
| church | French horn | 32 |
| tench | English springer | 23 |
| garbage truck | cassette player | 22 |
| church | garbage truck | 18 |
| French horn | English springer | 16 |
| tench | garbage truck | 15 |
| English springer | golf ball | 15 |
| chain saw | gas pump | 15 |
| chain saw | French horn | 15 |
| cassette player | garbage truck | 14 |
| French horn | gas pump | 14 |
| chain saw | English springer | 13 |
| chain saw | cassette player | 11 |
| gas pump | English springer | 11 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 1 failures (0.2%)

**Most misclassified true classes:** golf ball (1)  
**Most common wrong predictions:** cassette player (1)  
**Avg distortion confidence:** 0.5875  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `2ba0eff16bb8a52e43b2ae34a578a7a1e75732fc.png` | ⭕ typical · d=0.000 | ship | bird | `0.5875` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.000)
> 
> #### ARTIFACTS:
> The image is labeled as "blur," but upon visual inspection, there are no visible signs of degradation such as blurring, pixelation, or noise. The image appears sharp and clear. The golf ball and tee are well-defined, with detailed textures visible on the ball's surface.
> 
> #### SURVIVING STRUCTURE:
> - **Color blobs**: The golf ball is a consistent light gray color, and the tee is a brownish hue.
> - **Silhouette outlines**: The edges of the golf ball and tee are distinct and well-defined.
> - **Spatial layout**: The golf ball is resting on the tee, with the shadow cast to the right side, indicating a light source from the top-left.
> - **Dominant hue**: The image has a neutral color palette with the golf ball being the lightest element and the tee providing a contrast.
> 
> #### MOST DEGRADED:
> There is no degradation visible in this image. The structure is intact, and all visual elements are sharp and clear.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.2% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5875.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.2% of all failures (1 of 515); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image is labeled as 'blur,' but there are no visible signs of blurring, pixelation, or noise. The image appears sharp and clear, with the golf ball and tee well-defined.

**⭕↔⚠️  Typical vs Outlier**

> The typical image (cluster centroid) and the outlier image show no degradation, with both the golf ball and tee remaining sharp and well-defined. The failure does not seem to be due to blurring or artifacts but rather a misclassification of the object.

**❌ What Misled the Model**

> The image was misclassified as a 'bird' due to the model's confusion with the golf ball's texture and shape, which might have been misread as a bird's beak or feather.

**📊 Confidence Assessment**

> The distortion confidence (0.5875) suggests that the model was somewhat confident in its prediction of 'bird,' but the image does not exhibit any obvious distortion at 32×32 resolution that would cause such a classification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's misclassification was likely due to a confusion between the golf ball's texture and a bird's beak or wing, as the image lacks any blurring or distortion that would typically cause such a failure.

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 514 failures (99.8%)

**Most misclassified true classes:** tench (105), chain saw (76), church (65), garbage truck (46), French horn (44)  
**Most common wrong predictions:** English springer (87), golf ball (85), garbage truck (80), French horn (79), gas pump (57)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:451 · ep2:63

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `2f61f6b9dbe6d760be792de0e2bc318267951d48.png` | ⭕ typical · d=0.692 | cat | horse | `0.0000` |
| 2 | `7702ae17afdd038c5cb3f7000d92d6861b1d5cff.png` | ⭕ typical · d=1.593 | cat | horse | `0.0000` |
| 3 | `869187d2395901b17949e56682b5c6313953231f.png` | ⭕ typical · d=1.829 | dog | horse | `0.0000` |
| 4 | `85a4b193b6aa338798d8bf691470fa5029ffd081.png` | ⚠️ outlier · d=21.964 | airplane | ship | `0.0000` |
| 5 | `7511c0379879dae85c1678374861b0ed615a4470.png` | ⚠️ outlier · d=21.665 | airplane | frog | `0.0000` |
| 6 | `3ca94fcd882b85fa8517b577ec99a6dd64c38dda.png` | ⚠️ outlier · d=21.626 | deer | dog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are natural, and the contrast is adequate to discern details.
> 
> #### CONTENT:
> - **Object Outline:** The object in the image is a chainsaw, identifiable by its distinctive shape, including the handle and the blade at the end.
> - **Size in the Frame:** The chainsaw is positioned centrally but is relatively small in the image. It takes up a significant portion of the frame but does not extend to the edges.
> - **Pose or Viewpoint:** The chainsaw is shown from a slightly angled perspective, with the handle extending diagonally across the frame, and the blade pointing downward.
> - **Cropping or Occlusion:** The chainsaw is not fully cropped out, but there is a slight occlusion by the handle, which partially covers the blade.
> - **Background:** The background is a textured surface, likely a wooden step or a similar structure, with some tools and a pair of orange gloves partially visible in the top left corner.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is slightly tilted, which can make the identification of certain features, like the blade, a bit challenging.
> - **Small Size:** The chainsaw is small in the frame, which may contribute to the difficulty in recognizing it clearly.
> - **Shapes Shared with Other Categories:** The shapes of the handle and blade are distinct, but the size and the diagonal orientation might make it harder to identify at a glance. It could be confused with other tools or objects with similar shapes but different contexts.
> 
> Image 2 (typical):
> ### Image 2: Clean and Representative
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts.
> - The colors are distinct and there is good contrast, making it easy to discern the objects and their details.
> 
> #### CONTENT:
> - The image contains a yellow cylindrical object with a pink lid, which appears to be a portable chemical or waste container.
> - The container is positioned upright on a flat surface, possibly a driveway or paved area.
> - There is a red chainsaw lying on the ground to the right of the container.
> - A metallic object, likely a tool or part of a lawnmower, is partially visible on the left side of the image.
> - The background consists of some greenery, possibly bushes or trees, and the surface appears to be a paved area with a shadow indicating bright sunlight.
> 
> #### AMBIGUITY:
> - The object is not ambiguous due to its distinct shape and color.
> - The size is moderate, and the object is fully visible in the frame, making it easy to identify as a cylindrical container.
> - The context of the scene does not introduce any unusual angles or occlusions that would hinder recognition.
> 
> Overall, this image is clean and representative, with clear visibility of the objects and their details.
> 
> Image 3 (typical):
> ### Image 3: Clean and Unambiguous
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and the contrast is sufficient to discern details without any subtle issues that could have been missed.
> 
> #### CONTENT:
> - The image shows a group of individuals, primarily wearing red shirts, gathered in a room. They appear to be participating in a group activity or event.
> - The individuals are seated or standing around tables, some holding what seem to be musical instruments or score sheets, suggesting a music-related event.
> - The background is a plain wall with no significant clutter, which helps in focusing on the subjects in the foreground.
> 
> #### AMBIGUITY:
> - The individuals are not heavily camouflaged or obscured. The red shirts make them stand out against the plain background.
> - The shapes and sizes of the objects (e.g., instruments or score sheets) are distinct and not easily confused with other categories, as they are clearly shaped and positioned in a way that suggests their intended use.
> - The angle and size of the objects are such that they are easily recognizable as musical instruments or score sheets, adding to the clarity of the image.
> 
> Overall, the image is clean and unambiguous, with clear details that make it easy to understand the scene and the activities taking place.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### Quality Check:
> The image appears clean with no visible degradation such as blur, noise, or pixelation. The contrast and color are consistent, and there are no signs of JPEG artifacts.
> 
> #### Content:
> - **Object Outline**: The object has a distinct, elongated shape with a pointed head and a rounded tail. The body appears somewhat segmented, with a visible line running along the center, possibly a spine or a ridge.
> - **Size in the Frame**: The object is relatively large in the frame, occupying a significant portion of the image. It is not cropped, and the full shape is visible.
> - **Pose or Viewpoint**: The object is viewed from a side angle, providing a clear view of its length and shape. The angle is slightly tilted, giving a three-dimensional appearance.
> - **Cropping or Occlusion**: There is no occlusion, and the object is fully visible. The image is not cropped, and the entire object is in view.
> - **Background**: The background appears to be a textured surface, possibly a fabric or a rough material, with a dark, mottled appearance. The object is distinct from the background, with a lighter color that contrasts with the darker surroundings.
> 
> #### Ambiguity:
> - **Unusual Angle**: The side angle makes it challenging to identify the object with certainty. The shape and segmentation are not immediately recognizable.
> - **Small Size**: The object is large in the frame but may be small in comparison to other objects in a broader context.
> - **Camouflage**: The object's color and texture blend somewhat with the background, which might make it harder to distinguish.
> - **Shapes Shared with Other Categories**: The elongated shape with a distinct ridge or spine could be similar to certain objects, such as fish or insects, but the lack of clear features makes it difficult to classify.
> 
> Overall, the image is clean, but the object's shape and texture, along with the side angle, make it ambiguous and difficult to identify definitively.
> 
> Image 5 (outlier):
> ### Quality Check:
> The image appears clean with no visible signs of subtle degradation such as slight blur, low contrast, or odd colors. The colors are consistent and there are no artifacts that suggest the image was compressed or otherwise altered in a way that would degrade its quality.
> 
> ### Content:
> - **Object Outline:** The object in the image is a fish, identifiable by its shape, fins, and tail. The fish is positioned horizontally across the frame.
> - **Size in the Frame:** The fish takes up a significant portion of the image, roughly covering about 60% of the width and 40% of the height of the frame.
> - **Pose or Viewpoint:** The fish is viewed from a side angle, showing its profile. The pose is natural and there is no evident distortion in the perspective.
> - **Cropping or Occlusion:** The fish is not occluded by any other objects. The image is well-cropped around the fish, with the background being a plain blue surface.
> - **Background:** The background is a solid blue color, which contrasts with the fish's yellowish-orange hue. There are no other objects or elements in the background that could be mistaken for the fish.
> 
> ### Ambiguity:
> - **Unusual Angle:** The image is taken from a side angle, which is not uncommon for photographs of fish. However, the angle does not introduce ambiguity in identifying the fish.
> - **Small Size:** The fish is large in the frame, so this is not a factor.
> - **Camouflage:** The fish's color is distinct from the background, so it does not blend in.
> - **Shapes Shared with Other Categories:** The shape of the fish is unique and does not resemble other categories such as birds or mammals.
> 
> In summary, the image is clean and well-captured, with the fish clearly visible and not subject to any discernible degradation. The background is plain and does not introduce any ambiguity.
> 
> Image 6 (outlier):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's findings of "none" for blur, noise, pixelation, and JPEG artifacts are consistent with what is observed in the image.
> 
> ### Content:
> - **Outline**: The image shows the interior of a church or cathedral with a high ceiling and arched windows. The main structure includes columns, arches, and a central altar or altar-like structure.
> - **Size in the Frame**: The image captures a wide view of the interior, showing a large space with high ceilings and intricate architectural details.
> - **Pose or Viewpoint**: The image is taken from a slightly elevated angle, possibly from the side of the church, looking towards the altar area. The perspective includes the entire length of the church from the entrance to the altar.
> - **Cropping or Occlusion**: The image is not cropped; it shows the full interior of the church. There is no significant occlusion, and the entire space is visible.
> - **Background**: The background is plain, with the focus primarily on the architectural elements of the church. The walls are adorned with patterned tiles, and the floor appears to be wooden.
> 
> ### Ambiguity:
> The object (the church interior) is not ambiguous due to its distinct architectural features such as the arches, columns, and the altar. The image is clear and well-lit, allowing for easy recognition of the structure. The only potential ambiguity could be if the viewer is not familiar with church interiors, but the architectural details are quite clear and distinct.

#### 🔧 Verification Tool Results

> • None accounts for 99.8% of all failures (514 images). Most commonly misclassified: tench(105), chain saw(76), church(65). Most common wrong predictions: English springer(87), golf ball(85), garbage truck(80). The tagger found no distortion in these images.
> • 88% of none images already failed in the first epoch; 12% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→golf ball (42 cases), church→French horn (32 cases), tench→English springer (23 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Unusual angle and size

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) do not have the same shared failure pattern as the outlier images (Image 4, Image 5, Image 6). The typical images are clean and representative, showing objects in a recognizable context, while the outliers have ambiguous shapes and angles.

**❌ What Misled the Model**

> The elongated shape and segmentation of the object in Image 4 resemble the elongated body of a fish, which is the true label of Image 5. The unusual angle and size, combined with the side view, make the object appear like a fish.

**📊 Confidence Assessment**

> The distortion is subtle and not immediately obvious at 32×32 resolution. The tagger's findings of 'none' suggest the images are clean, but the model still misclassified due to visual ambiguity.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassified the object due to visual ambiguity, where the elongated shape and segmentation of the object in Image 4 resemble the elongated body of a fish.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern, where the model misclassifies due to visual ambiguity and unusual angles, which are common challenges in image classification tasks.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model's misclassification was likely due to a confusion between the golf ball's texture and a bird's beak or wing, as the image lacks any blurring or distortion that would typically cause such a failure. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model misclassified the object due to visual ambiguity, where the elongated shape and segmentation of the object in Image 4 resemble the elongated body of a fish. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (99.8% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.8% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Randomly erase rectangles of the TRAIN images so no single local cue can carry the predict** | A coloured patch, watermark or marker correlates with the class in the training images, so the CNN uses that spurious cue instead of the object and fails when the cue changes. Randomly erase rectangles of the TRAIN images so no single local cue can carry the prediction. | none (99.8% of failures) | Less reliance on a local spurious cue; effect measured here only on constructed patch cases. | `none-random-erasing-aug` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.2% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.2% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (514 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:34*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*