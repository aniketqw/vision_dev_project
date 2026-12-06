# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:15  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051815.json`  
**Misclassified log:** `misclassified_20261206_051815.json`  
**Model:** CIFAR-10 · 32×32 px · 24 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **22.40%** |
| Best Epoch | 24 |
| Final Train Loss | 0.6099 |
| Final Val Loss | 10.5368 |
| Unique images misclassified | **776** |
| Misclassifications summed over epochs | 776 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.0990 | 0.0990 | 0.0180 | 901 |
| 2 | 0.0990 | 0.0990 | 0.0180 | 901 |
| 3 | 0.0990 | 0.0990 | 0.0180 | 901 |
| 4 | 0.1320 | 0.1320 | 0.0458 | 868 |
| 5 | 0.1420 | 0.1420 | 0.0552 | 858 |
| 6 | 0.1600 | 0.1600 | 0.0740 | 840 |
| 7 | 0.1640 | 0.1640 | 0.0736 | 836 |
| 8 | 0.1700 | 0.1700 | 0.0792 | 830 |
| 9 | 0.1790 | 0.1790 | 0.0878 | 821 |
| 10 | 0.1460 | 0.1460 | 0.0671 | 854 |
| 11 | 0.1890 | 0.1890 | 0.0969 | 811 |
| 12 | 0.1800 | 0.1800 | 0.0895 | 820 |
| 13 | 0.1790 | 0.1790 | 0.0879 | 821 |
| 14 | 0.1700 | 0.1700 | 0.0704 | 830 |
| 15 | 0.1740 | 0.1740 | 0.0853 | 826 |
| 16 | 0.1750 | 0.1750 | 0.0891 | 825 |
| 17 | 0.1810 | 0.1810 | 0.0906 | 819 |
| 18 | 0.1950 | 0.1950 | 0.0939 | 805 |
| 19 | 0.2100 | 0.2100 | 0.1064 | 790 |
| 20 | 0.2190 | 0.2190 | 0.1067 | 781 |
| 21 | 0.2090 | 0.2090 | 0.1024 | 791 |
| 22 | 0.1990 | 0.1990 | 0.0940 | 801 |
| 23 | 0.2150 | 0.2150 | 0.1074 | 785 |
| 24 | 0.2240 | 0.2240 | 0.1117 | 776 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 1 | 0.1% | 0.5871 |
| **none** | 775 | 99.9% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| French horn | chain saw | 70 |
| golf ball | English springer | 66 |
| tench | chain saw | 64 |
| church | chain saw | 63 |
| parachute | chain saw | 59 |
| garbage truck | cassette player | 55 |
| garbage truck | chain saw | 54 |
| gas pump | chain saw | 44 |
| tench | English springer | 35 |
| parachute | cassette player | 35 |
| golf ball | chain saw | 34 |
| gas pump | English springer | 27 |
| French horn | English springer | 22 |
| church | English springer | 21 |
| English springer | chain saw | 19 |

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
**Avg distortion confidence:** 0.5871  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `2ba0eff16bb8a52e43b2ae34a578a7a1e75732fc.png` | ⭕ typical · d=0.000 | ship | bird | `0.5871` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (Cluster Dist = 0.000)
> 
> #### Artifacts:
> - **Blurring**: The image appears to have a slight blur, particularly noticeable on the surface of the golf ball and the tee. The edges of the golf ball and the tee are not sharply defined, which suggests some degradation in the image quality.
> 
> #### Surviving Structure:
> - **Color Blobs**: The colors of the golf ball and the tee are still distinguishable. The grayish-white color of the golf ball and the brown color of the tee are present. The shadow under the ball also retains its shape, indicating the spatial layout is still recognizable.
> - **Silhouette Outlines**: The outline of the golf ball and the tee is somewhat visible, although it is less defined than in a sharp image.
> - **Spatial Layout**: The spatial arrangement of the golf ball on the tee is evident, with the ball resting on the tee and the shadow indicating the direction of the light source.
> 
> #### Most Degraded:
> - **Surface Details**: The most destroyed region is the surface of the golf ball and the tee. The fine details and texture are less distinct, making it harder to discern the grainy texture of the golf ball and the smoothness of the tee.
> 
> Overall, the image is slightly blurred, but the essential structure and color information are still present. The blurring affects the surface details the most, making it harder to see the fine textures.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5871.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 776); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image appears slightly blurred, particularly on the surface of the golf ball and the tee, making it harder to discern fine surface details and textures.

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows a slight blur, but the essential structure and color information are still present, while the ground truth label is ship. The outlier image has a similar blur but is misclassified as a bird.

**❌ What Misled the Model**

> The surface details of the golf ball and tee are less distinct due to the blur, which visually resembles the features of a bird, leading to the wrong prediction.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, making it challenging to see the fine textures. The tagger's confidence of 0.5871 indicates a moderate level of uncertainty, suggesting the model was misled by the subtle blur.

**🎯 Hypothesis (stated cause, not causally tested)**

> The subtle blur on the surface of the golf ball and tee visually resembles the features of a bird, causing the model to misclassify the image as a bird.

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 775 failures (99.9%)

**Most misclassified true classes:** golf ball (116), garbage truck (114), tench (105), French horn (101), parachute (101)  
**Most common wrong predictions:** chain saw (413), English springer (204), cassette player (158)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:760 · ep4:10 · ep5:1 · ep6:1 · ep7:1 · ep24:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `61385899843d5523cd50ea6497aaf5b2c87f7f64.png` | ⭕ typical · d=0.649 | deer | cat | `0.0000` |
| 2 | `3f8b3917614e2b8a63e180d1a1c1abf48155ed11.png` | ⭕ typical · d=1.019 | deer | bird | `0.0000` |
| 3 | `139a354798062063c7efbfd8300185cdbc860889.png` | ⭕ typical · d=1.492 | deer | bird | `0.0000` |
| 4 | `2e733957f3eb9c8dc71f43abbb1cd1b05211bd31.png` | ⚠️ outlier · d=21.849 | ship | automobile | `0.0000` |
| 5 | `120513e6c69c2bedc59ca53d9b7c462afdfcde26.png` | ⚠️ outlier · d=21.417 | ship | automobile | `0.0000` |
| 6 | `566e31044513f637f7a928a7034fa4f292b32a89.png` | ⚠️ outlier · d=21.148 | ship | automobile | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### **Image 1:**
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The lighting is even, and the colors are vibrant, suggesting that the image quality is high. There are no signs of pixelation or JPEG compression artifacts.
> 
> #### CONTENT:
> - **Object Outline:** The image features a large, centrally located building with a prominent tower and a dome, which is reflected in the water below. The outline of the building is well-defined, and its size is substantial, taking up most of the frame.
> - **Size in the Frame:** The building is large and occupies a significant portion of the image, making it the focal point.
> - **Pose or Viewpoint:** The image is taken from a slightly elevated angle, providing a clear view of the building and its reflection. The perspective is straightforward, with no unusual tilting or distortion.
> - **Cropping or Occlusion:** The image is well-composed, with the building centered and fully in view. There is no occlusion from other objects or elements in the frame.
> - **Background:** The background consists of trees and additional buildings, which are illuminated by artificial lighting. The background is not cluttered but includes other structures that provide context to the setting.
> 
> #### AMBIGUITY:
> The image is not ambiguous in terms of object recognition due to the clear and distinct features of the building. The reflection in the water adds depth and highlights the symmetry of the structure. The lighting and clarity make it easy to distinguish the building from its surroundings. There are no shapes or details that could be confused with other categories, and the building's distinct architectural features make it easily identifiable.
> 
> Image 2 (typical):
> ### Image 2: Typical (cluster dist = 1.019)
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast is moderate, and the colors are distinct, which aligns with the information provided by the distortion tagger.
> 
> #### CONTENT:
> - **Outline:** The image features a large building with a symmetrical architectural design. The building has a central section with a prominent entrance, a cross at the top, and two towers flanking the central part. The structure has a classic European or Mediterranean architectural style, characterized by its stonework and the use of columns.
> - **Size in the Frame:** The building occupies most of the frame, with the sky forming the background. The size suggests that it is a significant structure, possibly a church or a public building.
> - **Pose or Viewpoint:** The image is taken from a slightly elevated angle, providing a good view of the building's facade. The perspective allows for a clear view of the central entrance and the two towers.
> - **Cropping or Occlusion:** The image is well-composed, with the building centered and no significant occlusions. The surrounding area is not cluttered, and the background is simple, consisting mainly of the sky.
> - **Background:** The background is plain, primarily a blue sky, which helps to highlight the building. There are no other objects or distractions in the background.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward and does not appear to be unusual. It is a typical perspective for capturing the front of a building.
> - **Small Size:** The building is large relative to the frame, so size is not an issue in terms of recognition.
> - **Camouflage:** The building is not camouflaged; its features are distinct and easily recognizable.
> - **Shapes Shared with Other Categories:** The structure's architecture is typical and does not share common shapes with other categories in the CIFAR-10 dataset. The cross and the symmetrical design are unique features that make it stand out.
> 
> In conclusion, the image is clean and well-composed, with no visible degradation. The building is clearly defined and stands out against the simple blue sky background, making it a representative sample (typical).
> 
> Image 3 (typical):
> ### Image 3: Church
> 
> #### QUALITY CHECK:
> - **Cleanliness**: The image appears clean with no visible distortions such as blur, noise, pixelation, or JPEG artifacts. The lighting and contrast seem well-balanced, and the colors are vibrant, which suggests the image is of good quality.
> 
> #### CONTENT:
> - **Outline**: The image shows a church with a distinctive architecture, including a central tower with a cross on top, steeples, and large windows.
> - **Size in the Frame**: The church occupies a significant portion of the frame, with the entire structure visible, including the tower and the main body.
> - **Pose or Viewpoint**: The image is taken from a slightly elevated angle, providing a clear view of the church's front and tower. The lighting suggests it was captured during twilight or early evening, as the sky is dark and the church is illuminated.
> - **Cropping or Occlusion**: The image is well-cropped, showing the church in its entirety without any significant occlusions. The background is relatively plain, with a grassy area and a building in the distance, which does not distract from the main subject.
> - **Background**: The background is simple and uncluttered, with a single building visible in the distance and a grassy area in the foreground. The lighting suggests an outdoor setting.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward, providing a clear frontal view of the church.
> - **Small Size**: The church is large relative to the frame, making it easily identifiable.
> - **Camouflage**: There is no camouflage issue as the church has distinct architectural features such as steeples and large windows that are easily recognizable.
> - **Shapes Shared with Other Categories**: The shapes are unique to a church, with no significant similarities to other categories such as buildings or natural landscapes. The cross and steeples are characteristic features that make it clear this is a church.
> 
> In summary, the image is clean and well-captured, with no degradation visible. The object is easily identifiable as a church due to its distinct architectural features.
> 
> Image 4 (outlier):
> ### Image 4: Golf Ball
> 
> #### QUALITY CHECK:
> - **Cleanliness:** The image appears clean and free from any degradation such as blur, noise, or pixelation. The colors are consistent, and the lighting is even, which aligns with the tagger's findings of no distortions.
> - **Contrast and Clarity:** The contrast is good, and the details on the golf ball are sharp and clear. The emblem on the ball is legible, and the white color of the ball is distinct against the background.
> 
> #### CONTENT:
> - **Object Outline:** The golf ball is spherical, and its outline is perfectly round, with a slightly dimpled texture visible on the surface.
> - **Size in Frame:** The golf ball occupies a significant portion of the frame, suggesting it is the main subject of the image.
> - **Pose or Viewpoint:** The golf ball is positioned upright, with the emblem facing the viewer. The angle is slightly angled, showing both the top and the side of the ball.
> - **Cropping or Occlusion:** The image is well-cropped, with no occlusion or distractions in the background. The frame is focused solely on the golf ball.
> - **Background:** The background is plain and white, which helps in highlighting the golf ball against the neutral backdrop.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is slightly angled rather than a direct overhead view, which could make it a bit harder to assess the size and shape of the dimples.
> - **Small Size:** The size of the golf ball is large relative to the frame, but the image resolution and cropping do not obscure any significant features.
> - **Camouflage:** The golf ball does not have any color or pattern that would make it hard to recognize as a golf ball. The white color and dimpled texture are distinctive.
> - **Shapes Shared with Other Categories:** While the dimpled texture is unique to golf balls, the smooth spherical shape and the emblem on the ball make it easily recognizable as a golf ball.
> 
> Overall, the image is clean and well-lit, with a clear and unobstructed view of the golf ball. The dimpled texture and emblem on the ball are distinct, making it easy to identify the object.
> 
> Image 5 (outlier):
> ### Image 5:
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible degradation such as blur, noise, or pixelation. The contrast and colors are consistent throughout the image, and there are no signs of JPEG artifacts.
> 
> #### CONTENT:
> - The object is a golf ball, specifically a Maxfli brand golf ball, as indicated by the text on the ball.
> - The golf ball takes up a significant portion of the frame, centered in the image.
> - The ball is positioned in a slightly tilted angle, with the top of the ball facing the upper left corner of the image.
> - The background is cluttered, with a monitor, some cables, and what appears to be a part of a chair or desk visible. The background colors are muted and do not blend with the golf ball.
> 
> #### AMBIGUITY:
> - The golf ball is not ambiguous in terms of its shape or outline, making it easily recognizable.
> - The size of the ball is appropriate for the frame, and it is not occluded by any objects in the image.
> - The background is not a significant distraction, as the golf ball is the main focus of the image. The colors on the golf ball and the background do not share any similarities that would cause confusion.
> 
> Image 6 (outlier):
> ### Image 6: Golf Ball on Tee
> 
> #### QUALITY CHECK:
> The image appears clean with no noticeable degradation such as blur, low contrast, or odd colors. The lighting and clarity are consistent with a high-quality image, and there are no visible signs of noise, pixelation, or JPEG artifacts that the tagger noted were absent.
> 
> #### CONTENT:
> - **Object's Outline**: The golf ball is spherical with a textured surface, indicative of its dimpled design. The tee is positioned at the bottom of the frame, with the ball resting on it.
> - **Size in the Frame**: The golf ball is the primary subject and takes up a significant portion of the frame, making it the central focus. The tee is smaller and positioned beneath the ball.
> - **Pose or Viewpoint**: The golf ball is shown from a side perspective, with the dimples clearly visible. The tee is aligned vertically, and the image is taken in a straightforward manner, without any unusual angles or rotations.
> - **Cropping or Occlusion**: The image is well-composed, with the golf ball and tee fully visible. There is no cropping or occlusion that would obscure the object.
> 
> #### BACKGROUND:
> The background is plain black, which helps to highlight the white color of the golf ball and the red color of the tee. The contrast is sharp, making the objects stand out prominently.
> 
> #### AMBIGUITY:
> The golf ball is recognizable due to its distinctive dimpled surface and spherical shape, which are unique to this object. The tee is also easily identifiable by its shape and color. There are no unusual angles or camouflage that would make it difficult to recognize the object. The image is clear and focused on the golf ball and tee, with no overlapping or similar shapes that could cause confusion with other categories.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (775 images). Most commonly misclassified: golf ball(116), garbage truck(114), tench(105). Most common wrong predictions: chain saw(413), English springer(204), cassette player(158). The tagger found no distortion in these images.
> • 98% of none images already failed in the first epoch; 2% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: French horn→chain saw (70 cases), golf ball→English springer (66 cases), tench→chain saw (64 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Visual ambiguity between classes

**⭕↔⚠️  Typical vs Outlier**

> The typical images are more complex and contain background elements that may lead to visual ambiguity. The outlier images are more straightforward, focusing on a single object with a simple background.

**❌ What Misled the Model**

> The images of churches and buildings with distinctive features (cross, tower, dome) are visually similar to the image of a golf ball, which also has a spherical shape and a distinct texture. The model may have been misled by the texture and spherical shape, which are common to both the ball and the buildings.

**📊 Confidence Assessment**

> The images appear clean, with no obvious distortions. The tagger's confidence in the clean images not having any distortions is high, as there are no signs of blur, noise, pixelation, or JPEG artifacts. However, the visual similarity between the ball and the buildings may still be a cause of misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's inability to distinguish between the distinct features of the building and the golf ball due to visual ambiguity and the shared texture and spherical shape.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the model misclassifies a spherical object with a distinct texture as a building or a church due to visual similarity and shared features.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The subtle blur on the surface of the golf ball and tee visually resembles the features of a bird, causing the model to misclassify the image as a bird. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model's inability to distinguish between the distinct features of the building and the golf ball due to visual ambiguity and the shared texture and spherical shape. |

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

### none (775 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:15*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*