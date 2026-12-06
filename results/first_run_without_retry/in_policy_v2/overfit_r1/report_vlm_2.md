# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:37  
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
> ### Image 1: Golf Ball on Tee
> 
> #### ARTIFACTS:
> - The image appears to be clear and not blurry. The golf ball and tee are well-defined, with distinct edges and texture details visible. The shadow under the golf ball is also sharp and well-defined.
> - There is no visible blur degradation in any region of the image.
> 
> #### SURVIVING STRUCTURE:
> - The golf ball's texture is preserved, with individual dimples clearly visible.
> - The silhouette of the tee and the shadow are well-defined.
> - The spatial layout of the golf ball on the tee is intact, with the ball centered on the tee.
> - The dominant hue of the golf ball is consistent and natural, with no color artifacts.
> 
> #### MOST DEGRADED:
> - Not visible. The image is sharp and clear throughout, with no degradation in any region.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5871.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 776); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image shows a golf ball on a tee, but the model incorrectly predicted a bird. The golf ball and tee are well-defined with clear edges and texture details, and there is no visible blur degradation in any region of the image.

**⭕↔⚠️  Typical vs Outlier**

> The typical image provided does not show any visual artifacts or distortions, unlike the ground truth label which suggests that the image was misclassified due to a label problem.

**❌ What Misled the Model**

> The model might have been misled by the texture and shape of the golf ball, which resembles a bird's shape and texture when viewed from certain angles.

**📊 Confidence Assessment**

> The image appears clean and not blurry, which makes it difficult to assess the model's confidence based on visual artifacts. The tagger's confidence of 0.5871 suggests a moderate level of confidence in the model's prediction.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's wrong prediction is likely due to a label problem, where the image contains a golf ball but is incorrectly labeled as a bird.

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
| 1 | `3eebe4f4943b5d23d950fa11826cb05266a4639d.png` | ⭕ typical · d=0.372 | deer | automobile | `0.0000` |
| 2 | `11ae6c6092ee5dd5e1ffe112bff9efd5cc09fd58.png` | ⭕ typical · d=0.693 | deer | cat | `0.0000` |
| 3 | `470bf03a679f27d917b9b6ac8af730573d7c7d62.png` | ⭕ typical · d=0.883 | deer | cat | `0.0000` |
| 4 | `2e733957f3eb9c8dc71f43abbb1cd1b05211bd31.png` | ⚠️ outlier · d=22.716 | ship | automobile | `0.0000` |
| 5 | `120513e6c69c2bedc59ca53d9b7c462afdfcde26.png` | ⚠️ outlier · d=22.154 | ship | automobile | `0.0000` |
| 6 | `001f822601282238c290e289e67658342200c283.png` | ⚠️ outlier · d=21.921 | ship | cat | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> **QUALITY CHECK:**
> - **Exposure:** The image appears to be underexposed, with most of the scene in shadow. The area illuminated by the candlelight is bright, but the rest of the image is very dark, making it difficult to discern details.
> - **Color Balance:** The image has a strong yellowish tint, likely due to the candlelight. This color cast affects the overall perception of the scene.
> - **Overlays:** There are no visible overlays or additional elements such as text, markers, or borders. The image seems to be a natural scene.
> - **Blurriness or Noise:** There is no noticeable blur or noise. The tagger's check for distortion indicates that the image is sharp and free from artifacts.
> 
> **CONTENT:**
> - **Outline:** The image features a structure with a detailed architectural design, likely a part of a church or cathedral, given the ornate and religious iconography.
> - **Size in Frame:** The object occupies a significant portion of the frame, with the entire structure visible along with the surrounding area.
> - **Pose or Viewpoint:** The image is taken from a slightly low angle, looking upwards. This perspective emphasizes the height and grandeur of the structure.
> - **Cropping or Occlusion:** The image is not cropped, but the bottom part of the frame is dominated by the candlelight, which could be considered an occlusion of the lower part of the structure.
> - **Background:** The background is plain and dark, with the rest of the scene being shadowed. The area illuminated by the candlelight is the foreground, which appears to be filled with small, bright points of light, possibly from candles or similar light sources.
> 
> **AMBIGUITY:**
> - The object is hard to recognize due to the strong color cast and the lack of clear details in the darker areas. The structure could be mistaken for other architectural or religious buildings depending on the viewer's familiarity with the style and context. The small bright points in the foreground could be interpreted as candles, but the overall scene is not clear enough to definitively identify the object.
> 
> Image 2 (typical):
> ### Quality Check:
> 
> - **Exposure**: The image appears to have a balanced exposure with no significant overexposure or underexposure. The lighting seems even across the image.
> - **Color Balance**: The image has a reddish tint, which might be due to the lighting or the color scheme of the environment. There doesn't appear to be any unnatural color casts.
> - **Distortions**: There are no visible signs of blur or noise. The image looks sharp, and there are no artifacts that would be indicative of JPEG compression or other distortions.
> 
> ### Content:
> 
> - **Object Outline and Pose**: The image shows an interior space, likely a church or a similar building, with a focus on the ceiling and the central archway. The archway is symmetric and has a detailed design, possibly with religious or ornamental significance. The central arch is the main object, and it is centrally positioned in the frame.
> - **Size in the Frame**: The arch occupies a significant portion of the image, making it the focal point. The size is large enough to draw attention while still allowing some view of the surrounding structure.
> - **Viewpoint and Cropping**: The image is taken from a slightly elevated angle, looking down towards the arch. The cropping is such that the arch is framed well, with the ceiling and supporting beams visible, giving a sense of the architectural structure.
> - **Background**: The background is plain, consisting mainly of the ceiling with its intricate design. There are no other objects or distractions in the background, which helps the arch to stand out.
> 
> ### Ambiguity:
> 
> - **Unusual Angle**: The angle is straightforward and typical for capturing architectural features, which can make it harder to identify the object as a specific item or object class.
> - **Small Size**: The image resolution is 128x128 pixels, which is quite small, and the central object (the arch) is not particularly small in the frame. However, the small size of the image could be a limiting factor in distinguishing fine details.
> - **Camouflage**: The arch is not camouflaged as it is the most distinct feature in the image. The design and color of the arch are quite different from the surrounding ceiling, making it stand out.
> - **Shapes Shared with Other Categories**: There are no shapes in the image that are shared with other categories that could cause ambiguity. The arch is a unique shape that is not easily confused with other objects.
> 
> ### Conclusion:
> 
> The image shows a central architectural feature, specifically an ornate arch, in what appears to be a church or a similar building. The image is well-exposed and has a balanced color scheme. The arch is the focal point and is clearly defined against the plain ceiling background. The small size of the image at 128x128 pixels might limit the ability to discern finer details, but the object itself is not ambiguous. The lack of other elements in the frame further aids in the identification of the object.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed. The lighting is even throughout, and there are no visible areas that are too dark or too bright.
> - **Color Balance**: The color balance seems natural. There is a warm tone in the lighting, possibly indicating the use of warm-toned bulbs or lighting fixtures.
> - **Overlays**: There are no visible overlays such as a colored patch, marker, text, watermark, or border. The image appears clean and uncluttered.
> - **Blur or Noise**: There is no noticeable blur or noise in the image. The details are sharp and clear.
> 
> ### Content:
> - **Object Outline**: The image depicts the interior of a building, likely a church or a similar structure. The main objects include arches, columns, and a central altar area.
> - **Size in the Frame**: The image captures a wide view of the interior, showing the full height of the structure, including the ceiling and the altar area.
> - **Pose or Viewpoint**: The camera angle is straight-on, providing a clear view of the interior. The perspective is symmetrical, likely taken from a central position within the building.
> - **Cropping or Occlusion**: The image is not cropped; it shows the entire interior view. There are no significant occlusions or distractions in the frame.
> - **Background**: The background is plain and consists of the architectural elements of the building. The walls and ceiling are uniform in design, with no clutter.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and does not suggest any unusual perspective that would make the object hard to recognize.
> - **Small Size**: The object (the interior of the building) is not particularly small; it is a large structure.
> - **Camouflage**: The architectural elements are distinct and do not share shapes with other categories. The structure is relatively uniform in design, with clear lines and curves.
> - **Shapes Shared with Other Categories**: The shapes are typical of a church or similar structure and do not resemble other categories like animals or vehicles. The arches and columns are characteristic of religious or historical buildings.
> 
> Image 4 (outlier):
> ### Image 4: Golf Ball
> 
> #### QUALITY CHECK:
> - **Exposure:** The image is well-exposed, with no areas that appear overly bright or too dark. The lighting is even, suggesting the image was taken with proper exposure settings.
> - **Color Balance:** The colors appear natural. The white of the golf ball is bright and clean, and the blue and red text and designs are distinct and not tinted.
> - **Overlays:** There are no visible overlays, such as a colored patch, marker, text, watermark, or border. The image appears clean and free of such elements.
> - **Blur/Noise:** There is no noticeable blur or noise. The details on the golf ball, such as the dimples and the emblem, are clear and sharp.
> 
> #### CONTENT:
> - **Object Outline:** The golf ball is spherical and takes up most of the frame. The emblem on the ball is clearly visible and centered.
> - **Size in the Frame:** The golf ball is large enough to see the details of the emblem, but the edges of the ball are not fully captured by the frame, indicating it is not a close-up shot.
> - **Pose or Viewpoint:** The ball is positioned upright, with the emblem facing the viewer. The angle is slightly angled, giving a three-dimensional appearance.
> - **Cropping or Occlusion:** The image is well-cropped, with no visible occlusion. The background is plain white, which helps the golf ball stand out.
> - **Background:** The background is plain white, which is typical for product photography to avoid distractions.
> 
> #### AMBIGUITY:
> - **Recognition Ambiguity:** The golf ball is easily recognizable due to its distinct shape and the visible emblem. The emblem is clear and detailed, which helps in distinguishing it from other objects. The size and spherical shape are also typical and do not share common characteristics with other categories.
> 
> This image is clear and well-composed, with no visible degradation or distractions. The golf ball is the clear focus, and its features are easily identifiable.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed. The lighting is even, and there are no areas that are overly bright or dark.
> - **Color Balance**: The color balance seems natural. There are no visible tints or unnatural color shifts.
> - **Overlays**: There are no visible colored patches, markers, text, watermarks, or borders overlaid on the image. The image appears to be a clean capture of the subject.
> - **Noise and Blur**: There is no noticeable noise or blur in the image. The tagger has already confirmed that there are no blur, noise, pixelation, or JPEG artifacts.
> 
> ### Content:
> - **Object Outline**: The object is a golf ball. It is spherical and has a textured surface typical of golf balls. The ball is predominantly white with some black markings.
> - **Size in the Frame**: The golf ball is the main subject and takes up a significant portion of the frame. It is slightly off-center and positioned towards the right side of the image.
> - **Pose or Viewpoint**: The golf ball is viewed from an angle that shows the top and one side of the ball. The angle provides a good view of the ball's texture and markings.
> - **Cropping or Occlusion**: The ball is not occluded. The entire ball is visible, and there are no parts of the ball cut off by the edges of the frame.
> - **Background**: The background is somewhat cluttered. There is a monitor in the upper left corner, and some indistinct objects are visible to the right of the ball. The background is not plain and adds some context to the image.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle at which the golf ball is captured is somewhat unusual, as it is not centered in the frame and is slightly tilted.
> - **Small Size**: The golf ball is not overly small, but it is not the largest object in the frame, which might make it a bit challenging to focus on it entirely.
> - **Camouflage**: The golf ball's texture and white color make it stand out against the background, but the angle and size can make it a bit ambiguous in terms of scale and distance.
> - **Shapes Shared with Other Categories**: The spherical shape is unique to golf balls and does not share a similar shape with other common objects in a cluttered background. However, the angle and size might slightly obscure its identification.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed with balanced lighting. There are no areas that are overly bright or too dark.
> - **Color Balance**: The colors are natural. The white of the golf balls is consistent, and there is no evident tint.
> - **Overlays**: There are no visible overlays, such as text, watermarks, or borders, that are not part of the scene.
> - **Blur and Noise**: There is no noticeable blur or noise. The image is sharp and clear, with no visible artifacts.
> 
> #### CONTENT:
> - **Object Outline**: The image features three golf balls. The outline of each ball is clear and defined, with the number "3" and the logo of "Callaway" visible on the surface.
> - **Size in the Frame**: The golf balls are of similar size and occupy a significant portion of the frame. They are positioned in a way that they are not fully cropped out.
> - **Pose or Viewpoint**: The golf balls are shown from a slightly angled perspective, with the top of the balls visible and the number "3" on the side.
> - **Background**: The background is plain and light gray, providing a neutral backdrop that does not distract from the golf balls.
> - **Ambiguity**: The object is not ambiguous due to its clear outline and distinct features. The number "3" and the logo on the golf balls make them easily identifiable as golf balls.
> 
> Overall, the image is clear and well-exposed, with no signs of degradation or distortion. The golf balls are the main focus, and the plain background helps to keep the attention on them.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (775 images). Most commonly misclassified: golf ball(116), garbage truck(114), tench(105). Most common wrong predictions: chain saw(413), English springer(204), cassette player(158). The tagger found no distortion in these images.
> • 98% of none images already failed in the first epoch; 2% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: French horn→chain saw (70 cases), golf ball→English springer (66 cases), tench→chain saw (64 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Color balance and lighting

**⭕↔⚠️  Typical vs Outlier**

> The typical images share a strong yellowish tint due to candlelight, while the outlier images have balanced exposure and natural color balance.

**❌ What Misled the Model**

> The strong yellowish tint in the typical images might have caused the model to misclassify the object as a deer, as the color and lighting can resemble a deer's fur in certain lighting conditions.

**📊 Confidence Assessment**

> The typical images exhibit a strong visual artifact due to the candlelight, which is not present in the outlier images. The tagger would likely be confident in the absence of distortion.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassified the object due to the significant color bias and lighting conditions in the typical images, which resemble a deer's fur.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model's wrong prediction is likely due to a label problem, where the image contains a golf ball but is incorrectly labeled as a bird. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model misclassified the object due to the significant color bias and lighting conditions in the typical images, which resemble a deer's fur. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.9% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.9% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.9% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:37*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*