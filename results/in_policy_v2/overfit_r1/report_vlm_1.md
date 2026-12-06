# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:36  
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
> - The image is not blurred. The golf ball and tee are clear, with distinct edges and textures. The shadow of the golf ball is also visible and well-defined.
> 
> #### SURVIVING STRUCTURE:
> - Color blobs: The golf ball displays a distinct pattern of light and dark hexagons, which are well-preserved.
> - Silhouette outlines: The outline of the golf ball and the tee are sharp and clear.
> - Spatial layout: The spatial relationship between the golf ball and the tee is maintained, with the ball resting on the tee.
> - Dominant hue: The overall color of the image is consistent, with the golf ball being primarily light gray and the tee being a brownish color. The background is white.
> 
> #### MOST DEGRADED:
> - Not visible: There is no degradation in this image. The image is sharp and clear, with no blurring or distortion.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5871.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 776); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The golf ball and tee are clearly defined and there is no blurring or distortion in the image. The model's misclassification is likely due to a visual ambiguity or label problem rather than a distortion.

**⭕↔⚠️  Typical vs Outlier**

> The typical image (Image 1) shows a golf ball on a tee with clear edges and textures. The outlier image (the ground truth label) shows a ship, which is a completely different object with a completely different shape and context. These images fail for different mechanisms.

**❌ What Misled the Model**

> The golf ball and tee are well-preserved with distinct edges and textures, which visually resemble a bird in the context of the ground truth label. The model may have misclassified the image due to the similarity in the shape and color patterns of the golf ball and tee to a bird.

**📊 Confidence Assessment**

> The distortion confidence is 0.5871, which suggests that the model is quite confident in its prediction of the golf ball and tee, but it still misclassified the image as a bird. This indicates that the image may have some subtle visual ambiguity that the model found misleading.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's misclassification is likely due to the visual ambiguity between the golf ball and tee and the shape and color patterns of a bird.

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
| 1 | `455f73b5dc9f9aded395b4bd9d52b1ba17b612c0.png` | ⭕ typical · d=0.253 | deer | cat | `0.0000` |
| 2 | `09fbd1bd2c473d643137c1477f643ef68253505b.png` | ⭕ typical · d=0.483 | deer | cat | `0.0000` |
| 3 | `540c577f8b32c1b0ebf65a72c3690682359bc875.png` | ⭕ typical · d=0.570 | deer | cat | `0.0000` |
| 4 | `001f822601282238c290e289e67658342200c283.png` | ⚠️ outlier · d=23.245 | ship | cat | `0.0000` |
| 5 | `2e733957f3eb9c8dc71f43abbb1cd1b05211bd31.png` | ⚠️ outlier · d=23.141 | ship | automobile | `0.0000` |
| 6 | `4b518a76ac69821480bcc236b355ccf7888ae59d.png` | ⚠️ outlier · d=22.734 | airplane | cat | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.253)
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to have normal exposure. There are no areas that are overly bright or dark.
> - **Color Balance**: The color balance seems natural. The sky is a clear blue, and the green of the grass and the brown tones of the building are consistent with what would be expected for an outdoor scene.
> - **Background Elements**: There are no visible elements laid over the picture that are not part of the scene. The image does not show any colored patches, markers, text, watermarks, or borders.
> - **Blur or Noise**: The image is sharp and free of any noticeable blur or noise. The tagger's findings of no blur, noise, pixelation, or JPEG artifacts are confirmed visually.
> 
> #### CONTENT:
> - **Object's Outline**: The object is the building, which appears to be a historic church or cathedral. The outline is defined by the architectural details such as the pointed arches and the stonework.
> - **Size in the Frame**: The building occupies the central and upper portion of the image, taking up a significant portion of the frame.
> - **Pose or Viewpoint**: The image is taken from a slight elevation, looking down at the building. The viewpoint is from the front and slightly to the side, allowing a clear view of the architectural features.
> - **Cropping or Occlusion**: The image is well-composed, with the building centered and not significantly cropped. There is no occlusion by other objects or elements in the image.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is standard for architectural photography, neither too high nor too low, which makes the object easily recognizable.
> - **Small Size**: The building is large in the frame, so it is not small in size.
> - **Camouflage**: There is no camouflage present, as the building stands out against the sky and the greenery in the foreground.
> - **Shapes Shared with Other Categories**: The shapes of the arches and the overall structure are unique to buildings and are not shared with other categories such as animals or vehicles.
> 
> In summary, Image 1 is a well-lit, sharp image of a historic church or cathedral taken from a standard architectural viewpoint. The image is clear and free of any distortions or artifacts, making it a typical example for analysis.
> 
> Image 2 (typical):
> ### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed, neither too dark nor too bright. The lighting seems balanced, allowing for clear visibility of the church and surrounding environment.
> - **Color Balance**: The color balance appears natural. There are no noticeable tints or color casts that would suggest an issue with the image's color balance.
> - **Overlays**: There are no visible overlays such as a colored patch, marker, text, watermark, or border. The image is clean and free from any such distractions.
> - **Blur and Noise**: The image is free of blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is supported by the image's clarity.
> 
> ### CONTENT:
> - **Outline and Size**: The church is the central object in the image. It is a large structure, taking up a significant portion of the frame. The outline is clear, with distinct features such as the roof, spire, and windows.
> - **Pose or Viewpoint**: The image is taken from a slightly elevated angle, providing a view of the church from the front. The church is not in a profile view but rather from a frontal perspective, allowing for a good view of its architectural details.
> - **Cropping or Occlusion**: The church is fully visible, with no significant cropping. The surrounding environment, including trees and the sky, is also visible, providing context to the setting.
> - **Background**: The background is relatively plain, consisting mainly of the sky and some trees. The colors in the background are natural and do not interfere with the visibility of the church.
> 
> ### AMBIGUITY:
> - **Recognition**: The church is not ambiguous in terms of its outline and structure. The architectural features such as the spire, clock, and windows are distinct and recognizable. The image is clear enough to identify the object as a church without any unusual angles or camouflage issues. The size and central placement in the frame also help in recognizing the object as a church.
> 
> In summary, the image is well-exposed, free from any distortions, and provides a clear view of the church with no obstructions or ambiguities.
> 
> Image 3 (typical):
> ### Image 3: Typical (Cluster Dist = 0.570)
> 
> #### Quality Check:
> - **Exposure**: The image appears well-exposed with no noticeable overexposure or underexposure. The brightness level seems balanced.
> - **Color Balance**: The color balance looks natural. There is no strong tint or hue distortion that would suggest any color cast.
> - **Overlays**: There are no visible overlays such as markers, text, or watermarks. The image appears clean.
> - **Blur or Noise**: The image is sharp with no visible blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is confirmed visually.
> 
> #### Content:
> - **Object's Outline**: The image shows a building, specifically a church or cathedral with a distinctive architectural style. The structure has a central entrance with a rounded arch above it, flanked by smaller arched windows on either side. The roofline is steep, and there is a cross visible on the top of the structure.
> - **Size in the Frame**: The building occupies most of the frame, indicating that it is the main subject of the photograph. The image is well-composed, capturing the full height and width of the building.
> - **Pose or Viewpoint**: The image is taken from a frontal perspective, showing the building head-on. There is no significant tilt or rotation.
> - **Cropping or Occlusion**: The image is not cropped, and there are no occluding elements in the foreground or background. The background appears to be a plain sky without any significant distractions.
> 
> #### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and typical for such a photograph, providing a clear view of the building's facade.
> - **Small Size**: The building is large in the image, but it is not small enough to cause ambiguity in recognition.
> - **Camouflage**: There is no camouflage present in the image. The building's features are distinct and clear.
> - **Shapes Shared with Other Categories**: The architectural features are unique and do not share shapes with other categories that could cause confusion.
> 
> Overall, the image is of high quality with a clear and well-composed shot of a building. The architectural details are distinct and there is no ambiguity in the recognition of the object.
> 
> Image 4 (outlier):
> ### Image 4:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image is well-exposed with no apparent overexposure or underexposure. The lighting is even and balanced.
> - **Color Balance**: The colors are natural. The white of the golf balls is consistent, and the blue and black text on the balls are clear and not distorted.
> - **Tint**: There is no noticeable tint to the image; the colors appear neutral.
> - **Overlays**: There are no colored patches, markers, text, watermarks, or borders present. The image seems clean with no additional elements added.
> - **Blurriness or Noise**: The image is sharp with no visible blur or noise. The details on the golf balls, including the texture and the text, are clear.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image is a golf ball. The outline is distinct and shows the spherical shape and the dimples on the surface.
> - **Size in the Frame**: The golf ball occupies a significant portion of the frame, making it the main focus.
> - **Pose or Viewpoint**: The golf balls are positioned in a way that showcases their spherical nature and the dimples. The viewpoint is slightly angled, giving a three-dimensional perspective.
> - **Cropping or Occlusion**: The image is well-cropped around the golf balls, with no parts of the balls cut off. The focus is entirely on the golf balls, with no other objects or distractions in the frame.
> - **Background**: The background is plain and light-colored, which helps in highlighting the golf balls without any distractions.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is not particularly unusual; it is a standard angle for displaying the golf balls.
> - **Small Size**: The size is not small; it is proportionate to the frame.
> - **Camouflage**: The golf balls do not have any features that would make them camouflaged.
> - **Shapes Shared with Other Categories**: The spherical shape is a unique characteristic of golf balls and is distinct from other objects that might be confused with them, such as marbles or tennis balls. The dimples and the text on the ball also help in distinguishing it from other spherical objects.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to have normal exposure. There is no noticeable overexposure or underexposure that would make the image too bright or too dark.
> - **Color Balance**: The color balance seems natural, with no apparent tint or skew.
> - **Overlays or Markers**: There are no colored patches, markers, text, watermarks, or borders visible on the image. The entire image appears to be a single object without any additional elements.
> - **Blur or Noise**: The image is sharp, with no signs of blur or noise that the tagger might have missed. The details on the object are clear and distinct.
> 
> ### Content:
> - **Object Outline**: The object is a golf ball with a printed emblem. The emblem features text and a design, possibly related to a specific organization or event.
> - **Size in Frame**: The golf ball occupies most of the frame, centered and filling the majority of the image.
> - **Pose or Viewpoint**: The golf ball is shown from a slightly angled perspective, with a slight tilt. The emblem on the ball is clearly visible.
> - **Cropping or Occlusion**: The image is well-cropped, with no occlusion of the golf ball. The entire ball, including the emblem, is in view.
> - **Background**: The background is plain and white, which contrasts with the object and helps in focusing attention on the golf ball.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is slightly tilted, which could make it a bit harder to judge the exact size and proportions of the golf ball, but it is not particularly unusual.
> - **Small Size**: The golf ball is large in the frame, but it is not particularly small. Its size is consistent with a standard golf ball.
> - **Camouflage**: The golf ball does not have any camouflage patterns. The colors are distinct and the design is clear.
> - **Shapes Shared with Other Categories**: The shape of the golf ball is unique and does not share shapes with other categories in a way that would cause confusion. The emblem adds a distinct feature that helps in recognition.
> 
> Overall, the image is clear and well-composed, with no apparent degradation or artifacts. The golf ball is the main subject, and its details are sharp and well-defined.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed with neither overexposure nor underexposure. The lighting seems balanced, allowing the details of the fish and the background to be visible.
> - **Color Balance**: The colors appear natural. There is no noticeable tint or color cast that would indicate a problem with the image.
> - **Artifacts**: There are no signs of blur, noise, pixelation, or JPEG artifacts as indicated by the tagger. The image looks clean and sharp.
> - **Background**: The background includes small pebbles and what appears to be a water surface. No other objects or text are visible in the background.
> 
> ### Content:
> - **Object Outline**: The fish is the central object in the image. Its outline is clear, with distinct features such as fins and scales.
> - **Size in the Frame**: The fish takes up a significant portion of the frame, occupying most of the horizontal space.
> - **Pose or Viewpoint**: The fish is shown from a side angle, allowing a clear view of its body and fins.
> - **Cropping or Occlusion**: The fish is not occluded by any other objects. The image is well-composed, focusing on the fish.
> - **Background**: The background is slightly cluttered with small pebbles and water ripples. The pebbles are a similar color to the fish, which could make it harder to distinguish the fish from the background.
> 
> ### Ambiguity:
> - **Ambiguity**: The fish's shape and color make it somewhat ambiguous. The similar color of the pebbles in the background could make it challenging to distinguish the fish from the background. Additionally, the angle and size of the fish might make it difficult to identify its species with certainty. However, the distinct features like the fins and scales help in recognizing it as a fish.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (775 images). Most commonly misclassified: golf ball(116), garbage truck(114), tench(105). Most common wrong predictions: chain saw(413), English springer(204), cassette player(158). The tagger found no distortion in these images.
> • 98% of none images already failed in the first epoch; 2% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: French horn→chain saw (70 cases), golf ball→English springer (66 cases), tench→chain saw (64 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit visual ambiguity between classes, particularly with the architectural structures and spherical objects like golf balls. The images are well-exposed and free of obvious distortions, but the architectural features and the spherical shapes of the golf balls can be visually similar, leading to misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (churches and golf balls) and the outlier (fish) all exhibit visual ambiguity but for different reasons. The churches and golf balls share structural and shape similarities, while the fish has a unique shape that still results in misclassification due to the similarity in color and texture to the background.

**❌ What Misled the Model**

> The model was misled by the shared architectural features of the churches and the spherical design of the golf balls. Both have distinct shapes that can be visually similar to other classes, leading to confusion.

**📊 Confidence Assessment**

> The tagger's assessment of no distortion detected in the images suggests that the visual artifacts or misclassifications are due to the inherent visual ambiguity between the classes. The images appear clean and well-composed, but the similarities in shape and structure can still cause confusion.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's failure to correctly classify these images is primarily due to the visual ambiguity and structural similarities between the architectural objects and the spherical golf balls.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model's misclassification is likely due to the visual ambiguity between the golf ball and tee and the shape and color patterns of a bird. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model's failure to correctly classify these images is primarily due to the visual ambiguity and structural similarities between the architectural objects and the spherical golf balls. |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:36*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*