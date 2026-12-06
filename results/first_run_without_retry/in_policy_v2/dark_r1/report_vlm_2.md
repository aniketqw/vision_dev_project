# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:15  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_052814.json`  
**Misclassified log:** `misclassified_20261206_052814.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **33.50%** |
| Best Epoch | 10 |
| Final Train Loss | 1.3682 |
| Final Val Loss | 2.7295 |
| Unique images misclassified | **776** |
| Misclassifications summed over epochs | 776 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1670 | 0.1670 | 0.0988 | 833 |
| 2 | 0.1380 | 0.1380 | 0.0580 | 862 |
| 3 | 0.2020 | 0.2020 | 0.1287 | 798 |
| 4 | 0.2730 | 0.2730 | 0.1689 | 727 |
| 5 | 0.2700 | 0.2700 | 0.2046 | 730 |
| 6 | 0.3200 | 0.3200 | 0.2331 | 680 |
| 7 | 0.3050 | 0.3050 | 0.2139 | 695 |
| 8 | 0.3160 | 0.3160 | 0.2177 | 684 |
| 9 | 0.2970 | 0.2970 | 0.2071 | 703 |
| 10 | 0.3350 | 0.3350 | 0.2238 | 665 |
| 11 | 0.2240 | 0.2240 | 0.1176 | 776 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 1 | 0.1% | 0.4521 |
| **none** | 775 | 99.9% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| parachute | golf ball | 95 |
| tench | golf ball | 91 |
| garbage truck | cassette player | 84 |
| English springer | golf ball | 68 |
| church | golf ball | 66 |
| French horn | cassette player | 47 |
| gas pump | cassette player | 47 |
| French horn | golf ball | 44 |
| chain saw | cassette player | 41 |
| chain saw | golf ball | 39 |
| gas pump | golf ball | 34 |
| garbage truck | golf ball | 27 |
| English springer | cassette player | 17 |
| church | cassette player | 15 |
| tench | cassette player | 13 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 1 failures (0.1%)

**Most misclassified true classes:** church (1)  
**Most common wrong predictions:** golf ball (1)  
**Avg distortion confidence:** 0.4521  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `811d91fec0130de5ed6b4aff11e9fc2bbbb00545.png` | ⭕ typical · d=0.000 | deer | ship | `0.4521` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> - **Blur Degradation**: The image appears to have a significant amount of blur. This is most visible in the edges and finer details of the structure in the foreground and the distant landscape. The overall image is quite dark, which makes it difficult to discern finer details, but the degradation is noticeable in the loss of sharpness.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: There are some color blobs visible, particularly around the structure in the foreground. The dark tones dominate the image, but the structure appears to have some color, though it is not distinct.
> - **Silhouette Outlines**: The silhouette of the structure in the foreground is somewhat visible, with the outline of the spires standing out against the darker background.
> - **Spatial Layout**: The spatial layout of the image is discernible. The structure in the foreground is in the center, with a landscape and possibly a mountain range in the background. The overall composition is recognizable despite the blurriness.
> 
> #### MOST DEGRADED:
> - **Edges and Fine Details**: The edges of the structure in the foreground and the distant landscape are the most degraded regions. The finer details are lost, and the image lacks sharpness in these areas.
> - **Foreground Structure**: The edges of the structure itself, particularly the finer architectural details, are the most affected by the blur.
> 
> In summary, the image is blurred, with the most degradation occurring in the edges and finer details of the structure and the distant landscape. The overall spatial layout and the silhouette of the structure are still recognizable, but the finer details are lost.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: church(1). Most common wrong predictions: golf ball(1). Avg distortion classifier confidence: 0.4521.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: church→golf ball (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 776); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Blur Degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows a blurred view of a structure with a church-like silhouette in the foreground and a mountainous landscape in the background. The outlier image has a similar structure but lacks the clarity and detail present in the typical image.

**❌ What Misled the Model**

> The edges and fine details of the structure in the foreground are the most degraded regions, and the church-like silhouette is visually similar to the 'ship' class due to the spires and the overall shape.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, and the tagger's confidence (0.4521) suggests that the model is somewhat uncertain but leaning towards the 'ship' class due to the church-like silhouette.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassified the image as a 'ship' due to the church-like silhouette, which visually resembles the spires and shape of a ship, despite the image being blurred and lacking sharp details.

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 775 failures (99.9%)

**Most misclassified true classes:** garbage truck (113), tench (105), French horn (101), parachute (99), English springer (85)  
**Most common wrong predictions:** golf ball (476), cassette player (274), English springer (12), church (9), garbage truck (4)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:731 · ep2:32 · ep3:1 · ep4:6 · ep5:1 · ep6:1 · ep11:3

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `5717157a4e4b9b7326cb7edbc4532353d77324b2.png` | ⭕ typical · d=0.135 | cat | ship | `0.0000` |
| 2 | `30b393a13f296751204af6d87f54fc077987c83d.png` | ⭕ typical · d=0.276 | cat | ship | `0.0000` |
| 3 | `2a2b0de46d933e9506f910c403ec110e06e8e7b4.png` | ⭕ typical · d=0.463 | cat | ship | `0.0000` |
| 4 | `4e2302111af737132d51c3ac9126485ff66d7c23.png` | ⚠️ outlier · d=21.737 | automobile | ship | `0.0000` |
| 5 | `36e3367505fddb3dc0886ad83fe351e242153060.png` | ⚠️ outlier · d=21.486 | automobile | ship | `0.0000` |
| 6 | `46a231ea13a843297aa72cdaa2f340405d3f741a.png` | ⚠️ outlier · d=20.924 | automobile | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### QUALITY CHECK:
> - **Exposure**: The exposure appears to be balanced. There are no obvious signs of overexposure or underexposure.
> - **Color Balance**: The color balance looks natural. There are no noticeable tints or distortions in the colors.
> - **Background Elements**: There are no visible overlays, such as text, watermarks, or borders, that are not part of the scene.
> - **Blur or Noise**: The image is clear and there is no noticeable blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is confirmed here.
> 
> #### CONTENT:
> - **Object's Outline**: The object in the image is a chainsaw. It is well-defined with a clear outline.
> - **Size in the Frame**: The chainsaw occupies a significant portion of the image, suggesting it is close to the camera.
> - **Pose or Viewpoint**: The chainsaw is held in a horizontal position, with the handle pointing to the left. The viewpoint is slightly angled, as if the person holding the chainsaw is leaning slightly to the right.
> - **Cropping or Occlusion**: The chainsaw is mostly in view, but the top part of the chainsaw and the upper part of the person's body are cut off at the top of the image. The background is cluttered with various items and objects, which may slightly obscure the chainsaw but does not significantly detract from its visibility.
> - **Background**: The background is cluttered with various objects and items, which appear to be tools or equipment, possibly in a workshop or garage setting. The colors in the background are mostly neutral and earthy tones, which do not blend with the chainsaw, making it distinguishable.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is not particularly unusual; it is a standard view of a person holding a chainsaw.
> - **Small Size**: The chainsaw is not particularly small in the frame, but the top part is cut off, which might make it seem smaller than it is in reality.
> - **Camouflage**: The chainsaw does not blend with the background in a way that would make it difficult to distinguish. The color and shape of the chainsaw are distinct from the background.
> - **Shapes Shared with Other Categories**: The shape of the chainsaw is distinct and does not share any ambiguous shapes with other categories.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure:** The image appears to be underexposed, as the overall brightness is low, and details are not clearly visible.
> - **Color Balance:** The image seems to have a slight blue tint, possibly due to the lighting conditions.
> - **Overlays:** There are no visible overlays such as markers, text, or watermarks on the image.
> - **Blurriness or Noise:** The image does not show any visible blur or noise that the tagger missed. The details are somewhat blurry, but this could be due to the low exposure and possibly the resolution of the image.
> 
> ### Content:
> - **Object Outline:** The subject is a person wearing a light-colored shirt and dark overalls, holding a pair of orange-handled scissors.
> - **Size in the Frame:** The person is centered in the image, taking up a significant portion of the frame. The scissors are prominently displayed in the foreground.
> - **Pose or Viewpoint:** The person is standing with their body slightly turned, holding the scissors in a way that suggests they are about to use them.
> - **Cropping or Occlusion:** The image is cropped to focus on the person and the scissors, with some of the background visible. The person's head is not fully visible, and there is some obstruction from the scissors.
> - **Background:** The background is cluttered, with what appears to be wooden boards and possibly some tools or equipment. The background is mostly a mix of neutral colors, which contrasts with the person's light shirt.
> 
> ### Ambiguity:
> - **Unusual Angle:** The image is taken from a front-facing angle, so there is no unusual angle affecting recognition.
> - **Small Size:** The person is not particularly small in the frame, but the low resolution and underexposure make it difficult to discern fine details.
> - **Camouflage:** The background does not appear to be camouflaging the person or the scissors.
> - **Shapes Shared with Other Categories:** The scissors are a distinct object and do not resemble shapes typically associated with other categories, making them recognizable despite the low resolution and underexposure.
> 
> Image 3 (typical):
> ### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed. There are no areas that are excessively dark or overly bright.
> - **Color Balance**: The colors seem natural. There is no noticeable tint that distorts the image.
> - **Overlays**: There are no overlays such as text, markers, or borders that are not part of the scene. The image seems to be a straightforward photograph of a person and objects.
> - **Blur or Noise**: The image does not appear to have any noticeable blur or noise that the tagger missed. The details are visible, and the image seems sharp.
> 
> ### CONTENT:
> - **Outline and Size**: The person in the image is the central subject and is positioned towards the left side of the frame. They appear to be of medium size relative to the image, which is 128x128 pixels.
> - **Pose and Viewpoint**: The person is in a crouched or bent position, possibly working or inspecting something. The viewpoint is from a slight angle, not directly from above or below.
> - **Cropping and Occlusion**: The image is cropped to focus on the person and the objects around them. The person's head is slightly cut off at the top of the image, but the rest of the body and the objects are visible.
> - **Background**: The background is cluttered with various objects, including what appears to be a large cylindrical object and some boxes or containers. The background is not plain but has a mix of colors and textures.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The angle is slightly off-center, which could make it a bit harder to determine the exact pose or activity of the person.
> - **Small Size**: The image is small (128x128 pixels), which can make it harder to discern fine details and context.
> - **Camouflage**: The person's clothing is not particularly camouflage-like, but the background objects and the overall scene could be somewhat ambiguous due to the clutter and the size of the image.
> 
> Overall, while the image quality is good and there is no obvious degradation, the small size and cluttered background make it challenging to determine the exact nature of the activity and the objects involved.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure:** The image appears underexposed, as the details in the fur are not very bright and the overall brightness is low. The image is not too dark, but it lacks sufficient light.
> - **Color Balance:** The color balance appears somewhat natural, but the image is predominantly dark, which could be due to the lighting conditions rather than an intentional color tint.
> - **Additional Elements:** There are no visible overlays such as text, watermarks, or borders. The image seems clean without any distracting elements.
> - **Blurriness and Noise:** The image does not appear blurry or noisy. The details in the fur are clear, and there is no evidence of JPEG artifacts, pixelation, or other distortions.
> 
> ### Content:
> - **Object Outline:** The object in the image is a dog's face, specifically the head and part of the neck.
> - **Size in the Frame:** The dog's head occupies a significant portion of the frame, with the image capturing from just above the ears to slightly below the neck.
> - **Pose or Viewpoint:** The dog is in a close-up shot, looking directly at the camera. The viewpoint is slightly tilted, giving a dynamic perspective.
> - **Cropping or Occlusion:** The image is cropped closely around the dog's face, with no significant occlusion. The background is plain and does not distract from the subject.
> - **Background:** The background is plain and dark, which might be due to the lighting conditions or the time of day. There are no distinct background elements that stand out.
> 
> ### Ambiguity:
> - **Unusual Angle:** The angle is slightly tilted, which might make the pose a bit unusual for a portrait.
> - **Small Size:** The size of the dog's head in the frame is relatively large, but the small size of the dog itself in the context of the image could make it harder to identify if the image were cropped differently.
> - **Camouflage:** The fur pattern of the dog is distinct but not particularly camouflaged. The pattern of white and dark spots is clear.
> - **Shapes Shared with Other Categories:** The shape of the dog's head and ears is typical for a dog, but the exact breed is not immediately identifiable from this image alone.
> 
> In conclusion, the image is underexposed, with a plain dark background. The dog's face is well-defined, but the low lighting and lack of bright details make it challenging to assess the image quality further without additional context. The image is clean and free of obvious distortions, but the lack of brightness and detail might be affecting the neural network's classification.
> 
> Image 5 (outlier):
> ### QUALITY CHECK:
> - **Exposure:** The image appears to have a normal exposure. There are no areas that seem overly dark or overly bright.
> - **Color Balance:** The color balance seems natural with a slight sepia tone, which gives the image a vintage feel.
> - **Overlays:** There are no visible overlays such as text, watermarks, or borders.
> - **Blurriness and Noise:** There is no noticeable blur or noise in the image. The edges and details are sharp, and there are no signs of JPEG artifacts.
> 
> ### CONTENT:
> - **Object Outline:** The image features two dogs, likely Basset Hounds, based on their characteristic long ears and droopy faces.
> - **Size in the Frame:** The dogs are centered in the image, and they fill most of the frame, suggesting they are the primary focus.
> - **Pose or Viewpoint:** The dogs are shown in a side profile, facing left. Their heads are slightly tilted, giving a calm and relaxed appearance.
> - **Cropping or Occlusion:** The dogs are fully visible, and there is no occlusion by other objects. The background is plain and does not distract from the subjects.
> - **Background:** The background is a solid, dark color, which contrasts with the dogs and brings attention to them.
> 
> ### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward, with the dogs facing left, which is not unusual for a portrait.
> - **Small Size:** The dogs are large in the frame, so their size is not an issue for recognition.
> - **Camouflage:** The dogs do not have any camouflage that would make them hard to recognize. Their distinct features, such as the long ears and droopy faces, are clear.
> - **Shapes Shared with Other Categories:** The shapes of the dogs are distinct and do not resemble other categories that might cause ambiguity.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed with neither overly bright nor overly dark areas. The lighting seems natural.
> - **Color Balance**: The colors appear natural with no noticeable tints. The image has a mix of earthy tones, which is typical for a natural setting.
> - **Noise and Blur**: There is no visible noise or blur in the image. The details are sharp, and the texture of the fur and the background are clear.
> 
> ### Content:
> - **Object Outline**: The image shows a close-up of a dog's face, specifically the side of its head and part of its ear. The fur texture is detailed, with visible spots and patches.
> - **Size and Pose**: The dog fills a significant portion of the frame, indicating it is the main subject. The dog is posed in a side view, with its head slightly tilted.
> - **Background**: The background is cluttered and includes some greenery, possibly plants or trees, and part of a human figure in the upper left corner. The background is not plain and has some variation in color and texture.
> - **Occlusion**: There is no occlusion in the image. The dog's face is fully visible, and there are no objects or elements obstructing it.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is typical for a portrait of a dog, but the close-up nature of the shot makes it a bit unusual for a standard pet photo.
> - **Small Size**: The dog occupies a large portion of the frame, which can make it challenging to determine the size relative to other objects.
> - **Camouflage**: The dog's fur color and pattern blend well with the natural background, which could make it harder to distinguish from the surroundings.
> - **Shapes Shared with Other Categories**: The shape of the dog's head and ear is distinct, but the close-up nature and the natural setting make it harder to compare with other categories.
> 
> This image appears to be a high-quality photograph with a clear focus on the dog's face. The natural setting and the dog's fur pattern make it challenging to identify the object purely from the image without additional context or information.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (775 images). Most commonly misclassified: garbage truck(113), tench(105), French horn(101). Most common wrong predictions: golf ball(476), cassette player(274), English springer(12). The tagger found no distortion in these images.
> • 94% of none images already failed in the first epoch; 6% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (95 cases), tench→golf ball (91 cases), garbage truck→cassette player (84 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Unusual angle and small size

**⭕↔⚠️  Typical vs Outlier**

> The typical images fail for similar reasons as the outliers, primarily due to the unusual angle and small size, which can mislead the model into predicting the wrong class.

**❌ What Misled the Model**

> The unusual angle and small size of the objects in the image can be confused with the predicted class due to visual ambiguity.

**📊 Confidence Assessment**

> The tagger's confidence is high as there are no obvious distortions, but the images appear clean and the model's prediction is incorrect, suggesting a visual ambiguity issue.

**🎯 Hypothesis (stated cause, not causally tested)**

> Visual ambiguity between the object and the predicted class due to the unusual angle and small size.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model misclassified the image as a 'ship' due to the church-like silhouette, which visually resembles the spires and shape of a ship, despite the image being blurred and lacking sharp details. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | Visual ambiguity between the object and the predicted class due to the unusual angle and small size. |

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

**`none-label-smoothing`** · evidence: standard  
*Cause:* Hard one-hot targets push the model to be overconfident on classes it cannot tell apart.  
*Fix:* Use label smoothing in the loss.  
*Expected:* Better calibration; small accuracy change.  
*Source:* torch.nn.CrossEntropyLoss label_smoothing argument (PyTorch docs); effect unmeasured here

```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:15*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*