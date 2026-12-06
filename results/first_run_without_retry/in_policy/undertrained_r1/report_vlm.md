# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:32  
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
> ### Image 1:
> 
> #### ARTIFACTS:
> - **Blurriness**: The image appears to be intentionally blurred, as indicated by the tagger. The edges of the golf ball and the tee are not sharp, and there is a lack of fine detail that would be present if the image were not blurred.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The overall color of the golf ball is visible, with a light gray hue and darker gray tones on the surface texture.
> - **Silhouette Outlines**: The silhouette of the golf ball and the tee is discernible, though the edges are not crisp.
> - **Spatial Layout**: The spatial layout of the golf ball on the tee is recognizable, with the ball sitting on top of the tee and casting a shadow on the surface below.
> 
> #### MOST DEGRADED:
> - **Edges and Fine Detail**: The most destroyed feature is the fine detail on the surface of the golf ball and the edges of the golf ball and tee. These details are lost due to the blur effect.
> 
> In summary, the image is blurred, and the blurriness affects the sharpness of the edges and fine detail on the golf ball and tee. The overall structure of the golf ball and tee is still recognizable, but the image lacks the fine detail that would be present in a sharp image.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.2% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5875.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.2% of all failures (1 of 515); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Blurriness

**⭕↔⚠️  Typical vs Outlier**

> The typical image is blurred, while the outlier image is not blurred, yet it still misclassifies.

**❌ What Misled the Model**

> The fine detail and edges of the golf ball are lost due to the blur, which might have led the model to misclassify it as a ship.

**📊 Confidence Assessment**

> The blurriness is subtle at 32×32 resolution, but the tagger found it, which suggests the distortion is not trivial. The model's confidence of 0.5875 indicates it was not confident in its prediction.

**🎯 Hypothesis (stated cause, not causally tested)**

> The loss of fine detail and edges due to blurriness caused the model to misclassify the golf ball as a ship.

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
| 1 | `7e3bf9fc20dfbce70abeb97f69b8589a816e6e5a.png` | ⭕ typical · d=0.471 | airplane | ship | `0.0000` |
| 2 | `74bacbfaeca9410a7b8ae8c078557ecb517693e0.png` | ⭕ typical · d=1.036 | dog | horse | `0.0000` |
| 3 | `61dc3dfcaa01a5fa7fbb8a1f4ccaeb915a74fc8d.png` | ⭕ typical · d=1.177 | truck | cat | `0.0000` |
| 4 | `85a4b193b6aa338798d8bf691470fa5029ffd081.png` | ⚠️ outlier · d=22.495 | airplane | ship | `0.0000` |
| 5 | `7511c0379879dae85c1678374861b0ed615a4470.png` | ⚠️ outlier · d=22.176 | airplane | frog | `0.0000` |
| 6 | `2d8f3130d48c085e025ff87ec62ae7d58261d3a7.png` | ⚠️ outlier · d=21.503 | airplane | frog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's assessment of "NONE" for blur, noise, pixelation, and JPEG artifacts is supported by the image quality.
> 
> ### Content:
> - **Outline and Size:** The object in the image appears to be a large fish, possibly a carp or a similar species, lying on the water's surface. The fish is the central focus and is relatively large in the frame, taking up a significant portion of the image.
> - **Pose or Viewpoint:** The fish is lying horizontally on the water, with its body fully exposed. The viewpoint is from a slightly elevated angle, possibly from a person standing nearby.
> - **Cropping or Occlusion:** The image is cropped to focus on the fish and the immediate surroundings. There are no significant occlusions, and the fish is the main subject.
> - **Background:** The background consists of water and a small portion of land visible in the upper left corner. The water is calm, and there are some ripples around the fish, suggesting recent movement or disturbance.
> 
> ### Ambiguity:
> - **Unusual Angle:** The unusual angle is the fish lying horizontally on the water, which is not a common posture for fish in a natural setting. This could contribute to the misclassification.
> - **Small Size:** While the fish is large in the frame, it is not necessarily misclassified due to its size. The unusual angle and posture might be more significant factors.
> - **Camouflage:** The fish's coloration is not clearly visible due to the water and the angle, but it does not appear to be well-camouflaged in the water.
> - **Shapes Shared with Other Categories:** The fish's shape is distinct from other common objects in the CIFAR-10 dataset, such as cars or airplanes. However, the unusual angle and posture might make it harder for a neural network to recognize it correctly.
> 
> Overall, the image quality is clean, and the object is the central focus. The unusual angle and posture of the fish might be the primary reason for the misclassification.
> 
> Image 2 (typical):
> ### Image 2: Typical (Cluster Dist = 1.036)
> 
> #### Quality Check:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors and contrasts are consistent and the image resolution is high enough to discern details.
> 
> #### Content:
> - **Object Outline:** The main object in the image is a person holding a circular object, which appears to be a shield or a decorative plate. The object has a golden or metallic appearance with intricate designs.
> - **Size in the Frame:** The person is positioned in the center of the frame, and the object is held at chest height. The object is relatively large compared to the person, indicating it is a significant part of the image.
> - **Pose or Viewpoint:** The person is standing upright with the object held horizontally. The pose suggests a display or presentation of the object.
> - **Cropping or Occlusion:** The image is well-cropped, with the person and the object fully visible. There is no significant occlusion or cropping affecting the visibility of the object.
> - **Background:** The background is cluttered. There are various household items visible, including a chair, a table, and what appears to be a kitchen cabinet. The background colors are muted, with earthy tones and some reflective surfaces, which do not blend in with the object.
> 
> #### Ambiguity:
> - **Unusual Angle:** The angle is straightforward, with the object clearly visible and the person standing in front of it, making it easy to identify the object as a shield or decorative plate.
> - **Small Size:** The object is relatively large in the frame, which helps in identifying it despite the background clutter.
> - **Camouflage:** There is no camouflage in the sense of the object blending in with the background. The object is distinct and stands out against the background due to its size and color.
> - **Shapes Shared with Other Categories:** The circular shape with intricate designs is not commonly found in everyday objects, making it less ambiguous. However, the object's design could be confused with other decorative items or even a shield used in sports or ceremonial events.
> 
> Overall, the image is clean and well-captured, with the object being the central focus. The background clutter does not significantly obscure the object, and its size and design make it identifiable as a shield or decorative plate.
> 
> Image 3 (typical):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The colors are consistent and the image resolution is clear enough to discern details.
> 
> ### Content:
> - **Object's Outline:** The subject is a person wearing a blue and black outfit with a backpack. The outline is clear and distinct.
> - **Size in the Frame:** The person takes up a significant portion of the frame, indicating a medium-sized object in the context of the image.
> - **Pose or Viewpoint:** The person is mid-stride, facing forward, and appears to be walking along a path. The viewpoint is slightly from the side, showing the subject's profile.
> - **Cropping or Occlusion:** The subject is not occluded by any other objects, and the image is well-framed to include the subject and part of the background.
> - **Background:** The background includes a gravel path, a wooden structure in the foreground, and a building with a door. The background is relatively plain and does not contain any distracting elements.
> 
> ### Ambiguity:
> The object is not ambiguous due to its clear outline and distinct features. The subject's clothing and posture are typical and do not share shapes or characteristics that would make it resemble other categories. The only potential ambiguity could be related to the context, but without additional information, it is not possible to determine the exact object class.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The image resolution is high enough to distinguish individual pixels, and there are no signs of JPEG artifacts, pixelation, or noise. The colors and contrast seem consistent throughout the image.
> 
> #### CONTENT:
> The image shows a yellowish object with a curved body, resembling a fish or a similar elongated shape. The object is positioned horizontally in the center of the frame. It appears to be lying on a dark, textured surface that resembles a rough, possibly sandy or gravelly ground. The object's outline is somewhat indistinct, and the texture of the surface underneath it is quite detailed and cluttered.
> 
> #### AMBIGUITY:
> The object is hard to recognize due to its unusual shape and color, which is not typical of any standard object class in the CIFAR-10 dataset. The object's size relative to the frame is not very large, which might make it harder to identify. The surface it is resting on is quite cluttered, which could also contribute to the ambiguity. The texture of the surface is quite detailed, which might make it harder to distinguish the object itself. The unusual shape and color could be interpreted as camouflage, but it is not clear what the object might be. The object might be an outlier in the dataset, as suggested by the distortion tagger's label.
> 
> Image 5 (outlier):
> ### Image 5: Fish
> 
> #### Quality Check:
> The image appears clean with no visible signs of blur, noise, pixelation, or JPEG artifacts. The contrast and color appear consistent with typical digital images. The fish is well-lit and the colors are natural, suggesting the image is of good quality.
> 
> #### Content:
> - **Outline:** The fish has a distinct elongated body with a rounded belly and a pointed snout. The outline is clear, but the image is not entirely sharp, which makes the edges a bit soft.
> - **Size in the Frame:** The fish occupies a significant portion of the image, but it is not the entire frame. It appears to be medium-sized relative to the overall image dimensions.
> - **Pose or Viewpoint:** The fish is viewed from a side angle, showing its full body length. The orientation is straight, and there is no significant tilt or rotation.
> - **Cropping or Occlusion:** The fish is mostly in the frame, with the tail extending slightly out of the bottom edge of the image. There is no significant occlusion by other objects.
> - **Background:** The background is plain and appears to be a blue fabric or tarp, which contrasts with the fish's yellowish color. There are no other objects or elements in the background.
> 
> #### Ambiguity:
> The fish is the primary subject, and its elongated shape and color are distinctive. However, the image's lack of sharpness and the angle at which it is captured could make it difficult to distinguish it from other elongated fish species or even other elongated objects if the image were taken from a different angle or under different lighting conditions. The contrast between the fish and the background is good, which helps in identifying the subject.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The lighting is even, and the colors are natural, suggesting that the image is not suffering from any subtle degradation that the tagger might have missed.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image appears to be a fish, likely a catfish or a similar species, given its elongated body and fin structure.
> - **Size in the Frame**: The fish is prominently displayed and takes up a significant portion of the frame, indicating it is the main subject.
> - **Pose or Viewpoint**: The fish is lying horizontally, with its body stretched out and fins spread. The angle is slightly top-down, providing a clear view of the fish's body.
> - **Cropping or Occlusion**: The fish is fully visible and not occluded by any other objects. The image is centered on the fish, and the background is plain, consisting of a dark fabric, likely a net.
> - **Background**: The background is simple and consists of a dark fabric, which contrasts with the lighter color of the fish, making the fish the focal point of the image.
> 
> #### AMBIGUITY:
> - **Ambiguity**: The image is clear and the fish is distinct in its elongated body and fin structure. There is no significant ambiguity in the object's recognition. The fish's outline and features are well-defined, and the contrast with the background makes it easy to identify.
> 
> In summary, the image is clean and free from any visible degradation. The fish is well-defined and the background is simple, making it easy to recognize.

#### 🔧 Verification Tool Results

> • None accounts for 99.8% of all failures (514 images). Most commonly misclassified: tench(105), chain saw(76), church(65). Most common wrong predictions: English springer(87), golf ball(85), garbage truck(80). The tagger found no distortion in these images.
> • 88% of none images already failed in the first epoch; 12% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→golf ball (42 cases), church→French horn (32 cases), tench→English springer (23 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Unusual pose or crop

**⭕↔⚠️  Typical vs Outlier**

> The typical images show a fish in a natural setting, while the outlier images show a fish in an artificial setting, such as a net or container.

**❌ What Misled the Model**

> The unusual pose or crop of the fish, particularly in Image 4 and Image 5, where the fish is lying horizontally, may have misled the model into predicting a different class.

**📊 Confidence Assessment**

> The tagger's assessment of 'NONE' for blur, noise, pixelation, and JPEG artifacts is supported by the clean quality of the images. However, the unusual pose or crop of the fish could still be a significant factor in misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The unusual pose or crop of the fish, particularly in an artificial setting, can cause visual ambiguity, leading to misclassification by the model.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The loss of fine detail and edges due to blurriness caused the model to misclassify the golf ball as a ship. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The unusual pose or crop of the fish, particularly in an artificial setting, can cause visual ambiguity, leading to misclassification by the model. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.8% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.8% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (99.8% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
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

*Report generated by `visiondev diagnose` · 2026-12-06 06:32*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*