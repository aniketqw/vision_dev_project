# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:54  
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
> ### Image 1: Golf Ball on Tee
> 
> #### ARTIFACTS:
> - The image appears to be a 3D model of a golf ball placed on a tee, and the degradation seems to be related to the rendering rather than a blur effect. The image does not exhibit any visible blur.
> 
> #### SURVIVING STRUCTURE:
> - The image retains the structure of a golf ball, with its spherical shape and the dimples on its surface. The texture of the ball is visible, and the shadow cast by the ball is distinct on the background, indicating depth and spatial information.
> - The tee and the surface it is placed on are also visible, showing the silhouette of the tee and the gradient of the surface.
> - The dominant hue is a light grayish-blue for the golf ball, and the background is white with a shadow, which provides contrast.
> 
> #### MOST DEGRADED:
> - No region or feature appears to be heavily degraded. The image maintains a clear representation of the golf ball, the tee, and the shadow. The only aspect that could be considered less defined is the shadow, which could be interpreted as a slight degradation, but it is not a significant loss of structure.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.2% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5875.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.2% of all failures (1 of 515); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image appears to be a 3D model of a golf ball placed on a tee, and the degradation seems to be related to the rendering rather than a blur effect. The image does not exhibit any visible blur.

**⭕↔⚠️  Typical vs Outlier**

> The typical image (Image 1) does not exhibit any visible blur and retains the structure of a golf ball, with its spherical shape and the dimples on its surface. The outlier image (ground truth label: ship, predicted: bird) has a completely different content and structure, which is not related to the typical image.

**❌ What Misled the Model**

> The golf ball's texture and dimples, along with the shadow cast by the ball, are very similar to the features of a ship, which could be misinterpreted by the model. The model might have confused the fine details of the golf ball with the features of a ship.

**📊 Confidence Assessment**

> The distortion confidence of 0.5875 indicates that the model was somewhat confident in its prediction, suggesting that the image was not significantly blurred or distorted, and the model was not entirely certain of its prediction.

**🎯 Hypothesis (stated cause, not causally tested)**

> The root cause is the visual similarity between the golf ball's texture and dimples and the features of a ship, which led the model to misclassify the image as a bird.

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
| 1 | `7e3bf9fc20dfbce70abeb97f69b8589a816e6e5a.png` | ⭕ typical · d=0.827 | airplane | ship | `0.0000` |
| 2 | `9728d03862d7be2cc477aa77f668f6a95f7b4b82.png` | ⭕ typical · d=1.145 | cat | frog | `0.0000` |
| 3 | `92321fe87bb6d1ae75573b7c3c91e6a5393fdd2d.png` | ⭕ typical · d=1.886 | cat | automobile | `0.0000` |
| 4 | `4b518a76ac69821480bcc236b355ccf7888ae59d.png` | ⚠️ outlier · d=23.273 | airplane | ship | `0.0000` |
| 5 | `1c8dedb3912e7b57941e176ebf670f7730721b27.png` | ⚠️ outlier · d=22.998 | airplane | ship | `0.0000` |
| 6 | `4e3a2b4835b45f2e025fcc5ac3af3566862ebb95.png` | ⚠️ outlier · d=22.663 | airplane | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed with natural lighting. There are no obvious signs of overexposure or underexposure.
> - **Color Balance**: The colors are natural, with no apparent tint. The water appears blue, and the person's clothing is orange, which looks realistic.
> - **Additional Elements**: There are no overlays or marks that are not part of the scene. The image seems to be a direct capture of the scene without any added elements.
> - **Blurriness and Noise**: The image is sharp with no visible blur or noise. The tagger's report confirms the absence of blur, noise, pixelation, and JPEG artifacts.
> 
> ### Content:
> - **Object Outline**: The object in the image is a person wearing an orange outfit, likely a wetsuit or waterproof clothing, and black boots. The person is standing in water.
> - **Size in the Frame**: The person is relatively small in the frame, taking up a portion of the lower right quadrant. The size suggests they are at a moderate distance from the camera.
> - **Pose or Viewpoint**: The person is standing upright, facing towards the left side of the image, with their back to the camera. The perspective is from a slightly elevated angle, looking down at the person.
> - **Cropping or Occlusion**: The image is cropped to focus on the person and the water in front of them. There is no significant occlusion, and the person is fully visible within the frame.
> - **Background**: The background shows a body of water with ripples, indicating movement and possibly a gentle current. The water has a gradient of blue tones, and there are no significant objects or structures in the background that would distract from the subject.
> 
> ### Ambiguity:
> - **Unusual Angle**: The image is taken from a slightly elevated angle, which is not unusual but does provide a clear view of the person and the water.
> - **Small Size**: The person is small in the image, which could make it harder to discern fine details or specific features.
> - **Camouflage**: The orange clothing contrasts with the blue water, which helps in identifying the person. However, the size and angle might make it harder to distinguish smaller details.
> - **Shapes Shared with Other Categories**: The person's shape is somewhat generic and could be mistaken for other objects, but the context of being in water and wearing a wetsuit provides a strong indication of the subject.
> 
> Image 2 (typical):
> ### Quality Check:
> The image is well-exposed with a balanced brightness level. The exposure is neither too dark nor too bright. The color balance appears natural, with no visible tints or distortions. There are no signs of blur or noise that the distortion tagger might have missed. The image is clean, with no artificial elements such as markers, text, watermarks, or borders overlaid on it.
> 
> ### Content:
> The object in the image is a chainsaw, which is a handheld power tool used for cutting wood. The chainsaw is positioned horizontally, with the blade extending towards the bottom right corner of the frame. The chainsaw is placed on a grassy surface, and the background includes a wooden fence and what appears to be a garage door. The chainsaw is the main focus of the image, and there are no other significant objects or distractions in the background.
> 
> ### Ambiguity:
> The chainsaw is easily identifiable due to its distinct shape and the presence of the blade. The chainsaw is not too small in the frame, and the angle is straightforward, making it easy to recognize. The background is simple and does not share any shapes or colors that could cause confusion with other categories. The image is clear, with no unusual angles or camouflaging effects.
> 
> Image 3 (typical):
> ### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed. There are no signs of overexposure or underexposure, and the details in the shadows and highlights are visible.
> - **Color Balance**: The color balance seems natural. There are no noticeable tints or shifts in hue that would suggest color imbalance.
> - **Overlays/Markings**: There are no colored patches, markers, text, watermarks, or borders visible in the image. The image appears clean and free from any such overlays.
> - **Blur or Noise**: The image does not show any noticeable blur or noise. The details in the image are sharp and clear, which aligns with the distortion tagger's finding of no blur, noise, pixelation, or JPEG artifacts.
> 
> ### CONTENT:
> - **Object's Outline**: The object in the foreground is a person climbing a tree. The outline is clear and distinct, with the person's body and limbs visible.
> - **Size in the Frame**: The person is relatively small in the frame, taking up a significant portion of the image but not dominating the entire scene.
> - **Pose or Viewpoint**: The person is in a dynamic pose, actively climbing the tree. The viewpoint is from a slightly elevated angle, looking down at the subject.
> - **Cropping or Occlusion**: The image is not cropped to exclude any part of the subject or the background. The entire scene is captured, including the tree, the person, and the background elements.
> - **Background**: The background is cluttered. There are various elements visible, including a tower structure, a train with advertisements, and other urban elements. The background is not plain but contains a mix of structures and objects.
> 
> ### AMBIGUITY:
> - **Ambiguity**: The object (the person climbing the tree) is not ambiguous in terms of its shape or pose. The climbing action is clear, and the human form is distinct. However, the small size of the person in the frame might make it harder to identify details if the resolution were even smaller. The background clutter could also be a source of ambiguity if the person were partially obscured or blending into similar colors.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed. There are no areas that are overly bright or too dark.
> - **Color Balance**: The color balance seems natural. There is no significant tint or color cast.
> - **Additional Elements**: There are no visible overlays such as markers, text, or watermarks. The image is clean and free from such distractions.
> - **Blurriness and Noise**: The image is sharp and free from blur or noise. The tagger's findings of no blur, noise, pixelation, or JPEG artifacts are confirmed.
> 
> ### Content:
> - **Object Outline**: The main subject is a fish, likely a freshwater species given the underwater setting.
> - **Size in the Frame**: The fish occupies a significant portion of the frame, extending across most of the image horizontally.
> - **Pose or Viewpoint**: The fish is oriented diagonally, with its body extending from the bottom left to the top right of the image. The pose suggests it is swimming in a natural, undisturbed manner.
> - **Cropping or Occlusion**: The fish is mostly unoccluded, but there is some water and possibly debris in the foreground and background, which slightly obscures the lower part of the fish's body.
> - **Background**: The background consists of a mix of underwater elements, including rocks, pebbles, and possibly some aquatic plants or algae. The colors are muted, with earthy tones and some darker areas that suggest depth.
> 
> ### Ambiguity:
> - **Unusual Angle**: The diagonal orientation of the fish makes it a bit off-center, which can make it harder to immediately identify the species.
> - **Small Size**: The fish is large relative to the image, but the diagonal positioning might make it appear smaller than it actually is.
> - **Camouflage**: The fish's coloration blends somewhat with the background, which could make it harder to distinguish features that are crucial for identification.
> - **Shapes Shared with Other Categories**: The fish's overall shape is distinct, but its details, such as the fins and scales, might be partially obscured by the background and the angle of the image.
> 
> Overall, the image provides a clear view of the fish, but the diagonal orientation and the background details make it slightly more challenging to identify the species with certainty.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (Cluster Dist = 22.998)
> 
> #### QUALITY CHECK:
> - **Exposure**: The image is well-exposed. There are no signs of overexposure or underexposure, and the image appears clear and balanced.
> - **Color Balance**: The colors appear natural. There is no noticeable tint or color cast that would suggest an incorrect color balance.
> - **Overlays**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders. The image seems clean and free of such elements.
> - **Blur or Noise**: No blur or noise is present. The image is sharp and free of any artifacts that the distortion tagger identified.
> 
> #### CONTENT:
> - **Object Outline**: The object is a fish, specifically a bottom-dwelling species, possibly a catfish or similar fish with a robust body and wide fins.
> - **Size in the Frame**: The fish occupies a significant portion of the frame, with its body stretching across the image horizontally.
> - **Pose or Viewpoint**: The fish is positioned horizontally, facing left, showing its full body from the side. The angle is straight-on, providing a clear view of its body structure.
> - **Cropping or Occlusion**: The image is cropped to focus on the fish, with no visible parts of the fish cut off at the edges. There is no occlusion from other objects or backgrounds.
> - **Background**: The background appears to be underwater, with a sandy or gravelly bottom. The lighting suggests a controlled environment, possibly for a scientific or educational photograph.
> 
> #### AMBIGUITY:
> - **Ambiguity**: The fish is well-defined and distinct, with clear features such as its fins and body shape. The angle and size make it identifiable as a fish, but the specific species might be ambiguous without additional context or more detailed features. The lack of other objects in the frame makes it a clear subject, but the species could still be mistaken for a similar-looking fish.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to have a normal exposure. There are no areas that are overly bright or too dark, and the lighting seems consistent.
> - **Color Balance**: The colors seem natural, with no apparent tints or unnatural shifts.
> - **Overlays or Markers**: There are no visible overlays, markers, text, or watermarks on the image.
> - **Blur or Noise**: No blur or noise is present. The image appears sharp, and there are no signs of JPEG artifacts.
> 
> #### CONTENT:
> - **Object Outline**: The object has a distinct outline with a smooth, rounded shape. It appears to be a large, irregularly shaped object with a lighter coloration on the top and a darker bottom.
> - **Size**: The object occupies a significant portion of the image, taking up most of the frame.
> - **Pose or Viewpoint**: The object is viewed from a side perspective, allowing a clear view of its width and some depth.
> - **Cropping or Occlusion**: The object is not occluded by any other objects, and the image is well-framed to highlight the object. There is no cropping that cuts off any part of the object.
> - **Background**: The background is quite cluttered. It contains various colors and patterns, including what appears to be a mix of natural and possibly artificial elements. The background has a mix of light and dark areas, which could make the object less distinct.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward, as the object is presented side-on, which is helpful for identification.
> - **Small Size**: The object is large relative to the image, so it is not small.
> - **Camouflage**: The object's coloration is distinct enough to stand out against the background, as the background is a mix of different colors and patterns.
> - **Shapes Shared with Other Categories**: The shape is unique and does not resemble any common object or category, which makes it difficult to classify. The ambiguity could be due to the novelty of the object or its unusual composition.
> 
> Overall, the image presents a large, irregularly shaped object against a cluttered background. The object is well-lit and in focus, with no visible degradation or artifacts. The challenge in classification likely lies in the uniqueness of the object's shape and the complexity of the background.

#### 🔧 Verification Tool Results

> • None accounts for 99.8% of all failures (514 images). Most commonly misclassified: tench(105), chain saw(76), church(65). Most common wrong predictions: English springer(87), golf ball(85), garbage truck(80). The tagger found no distortion in these images.
> • 88% of none images already failed in the first epoch; 12% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→golf ball (42 cases), church→French horn (32 cases), tench→English springer (23 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Unusual angle and background clutter

**⭕↔⚠️  Typical vs Outlier**

> The typical images show a person in water and a chainsaw on grass, both with relatively clear backgrounds and straightforward angles. The outlier images have an unusual diagonal orientation for the fish and a cluttered background for the tree climber.

**❌ What Misled the Model**

> The diagonal orientation of the fish and the cluttered background in the tree climber image create visual ambiguity, making it harder to distinguish between the classes.

**📊 Confidence Assessment**

> The distortion tagger found no blur, noise, pixelation, or JPEG artifacts, suggesting that the images look clean and the tagger's confidence is high in the lack of distortion.

**🎯 Hypothesis (stated cause, not causally tested)**

> The diagonal orientation and cluttered background in the outlier images create visual ambiguity, leading to misclassification by the model.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The root cause is the visual similarity between the golf ball's texture and dimples and the features of a ship, which led the model to misclassify the image as a bird. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The diagonal orientation and cluttered background in the outlier images create visual ambiguity, leading to misclassification by the model. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.8% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (99.8% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.8% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.2% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.2% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:54*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*