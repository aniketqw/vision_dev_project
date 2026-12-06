# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:33  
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
> - The image appears to be a 3D model of a golf ball placed on a tee. This is not a typical CIFAR-10 image and does not exhibit blur degradation. The image is clear and well-defined with sharp edges and distinct textures. There are no artifacts that suggest blurring or degradation.
> 
> #### SURVIVING STRUCTURE:
> - The golf ball and the tee are clearly defined. The ball's dimpled texture is visible, and the shadow beneath the ball is distinct. The color blobs (the ball's surface texture) and silhouette outlines (the edges of the ball and tee) are well-preserved.
> 
> #### MOST DEGRADED:
> - The image is not degraded. All visual information is preserved, including the ball's texture, the tee's shape, and the shadow. There is no region that has been destroyed or altered by blur.
> 
> In summary, the image is a clear 3D model of a golf ball on a tee, and there is no evidence of blur degradation. The surviving structure includes the ball's texture, the tee's shape, and the shadow, which are all well-defined and sharp.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.2% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5875.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.2% of all failures (1 of 515); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image is a 3D model of a golf ball placed on a tee, and there is no evidence of blur degradation. The surviving structure includes the ball's texture, the tee's shape, and the shadow, which are all well-defined and sharp.

**⭕↔⚠️  Typical vs Outlier**

> The typical image is a 3D model of a golf ball on a tee with no blur degradation, while the ground truth label indicates the image was misclassified as a ship, suggesting that the model failed to recognize the 3D model and instead predicted a ship.

**❌ What Misled the Model**

> The model misclassified the 3D model of a golf ball as a ship, likely due to the lack of contextual information that would help the model distinguish the 3D model from a real-world image of a ship.

**📊 Confidence Assessment**

> The distortion confidence of 0.5875 suggests that the model was somewhat confident in its prediction, but the lack of visual context (the image is a 3D model, not a real-world image) led to the misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassified the 3D model of a golf ball as a ship due to the lack of visual context and the absence of features that would help the model distinguish the two classes.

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
| 1 | `0eca7f41ff7c1da7893f418119d4d1c7814eb2ee.png` | ⭕ typical · d=0.292 | cat | ship | `0.0000` |
| 2 | `61dc3dfcaa01a5fa7fbb8a1f4ccaeb915a74fc8d.png` | ⭕ typical · d=0.695 | truck | cat | `0.0000` |
| 3 | `33d0b7e9006b2ea0f45670068c4ef0420a8fc203.png` | ⭕ typical · d=1.115 | cat | automobile | `0.0000` |
| 4 | `85a4b193b6aa338798d8bf691470fa5029ffd081.png` | ⚠️ outlier · d=22.353 | airplane | ship | `0.0000` |
| 5 | `7511c0379879dae85c1678374861b0ed615a4470.png` | ⚠️ outlier · d=22.073 | airplane | frog | `0.0000` |
| 6 | `4b518a76ac69821480bcc236b355ccf7888ae59d.png` | ⚠️ outlier · d=21.599 | airplane | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: 
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The lighting is even, and the colors are natural. The contrast is decent, and there are no signs of low contrast or odd colors that would suggest degradation.
> 
> #### CONTENT:
> - **Object Outline:** The subject is a person holding a chainsaw. The outline is distinct, with clear edges visible for the person's body and the chainsaw.
> - **Size in the Frame:** The person and the chainsaw take up a significant portion of the frame, indicating they are not small or distant elements in the scene.
> - **Pose or Viewpoint:** The person is standing and appears to be actively using the chainsaw, suggesting a dynamic pose. The viewpoint is from a slightly elevated angle, looking down at the subject.
> - **Cropping or Occlusion:** The image is well-cropped, with the subject fully visible. There is no occlusion by other objects.
> - **Background:** The background is somewhat cluttered, with visible elements like a wall, some tools or equipment, and what appears to be a floor with items scattered around. The background is not plain and has a mix of colors and shapes.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward, not particularly unusual or obscured.
> - **Small Size:** The subject is not small relative to the frame, making it easy to identify.
> - **Camouflage:** There is no significant camouflage effect. The colors of the subject and the chainsaw contrast with the background.
> - **Shapes Shared with Other Categories:** The shape of the person and the chainsaw are distinct and do not share common shapes with other categories in the CIFAR-10 dataset. The chainsaw's shape is identifiable as a tool, and the person's shape is typical of a human figure.
> 
> Image 2 (typical):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The colors are balanced, and the image resolution is high enough to discern details.
> 
> ### Content:
> - **Object Outline**: The main subject is a person wearing a blue and black outfit with a harness, likely engaging in an outdoor activity or sport.
> - **Size in the Frame**: The person is positioned slightly off-center but still occupies a significant portion of the image, indicating they are the primary focus.
> - **Pose or Viewpoint**: The person is in a standing position, with one arm extended outward and the other arm bent. The angle suggests they might be demonstrating or performing an action.
> - **Cropping or Occlusion**: The image is not cropped, and the subject is fully visible. There is no occlusion from other objects or the background.
> - **Background**: The background consists of a gravel surface, a wooden structure in the foreground, and a building with a white wall and a red door in the background. The background is relatively plain and does not distract from the main subject.
> 
> ### Ambiguity:
> The object is not ambiguous due to its distinct outline and the context of the environment. The person's attire and posture suggest they are involved in an outdoor activity, but the specifics of the activity (e.g., whether it is skydiving, bungee jumping, etc.) are not discernible from the image alone. The background does not provide additional clues to the activity.
> 
> Image 3 (typical):
> ### Image 3: Typical (Cluster Dist = 1.115)
> 
> #### Quality Check:
> - The image appears clean without any visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors and contrast are clear and consistent, suggesting the image is of high quality.
> 
> #### Content:
> - **Object Outline:** The object in the image is a carved wooden figure. It appears to be a sculpture or a decorative piece, possibly representing a human or animal form.
> - **Size in the Frame:** The carved figure is medium-sized, taking up a significant portion of the foreground but not dominating the entire image. It is slightly smaller than the person standing next to it.
> - **Pose or Viewpoint:** The figure is upright and positioned at an angle, suggesting it might be part of a display or installation. The viewpoint is from the side, showing the figure's profile.
> - **Cropping or Occlusion:** The figure is mostly in focus, with no major occlusions. There is some visible detail on the figure, but the background elements are slightly blurred, drawing attention to the sculpture.
> - **Background:** The background is cluttered, with various elements such as a person, a car, and some outdoor structures visible. The background colors are varied, with a red barn and green grass being prominent.
> 
> #### Ambiguity:
> - The object's ambiguity arises from its size and the angle at which it is viewed. The figure could potentially be interpreted as a piece of art or a decorative object, but without more context or a clearer view, it is difficult to definitively identify the object. The unusual angle and the fact that it is part of a larger scene (with people and vehicles) could contribute to the misclassification by the neural network.
> 
> Image 4 (outlier):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The lighting seems consistent, and the colors are natural without any apparent artifacts. The image quality is high, and there are no signs of noise, pixelation, or JPEG compression artifacts.
> 
> ### Content:
> - **Object Outline**: The object in the image is elongated and appears to be a fish. It has a yellowish body with a darker head and tail. The fish is positioned diagonally across the image, with its head towards the bottom left and its tail towards the top right.
> - **Size in the Frame**: The fish occupies a significant portion of the frame, as it extends from the bottom left to the top right, suggesting it is not cropped out.
> - **Pose or Viewpoint**: The fish is viewed from a side angle, showing its profile. The tail is slightly curved, and the head is angled downwards, giving a three-dimensional appearance.
> - **Cropping or Occlusion**: The fish is not occluded by any other objects. The background is plain and appears to be a textured surface, possibly a fabric or a wall, which contrasts with the fish's color.
> - **Background**: The background is simple and does not have any other objects or distractions. It appears to be a solid color with some texture, which helps in highlighting the fish.
> 
> ### Ambiguity:
> The object is identifiable as a fish due to its elongated shape and body structure. However, the fish's color and the angle at which it is presented might make it harder to definitively identify the specific species. The yellowish color could be due to the lighting or the type of fish, but it is not distinctive enough to rule out other types of fish. The angle and the lack of clear distinguishing features such as fins or markings might lead to some confusion.
> 
> ### Summary:
> The image is clean and free from degradation. The object, a fish, is clearly visible and positioned in the center of the frame. The plain background helps in highlighting the fish. The angle and color could lead to some ambiguity in identifying the specific species, but the overall appearance is consistent with that of a fish.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors and contrast are consistent, and there are no signs of distortion that would make the image difficult to analyze visually.
> 
> #### CONTENT:
> - **Object's Outline:** The object in the image appears to be a fish, characterized by its elongated body, fins, and tail.
> - **Size in the Frame:** The fish takes up a significant portion of the image, suggesting it is relatively large compared to the background.
> - **Pose or Viewpoint:** The fish is positioned horizontally, with its body extended along the frame. The orientation suggests a side view, allowing for a clear observation of its shape and features.
> - **Cropping or Occlusion:** The fish is mostly fully visible, with no apparent occlusion. The edges of the fish are sharp and distinct.
> - **Background:** The background appears to be a plain surface, likely a flat, blue material, possibly a tarp or fabric, which contrasts with the fish's coloration.
> 
> #### AMBIGUITY:
> The object is identifiable as a fish due to its distinct shape and features, such as fins and a tail. However, the ambiguity lies in the variety of fish species that could match the shape and size observed. The coloration and pattern of the fish could be misleading if the neural network is not trained on a diverse dataset. The fish's size and shape are not overly unusual, but the specific species could still be challenging to distinguish without additional context or features.
> 
> The image does not show any unusual angles or camouflaging that would make the object hard to recognize. The clarity and distinguishable features of the fish make it a representative sample, although the neural network still misclassified it, indicating that the issue may be related to the specific class of fish or the context in which the image was presented.
> 
> Image 6 (outlier):
> ### Image 6: Outlier
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are distinct and the contrast is appropriate for a clear image. The tagger's findings of "NONE" for degradation are supported by this observation.
> 
> #### CONTENT:
> - **Outline:** The object has a distinct, elongated shape with a streamlined body. It appears to be a fish, characterized by its elongated fins and streamlined body.
> - **Size in the frame:** The fish occupies a significant portion of the frame, being roughly the size of the entire image.
> - **Pose or viewpoint:** The fish is shown from a side angle, allowing a clear view of its body and fins. The orientation suggests it is swimming horizontally.
> - **Cropping or occlusion:** The fish is not occluded by any other objects. The image is cropped to focus on the fish, with a plain background consisting of water and possibly some aquatic plants or rocks.
> - **Background:** The background is relatively plain, with some subtle variations in color that could be water ripples or reflections. The colors are muted, which helps the fish stand out.
> 
> #### AMBIGUITY:
> - **Unusual angle:** The side angle provides a good view of the fish, but it does not offer a full view of its features, which could make it harder to identify.
> - **Small size:** The fish, while not tiny, is not the largest object in the frame. Its size relative to the image could be considered average.
> - **Camouflage:** The fish has a streamlined shape and a coloration that blends with the background, which could make it harder to distinguish from the surroundings.
> - **Shapes shared with other categories:** The elongated, streamlined shape is somewhat ambiguous and could be mistaken for other elongated objects, such as a snake or a piece of driftwood.
> 
> The image is clean and the fish is well-captured, but the ambiguity in its features and the blending with the background make it challenging to definitively identify the object.

#### 🔧 Verification Tool Results

> • None accounts for 99.8% of all failures (514 images). Most commonly misclassified: tench(105), chain saw(76), church(65). Most common wrong predictions: English springer(87), golf ball(85), garbage truck(80). The tagger found no distortion in these images.
> • 88% of none images already failed in the first epoch; 12% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→golf ball (42 cases), church→French horn (32 cases), tench→English springer (23 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Visual ambiguity between classes

**⭕↔⚠️  Typical vs Outlier**

> The typical images fail due to visual ambiguity, while the outlier images fail due to specific visual features causing misclassification.

**❌ What Misled the Model**

> The images featuring human figures with tools or objects (like chainsaws or fish) can be visually ambiguous, especially in the context of the CIFAR-10 dataset which is designed to classify objects like airplanes, cars, ships, etc. The human figures and tools can resemble other classes, leading to misclassification.

**📊 Confidence Assessment**

> The images appear clean and free from obvious distortions, but the tagger's confidence that no artifacts were present is not entirely justified due to the visual ambiguity and potential for misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies due to the visual similarity between the human figures and tools/objects and the CIFAR-10 classes.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model misclassified the 3D model of a golf ball as a ship due to the lack of visual context and the absence of features that would help the model distinguish the two classes. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model misclassifies due to the visual similarity between the human figures and tools/objects and the CIFAR-10 classes. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (99.8% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.8% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.8% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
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

*Report generated by `visiondev diagnose` · 2026-12-06 06:33*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*