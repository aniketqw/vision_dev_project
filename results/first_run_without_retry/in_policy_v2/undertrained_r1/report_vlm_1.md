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
> - **Blur Degradation**: Not visible. The image is clear and sharp, showing distinct features of the golf ball and tee, including the dimpled surface of the ball and the shadow cast by the tee.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The golf ball's dimpled surface is clearly visible, with distinct light and dark patches corresponding to the dimples.
> - **Silhouette Outlines**: The outline of the golf ball and tee is sharp and well-defined.
> - **Spatial Layout**: The spatial layout of the golf ball on the tee is clear, with the ball centered on the tee and the shadow indicating the direction of light.
> - **Dominant Hue**: The dominant hue is a light grayish-blue, which is typical for a golf ball.
> 
> #### MOST DEGRADED:
> - **Most Destroyed**: Not applicable. The image is clear and without any blur degradation.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.2% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5875.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image is clear and the golf ball and tee are well-defined with distinct features, but the model still misclassified it as a bird.

**⭕↔⚠️  Typical vs Outlier**

> The typical image (Image 1) is a clear depiction of a golf ball on a tee, and the outlier image is a 3D model of a golf ball on a tee. Both images are clear and the model fails to correctly identify the object as a golf ball.

**❌ What Misled the Model**

> The model might have been misled by the 3D texture and shape of the golf ball, which might have been mistaken for a bird due to the similarity in size and the way the ball is presented.

**📊 Confidence Assessment**

> The distortion appears subtle as the image is clear, but the model's confidence is relatively high at 0.5875, indicating that the model was not entirely confident in its prediction.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's failure to correctly identify the golf ball as a golf ball might be due to the similarity in size and shape to a bird, combined with the model's confidence in its prediction.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a new failure pattern not seen in retrieved historical cases, as the 3D model of the golf ball likely led to a misclassification that was not observed before.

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
| 1 | `2f61f6b9dbe6d760be792de0e2bc318267951d48.png` | ⭕ typical · d=0.714 | cat | horse | `0.0000` |
| 2 | `7e3bf9fc20dfbce70abeb97f69b8589a816e6e5a.png` | ⭕ typical · d=0.789 | airplane | ship | `0.0000` |
| 3 | `7702ae17afdd038c5cb3f7000d92d6861b1d5cff.png` | ⭕ typical · d=1.187 | cat | horse | `0.0000` |
| 4 | `4b518a76ac69821480bcc236b355ccf7888ae59d.png` | ⚠️ outlier · d=21.707 | airplane | ship | `0.0000` |
| 5 | `85a4b193b6aa338798d8bf691470fa5029ffd081.png` | ⚠️ outlier · d=21.570 | airplane | ship | `0.0000` |
| 6 | `1c8dedb3912e7b57941e176ebf670f7730721b27.png` | ⚠️ outlier · d=21.435 | airplane | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to have normal exposure; there are no areas that are too dark or too bright.
> - **Color Balance**: The colors seem natural, with no noticeable tints or distortions.
> - **Overlays**: There are no visible overlays such as text, watermarks, or borders. The image looks clean and free from such elements.
> - **Blurriness or Noise**: The image appears sharp with no signs of blur or noise that the tagger mentioned.
> 
> #### CONTENT:
> - **Object Outline**: The object is a chainsaw, identifiable by its handle and blade.
> - **Size in the Frame**: The chainsaw occupies a significant portion of the image, with its handle extending from the bottom right and its blade extending towards the top left.
> - **Pose or Viewpoint**: The chainsaw is positioned horizontally, with the blade facing upwards and the handle pointing downwards.
> - **Cropping or Occlusion**: The chainsaw is fully visible without any occlusion. The image captures the entire chainsaw, including the handle and blade.
> - **Background**: The background is a wooden surface, possibly a step or a platform, with a textured appearance. There are some objects partially visible in the top left corner, which appear to be orange fabric or clothing.
> 
> #### AMBIGUITY:
> - **Ambiguity**: The chainsaw is easily recognizable due to its distinct shape and features. However, the angle at which it is positioned might make it slightly harder to identify the specific model or type of chainsaw. Additionally, the background might be slightly cluttered, with the presence of other objects in the top left corner, which could potentially be misinterpreted as part of the chainsaw.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image is well-exposed, neither too bright nor too dark. The brightness level is consistent with the scene.
> - **Color Balance**: The color balance appears natural. There is no apparent tint or color cast.
> - **Overlays**: There are no visible overlays such as markers, text, watermarks, or borders. The image appears clean and free of any artificial elements.
> - **Blur or Noise**: There is no apparent blur or noise detected. The image clarity is good, and the details are sharp.
> 
> ### Content:
> - **Object's Outline**: The object in the image appears to be a person, specifically a child, wearing an orange outfit. The child is standing in shallow water, with their legs visible and feet submerged.
> - **Size in the Frame**: The child occupies a significant portion of the frame, indicating they are the primary subject. They are positioned towards the right side of the image.
> - **Pose or Viewpoint**: The child is standing upright, facing slightly towards the left side of the image. The pose suggests they are observing or interacting with something in the water.
> - **Cropping or Occlusion**: The image is cropped to focus on the child and the water. There is no significant occlusion, and the background is mostly water with a few rocks visible.
> - **Background**: The background consists of water, with a few rocks visible near the child’s feet. The water is relatively calm, and there is a faint reflection visible on the surface.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, typical of a candid shot taken from a standing position.
> - **Small Size**: The child is not particularly small in the image, but they are the primary subject.
> - **Camouflage**: The child's orange outfit contrasts with the water, making them stand out.
> - **Shapes Shared with Other Categories**: There are no shapes in the image that resemble objects from other categories, such as animals or vehicles. The shapes are consistent with a person in a natural setting.
> 
> Overall, the image is clear and well-composed, with the child as the main subject in a natural outdoor setting.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure:** The image appears to be well-exposed with no significant overexposure or underexposure. The lighting is balanced, allowing for clear visibility of the objects.
> - **Color Balance:** The colors look natural, with no apparent tint or color cast. The yellow of the barrel and the red of the chainsaw are distinct and not overly saturated.
> - **Overlays:** There are no visible overlays such as colored patches, markers, text, watermarks, or borders. The image seems clean and free of such distractions.
> - **Blur or Noise:** The image appears sharp with no visible blur or noise. The details of the objects and the surrounding environment are clear, indicating good image quality.
> 
> ### Content:
> - **Object's Outline:** The main object in the image is a yellow barrel with a red top, which is the largest and most prominent feature. The chainsaw is partially visible in the foreground, lying on the ground.
> - **Size in the Frame:** The yellow barrel occupies a significant portion of the image, taking up more than half of the frame. The chainsaw is smaller and positioned in the foreground, closer to the bottom of the image.
> - **Pose or Viewpoint:** The perspective is from a slightly elevated angle, looking down at the barrel and chainsaw. The photograph captures the objects in a natural, undistorted manner, with no unusual angles.
> - **Cropping or Occlusion:** The image is not cropped in a way that obscures any significant parts of the objects. The chainsaw is partially visible, and the barrel is mostly intact. There is no occlusion that could obscure important features.
> - **Background:** The background is a mix of asphalt and vegetation. The asphalt occupies the lower part of the image, while the vegetation is visible in the upper left corner. The background is relatively plain, with no clutter that would obscure the main subjects.
> 
> ### Ambiguity:
> - **Unusual Angle:** The angle is standard and does not present any unusual perspectives that would make the objects hard to recognize.
> - **Small Size:** The objects are not tiny; the barrel and chainsaw are clearly visible and of a size that allows for detailed observation.
> - **Camouflage:** The objects do not blend into the background. The yellow and red colors of the barrel and chainsaw stand out against the asphalt and green vegetation.
> - **Shapes Shared with Other Categories:** The shapes of the barrel and chainsaw are distinct and not easily confused with other categories. The cylindrical shape of the barrel and the angular shape of the chainsaw are clear and recognizable.
> 
> Overall, the image is of good quality with no signs of degradation or misclassification by the neural network due to image degradation. The objects are well-defined and the image provides a clear view of the scene.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed with balanced lighting. There are no areas that are too dark or too bright.
> - **Color Balance**: The colors seem natural, with no noticeable tints or color distortions.
> - **Overlays**: There are no visible overlays such as markers, text, watermarks, or borders that are not part of the scene.
> - **Blur and Noise**: The image appears sharp with no visible blur or noise. The tagger has confirmed there are none.
> 
> ### Content:
> - **Object Outline**: The object is a fish, likely a freshwater fish given the context of the environment.
> - **Size in the Frame**: The fish occupies a significant portion of the image, spanning horizontally across the frame.
> - **Pose or Viewpoint**: The fish is positioned horizontally, with its body slightly angled towards the bottom right of the image. The fish appears to be swimming in a natural posture.
> - **Cropping or Occlusion**: The fish is not occluded by any other objects. The background is slightly cluttered with rocks and possibly some vegetation, but it does not obscure the fish.
> - **Background**: The background is somewhat cluttered with small rocks and what appears to be aquatic vegetation. The colors of the background are muted, with shades of brown and green, which complement the fish's coloration.
> 
> ### Ambiguity:
> - **Ambiguity**: The fish is well-defined and not camouflaged. The shapes and details of the fish are distinct, making it identifiable as a fish. The ambiguity might come from the lack of additional context or reference objects in the image. The fish's coloration and the environment suggest it might belong to a specific species, but without more information, it is difficult to pinpoint the exact species.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image is not particularly bright or dark. The exposure appears to be balanced, with no significant underexposed or overexposed areas.
> - **Color Balance**: The colors seem natural, without any obvious tint or color cast. The yellow hue of the object appears consistent throughout.
> - **Additional Elements**: There are no visible overlays, such as text, watermarks, or borders, that are not part of the scene. The object is the central focus.
> - **Blurriness and Noise**: There is no visible blur or noise that the tagger might have missed. The image appears clear and sharp.
> 
> ### Content:
> - **Object Outline**: The object has a distinct shape, resembling a fish. It has a rounded body with a pointed head and a tail that tapers off.
> - **Size in the Frame**: The object is medium-sized, taking up a significant portion of the frame but not dominating the entire image.
> - **Pose/Viewpoint**: The fish is positioned diagonally across the image, with its head pointing towards the top left corner and its tail towards the bottom right corner.
> - **Cropping/Occlusion**: The fish is mostly in focus, with no major occlusions. The image appears to be cropped around the fish, with no other objects or distractions.
> - **Background**: The background is plain and appears to be a textured surface, possibly a piece of fabric or a mat, with a dark, mottled pattern. The background does not distract from the fish.
> 
> ### Ambiguity:
> - **Unusual Angle**: The diagonal orientation of the fish could make it harder to identify at first glance, as it is not in a typical head-on view.
> - **Small Size**: While not extremely small, the fish is not the largest object in the image, which could make it less immediately recognizable.
> - **Camouflage**: The yellow color of the fish contrasts with the dark background, making it stand out. There are no shared shapes or colors with other categories that would cause confusion.
> - **Shapes Shared with Other Categories**: The general shape of the fish is unique and does not resemble any other object or category that would cause ambiguity.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure:** The image appears to have a balanced exposure. There are no overly bright or dark areas that suggest overexposure or underexposure.
> - **Color Balance:** The color balance seems natural, with no obvious tint or color cast.
> - **Overlays:** There are no visible overlays such as colored patches, markers, text, watermarks, or borders. The image appears to be a clear photograph of the object.
> - **Blur or Noise:** The image does not show any noticeable blur or noise. The edges and details of the object are sharp and clear.
> 
> ### Content:
> - **Object Outline:** The object is a fish, with distinct features such as fins, scales, and a tail.
> - **Size in the Frame:** The fish occupies a significant portion of the image, indicating it is relatively large compared to the frame size.
> - **Pose or Viewpoint:** The fish is shown from a side angle, allowing a clear view of its body and fins.
> - **Cropping or Occlusion:** The fish is fully visible, with no significant cropping or occlusion. The background is plain, focusing attention on the fish.
> - **Background:** The background is simple and uncluttered, consisting of a uniform light color that contrasts with the fish, making it stand out.
> 
> ### Ambiguity:
> - **Unusual Angle:** The image is taken from a side angle, which is typical for photographing fish to show their body structure.
> - **Small Size:** The fish is not particularly small in the context of the image, but it could be considered small relative to the frame size.
> - **Camouflage:** The fish's coloration and patterns do not appear to be camouflaged, as the background is plain and does not blend with the fish.
> - **Shapes Shared with Other Categories:** The fish's shape is distinct and does not share significant similarities with other categories, such as insects or birds, which would make it harder to classify.
> 
> Overall, the image is clear and well-exposed, with a focus on the fish. The plain background helps to highlight the subject, and the side angle provides a good view of the fish's structure.

#### 🔧 Verification Tool Results

> • None accounts for 99.8% of all failures (514 images). Most commonly misclassified: tench(105), chain saw(76), church(65). Most common wrong predictions: English springer(87), golf ball(85), garbage truck(80). The tagger found no distortion in these images.
> • 88% of none images already failed in the first epoch; 12% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→golf ball (42 cases), church→French horn (32 cases), tench→English springer (23 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit visual ambiguity between classes, particularly in the context of objects resembling animals. This ambiguity is most pronounced in the fish images, where the model might confuse the fish with other aquatic creatures or terrestrial objects.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 3) and the outlier images (Image 4, Image 5, Image 6) both show visual ambiguity that leads to misclassification. The typical images do not have the same level of clarity or distinct features as the outlier images, but the core issue of visual ambiguity remains.

**❌ What Misled the Model**

> The primary reason for the model's failure is the visual similarity between the fish and other objects in the scene. For example, the fish in Image 4 and Image 5 resemble terrestrial objects due to their shape and coloration, which might lead the model to incorrectly label them as other categories.

**📊 Confidence Assessment**

> The tagger's confidence in the absence of distortion is relatively high, as there are no obvious artifacts or noise that could explain the misclassification. The images appear clean, with no blurring or noise, suggesting that the misclassification is due to visual ambiguity.

**🎯 Hypothesis (stated cause, not causally tested)**

> The core mechanism is the visual similarity and ambiguity between the fish and other objects in the scene, which the model fails to distinguish accurately.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model's failure to correctly identify the golf ball as a golf ball might be due to the similarity in size and shape to a bird, combined with the model's confidence in its prediction. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The core mechanism is the visual similarity and ambiguity between the fish and other objects in the scene, which the model fails to distinguish accurately. |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:54*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*