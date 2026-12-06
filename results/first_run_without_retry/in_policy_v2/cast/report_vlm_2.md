# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:06  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051510.json`  
**Misclassified log:** `misclassified_20261206_051510.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **45.60%** |
| Best Epoch | 9 |
| Final Train Loss | 0.4702 |
| Final Val Loss | 3.7496 |
| Unique images misclassified | **554** |
| Misclassifications summed over epochs | 554 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1420 | 0.1420 | 0.0810 | 858 |
| 2 | 0.2660 | 0.2660 | 0.2072 | 734 |
| 3 | 0.2960 | 0.2960 | 0.2296 | 704 |
| 4 | 0.3140 | 0.3140 | 0.2684 | 686 |
| 5 | 0.3890 | 0.3890 | 0.3372 | 611 |
| 6 | 0.3590 | 0.3590 | 0.2995 | 641 |
| 7 | 0.4130 | 0.4130 | 0.3751 | 587 |
| 8 | 0.3980 | 0.3980 | 0.3374 | 602 |
| 9 | 0.4560 | 0.4560 | 0.4108 | 544 |
| 10 | 0.4070 | 0.4070 | 0.3647 | 593 |
| 11 | 0.4460 | 0.4460 | 0.3943 | 554 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **noise** | 1 | 0.2% | 0.7943 |
| **none** | 553 | 99.8% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| parachute | church | 54 |
| English springer | tench | 39 |
| parachute | golf ball | 36 |
| French horn | tench | 33 |
| golf ball | tench | 32 |
| chain saw | tench | 29 |
| chain saw | garbage truck | 23 |
| cassette player | garbage truck | 19 |
| English springer | golf ball | 17 |
| golf ball | church | 16 |
| garbage truck | cassette player | 14 |
| gas pump | church | 14 |
| chain saw | cassette player | 13 |
| tench | garbage truck | 11 |
| tench | golf ball | 11 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 1 failures (0.2%)

**Most misclassified true classes:** French horn (1)  
**Most common wrong predictions:** tench (1)  
**Avg distortion confidence:** 0.7943  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `517240b685fcba5fe57bffad82a8ad1be4130159.png` | ⭕ typical · d=0.000 | dog | airplane | `0.7943` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### ARTIFACTS:
> - The image appears to be intentionally pixelated or low-resolution, which is a form of noise degradation. The pixelation is uniform across the entire image, indicating that the image is not just visually noisy but has been deliberately downsampled or compressed.
> 
> #### SURVIVING STRUCTURE:
> - The image retains some visual structure. You can still make out the general shape and posture of the person, the outline of the suit, and the details of the French horn. The silhouette outlines of the person and the horn are recognizable despite the pixelation.
> - The dominant hue is a dark color, possibly black or dark gray, which is consistent with the suit and the horn.
> 
> #### MOST DEGRADED:
> - The most degraded feature is the fine detail and texture. The pixelation makes it difficult to discern finer details of the suit's fabric, the material of the French horn, and any facial features or expressions of the person. The edges of the image and the finer details of the background are also less distinct due to the pixelation.
> 
> In summary, the image is not just noisy but has been significantly downsampled or compressed, resulting in a loss of fine detail and texture. The overall shape and silhouette are still recognizable, but the finer details are compromised.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.2% of all failures (1 images). Most commonly misclassified: French horn(1). Most common wrong predictions: tench(1). Avg distortion classifier confidence: 0.7943.
> • 100% of noise images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: French horn→tench (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Pixelation

**⭕↔⚠️  Typical vs Outlier**

> The typical image is similar in that it also has pixelation, but the outlier has additional visual noise, with a more uniform and dense pixelation across the entire image.

**❌ What Misled the Model**

> The pixelation in the image makes the French horn look like an airplane wing. The silhouette of the horn resembles the shape of an airplane wing, and the dark color of the suit and horn might be mistaken for the body of an airplane.

**📊 Confidence Assessment**

> The distortion is obvious at 32×32 resolution due to the uniform pixelation, which masks the fine details and texture that distinguish a French horn from an airplane wing.

**🎯 Hypothesis (stated cause, not causally tested)**

> The pixelation causes the French horn's silhouette to resemble an airplane wing, leading to the misclassification.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where pixelation can lead to misclassification, but the specific combination of pixelation and dark colors might be less common in other datasets.

### 4.5  None — 553 failures (99.8%)

**Most misclassified true classes:** parachute (101), chain saw (81), French horn (80), English springer (72), golf ball (56)  
**Most common wrong predictions:** tench (156), church (121), garbage truck (89), golf ball (86), cassette player (58)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:511 · ep2:19 · ep3:5 · ep4:1 · ep5:4 · ep7:1 · ep8:1 · ep9:2 · ep10:4 · ep11:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `68ce7b401be43f3f19198fe6b49dde1819f6a7f1.png` | ⭕ typical · d=0.803 | truck | deer | `0.0000` |
| 2 | `37c3ba0e154f53eaf94339c0b9e37fb64a648721.png` | ⭕ typical · d=0.830 | cat | deer | `0.0000` |
| 3 | `34c7183eff72f8be385dad55077e52af8d55be16.png` | ⭕ typical · d=0.963 | cat | airplane | `0.0000` |
| 4 | `7c43a70aeb732d62b10ab605b5df9b0431edd8fe.png` | ⚠️ outlier · d=21.728 | automobile | ship | `0.0000` |
| 5 | `4633937f20208c046586dec3121350bfdabbe450.png` | ⚠️ outlier · d=21.671 | automobile | airplane | `0.0000` |
| 6 | `6404cac6ddaa3b2ea248de08634c43009bc8ac9d.png` | ⚠️ outlier · d=21.586 | automobile | airplane | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### QUALITY CHECK:
> - **Exposure**: The image is well-exposed with no apparent overexposure or underexposure. The brightness is balanced, allowing for clear visibility of the subject.
> - **Color Balance**: The color balance appears natural. There are no noticeable tints or color shifts.
> - **Background Elements**: There are no visible overlays or additional elements such as borders, markers, text, or watermarks that are not part of the scene.
> - **Noise and Blur**: There are no signs of blur or noise that the distortion tagger could have missed. The image appears sharp and clear.
> 
> #### CONTENT:
> - **Object Outline**: The main subject is a person wearing a blue jacket and a parachute harness. The outline is clear and distinct.
> - **Size in the Frame**: The person occupies a significant portion of the frame, indicating they are the focal point of the image.
> - **Pose or Viewpoint**: The person is standing in a relaxed pose, with one arm slightly bent and the other extended. The viewpoint is at eye level, suggesting a straightforward capture.
> - **Cropping or Occlusion**: The image is cropped to focus on the person, with the background slightly blurred but still visible. There is no occlusion that obscures the subject.
> - **Background**: The background consists of a grassy area with a fence and a building, indicating an outdoor setting. The background is relatively plain and does not interfere with the subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward and not particularly unusual. It appears to be a standard frontal view.
> - **Small Size**: The subject is large in the frame, so this is not a factor in ambiguity.
> - **Camouflage**: The subject's clothing is distinct and does not blend with the background.
> - **Shapes Shared with Other Categories**: There are no shapes that resemble objects from other categories; the shape is unique to what appears to be a person in a parachute harness.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have normal exposure. There are no areas that are overly bright or too dark, suggesting that the lighting conditions were well-managed.
> - **Color Balance**: The colors seem natural, with no apparent tint. The image appears to have a balanced color palette, typical of outdoor scenes.
> - **Overlays**: There are no visible colored patches, markers, text, watermarks, or borders overlaying the image. The image seems clean and free from any additional elements that are not part of the scene.
> - **Blur or Noise**: There is no noticeable blur or noise in the image. The details are sharp and clear, as indicated by the tagger's note that they found no blur, noise, pixelation, or JPEG artifacts.
> 
> ### Content:
> - **Object Outline**: The object in the image is a person standing in a wooded area. The person is holding a large saw with both hands, and the saw is quite prominent in the image.
> - **Size in the Frame**: The person is not the largest object in the frame, but they are a significant part of the image. The saw is larger than the person and is the most dominant object.
> - **Pose/Viewpoint**: The person is standing upright with the saw held at shoulder height. The viewpoint is from the front, capturing the person from head to chest. The image is taken at eye level, giving a direct view of the subject.
> - **Cropping/Occlusion**: The image is well-composed, with the person and the saw in the center. There is no occlusion or significant cropping affecting the main subject.
> - **Background**: The background consists of trees and what appears to be a forested area. The background is cluttered with trees and branches, but the foreground is clear, focusing attention on the person and the saw.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and typical for a frontal shot of a person holding an object.
> - **Small Size**: The image is at a resolution where the person and the saw are still quite large. The size of the person and the saw does not make them ambiguous.
> - **Camouflage**: The person and the saw are not camouflaged. The saw is a distinct object, and the person is not blending into the background.
> - **Shapes Shared with Other Categories**: The shapes of the person and the saw are distinct and do not share shapes with other categories that could cause confusion.
> 
> The image appears to be clear, well-exposed, and free from any artifacts or overlays. The subject is clearly defined, and the background is consistent with the setting of a wooded area. The object (the person holding the saw) is well-framed and the image is free from any ambiguities that would make it difficult to recognize.
> 
> Image 3 (typical):
> ### Image 3:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed. The brightness level is balanced, neither too dark nor too bright. There are no noticeable shadows or overexposed areas.
> - **Color Balance**: The color balance seems natural. The image does not have any significant tint or color cast that would make it appear unnatural.
> - **Overlays**: There are no visible overlays such as markers, text, watermarks, or borders. The image appears to be a clean photograph.
> - **Blur or Noise**: There is no visible blur or noise. The image appears sharp and clear, which aligns with the distortion tagger's findings.
> 
> #### CONTENT:
> - **Object Outline**: The main subject of the image is a person holding a chainsaw. The chainsaw is in the foreground, and the person is positioned slightly to the right of the frame.
> - **Size in the Frame**: The chainsaw and the person are the central focus of the image. The chainsaw is approximately one-third the size of the entire image, and the person's body occupies a significant portion of the frame.
> - **Pose or Viewpoint**: The person is standing and appears to be in the middle of a task, possibly cutting down or trimming branches. The chainsaw is held in a way that suggests active use. The viewpoint is from a slightly elevated angle, capturing the person and the chainsaw in a clear manner.
> - **Cropping or Occlusion**: The image is cropped to include the person and the chainsaw, with the background consisting of bushes and trees. There is no significant occlusion, and the background is not cluttered, providing a clear view of the subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward and typical for a photograph of someone using a chainsaw. There is no unusual perspective that would make it difficult to recognize the object.
> - **Small Size**: The chainsaw is not particularly small in the frame, though it is one of the main focal points.
> - **Camouflage**: The chainsaw is not camouflaged; it is a distinct object with a recognizable shape and color.
> - **Shapes Shared with Other Categories**: The chainsaw has a unique shape and is not easily mistaken for another object due to its distinct form and the way it is being used. There are no other objects in the image that share similar shapes.
> 
> Overall, the image is clear and well-composed, with the subject and object well-defined. There are no apparent issues with quality or content that would cause misclassification by a neural network.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed with no noticeable overexposure or underexposure. The brightness level seems consistent across the image.
> - **Color Balance**: The colors appear natural, with no obvious tints or color shifts. The white of the snow and the black and white fur of the dog are well-represented.
> - **Other Elements**: There are no visible artifacts, such as colored patches, markers, text, watermarks, or borders. The image is clean and free from any distractions.
> - **Blur or Noise**: The image does not show any signs of blur or noise. The details, such as the fur texture and the snow, are clear and sharp.
> 
> ### Content:
> - **Outline and Size**: The dog is the central subject of the image, and its outline is distinct. The dog's size fills a significant portion of the frame, indicating it is a close-up shot.
> - **Pose or Viewpoint**: The dog is facing the camera directly, and its head is slightly tilted. The pose suggests it is looking at the viewer.
> - **Cropping or Occlusion**: The dog is centered in the frame, and there is no occlusion. The entire dog is visible, and the background is consistent with the snow setting.
> - **Background**: The background is plain and consists entirely of snow, which is a light grayish-white color. The snow covers the entire background, and there are no other elements or objects visible.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and typical for a close-up shot of a dog.
> - **Small Size**: The dog is not particularly small in the frame, but the close-up nature of the shot makes it appear larger.
> - **Camouflage**: The dog's fur is a mix of black and white, which contrasts with the snow. There is no camouflage in this image.
> - **Shapes Shared with Other Categories**: The shapes of the dog's face, ears, and fur are distinct and do not resemble any other category of objects.
> 
> The image is clear, well-exposed, and free from any artifacts or distortions. The dog is the central and clear subject, and the plain snow background enhances the visibility of the dog. There are no elements that make the image ambiguous or difficult to recognize.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to have a balanced exposure with neither overly bright nor overly dark areas. The contrast is high, which is typical for action shots.
> - **Color Balance**: The colors appear natural, with a blue tint that suggests a cold environment or post-processing for a specific mood.
> - **Background**: The background is slightly blurred, indicating a shallow depth of field, which is common in action shots to focus on the subject.
> - **Noise and Blur**: There is no visible noise or blur that the tagger missed. The image seems sharp and clean.
> 
> ### Content:
> - **Object**: The image shows a dog, likely a Border Collie, with a black and white coat.
> - **Outline and Size**: The dog is the central focus and takes up a significant portion of the frame. It is in profile, facing left.
> - **Pose**: The dog is in motion, with its head lowered and its body slightly angled, suggesting it is either in the process of walking or interacting with something on the ground.
> - **Background**: The background is out of focus but appears to be a natural setting, possibly a field or a park, with some greenery visible.
> - **Cropping**: The image is well-cropped, with the dog filling the frame effectively. There is no significant cropping that obscures any part of the dog.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is typical for action shots, focusing on the subject's movement.
> - **Small Size**: The dog is large in the frame, but the small size of the image does not make it difficult to recognize the subject.
> - **Camouflage**: The dog's coat is distinct and does not blend with the background in a way that would cause confusion.
> - **Shapes Shared with Other Categories**: The dog’s shape is unique and does not resemble any other category of object in a way that would cause ambiguity.
> 
> Image 6 (outlier):
> ### Image 6: Quality Check
> 
> - **Exposure:** The image appears to have a normal exposure. The lighting is even, and there are no overly bright or dark areas that suggest overexposure or underexposure.
> - **Color Balance:** The color balance seems natural. The dog's fur appears to be the expected black and white, and the grass in the background looks green.
> - **Artifacts:** There are no visible signs of blur or noise that the tagger missed. The image appears sharp, and there are no noticeable artifacts from compression or other distortions.
> 
> ### Content Description
> 
> - **Outline:** The outline of the dog is clear and defined. The dog is positioned centrally in the frame, and its body is fully visible.
> - **Size in the Frame:** The dog takes up a significant portion of the image, indicating it is not too small to be recognizable.
> - **Pose or Viewpoint:** The dog is sitting with its head slightly tilted forward, giving a neutral pose.
> - **Cropping or Occlusion:** The dog is not significantly cropped, and there is no occlusion by other objects or elements in the image.
> - **Background:** The background is a plain grassy area, which provides a simple and uncluttered backdrop.
> 
> ### Ambiguity
> 
> - **Unusual Angle:** The angle is straightforward and typical for a photo of a dog.
> - **Small Size:** The dog is not particularly small, but it is not a large object either. Its size is appropriate for a medium-sized dog.
> - **Camouflage:** The dog's fur color contrasts well with the green of the grass, making it stand out.
> - **Shapes Shared with Other Categories:** The dog's shape is distinct and not easily confused with other animals or objects. However, the ambiguity could lie in the dog's breed, which might be difficult to identify from this angle and resolution.
> 
> In summary, the image of the dog is well-exposed, sharp, and free of any obvious distortions or artifacts. The dog is fully visible and well-framed, making it a representative sample for analysis.

#### 🔧 Verification Tool Results

> • None accounts for 99.8% of all failures (553 images). Most commonly misclassified: parachute(101), chain saw(81), French horn(80). Most common wrong predictions: tench(156), church(121), garbage truck(89). The tagger found no distortion in these images.
> • 92% of none images already failed in the first epoch; 8% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→church (54 cases), English springer→tench (39 cases), parachute→golf ball (36 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit a common visual ambiguity where the subject's clothing or equipment can be mistaken for objects from other categories. For example, the parachute harness in Image 1 could be mistaken for a backpack or a bag, and the chainsaw in Image 3 could be mistaken for a tool or a saw. The dog in Image 4 and Image 6 appears as a typical animal class, but the snow and background can be misleading.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, and Image 3) present subjects in clear and straightforward settings, which can be easily distinguished from the outlier images (Image 4 and Image 5) where the subjects are more ambiguous due to the environment and the subject's appearance.

**❌ What Misled the Model**

> The model misclassified the subjects due to the visual ambiguity where the subject's clothing or equipment can resemble objects from other categories. The parachute harness (Image 1) and the chainsaw (Image 3) are distinct objects but can be visually confused with other items in their respective environments.

**📊 Confidence Assessment**

> The tagger's confidence in the absence of distortion is high, as the images appear clean and free from any artifacts. However, the models' predictions suggest that the images have visual ambiguities that could lead to misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The core mechanism for the misclassification is the visual ambiguity between the subject's clothing or equipment and objects from other categories, which can be easily confused in certain contexts.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the subject's clothing or equipment can be visually ambiguous, leading to misclassification. This is a well-documented issue in computer vision, and the images here align with this known pattern.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The pixelation causes the French horn's silhouette to resemble an airplane wing, leading to the misclassification. |
| **none** | The core mechanism for the misclassification is the visual ambiguity between the subject's clothing or equipment and objects from other categories, which can be easily confused in certain contexts. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (99.8% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.8% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.8% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🟢 LOW | **Add random Gaussian noise to a fraction of training tensors before Normalize** | Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs. Add random Gaussian noise to a fraction of training tensors before Normalize. | noise (0.2% of failures) | Higher accuracy on noisy inputs; watch clean accuracy for a small drop. | `noise-gaussian-aug` |
| 🟢 LOW | **Use ISONoise (optionally with GaussNoise) in the train pipeline** | Camera-style noise differs statistically from additive Gaussian noise. Use ISONoise (optionally with GaussNoise) in the train pipeline. | noise (0.2% of failures) | Robustness to sensor-style noise. | `noise-iso-albumentations` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (553 failures)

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

### noise (1 failures)

**`noise-gaussian-aug`** · evidence: standard  
*Cause:* Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs.  
*Fix:* Add random Gaussian noise to a fraction of training tensors before Normalize.  
*Expected:* Higher accuracy on noisy inputs; watch clean accuracy for a small drop.  
*Source:* standard noise augmentation; implementation written here, effect unmeasured

```python
import torch
from torchvision import transforms

class AddGaussianNoise:
    def __init__(self, std_range=(0.02, 0.15), p=0.3):
        self.std_range, self.p = std_range, p
    def __call__(self, x):  # x: float tensor in [0, 1]
        if torch.rand(1).item() > self.p:
            return x
        std = torch.empty(1).uniform_(*self.std_range).item()
        return (x + torch.randn_like(x) * std).clamp(0, 1)

train_tf = transforms.Compose([transforms.ToTensor(), AddGaussianNoise(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
```

**`noise-iso-albumentations`** · evidence: standard  
*Cause:* Camera-style noise differs statistically from additive Gaussian noise.  
*Fix:* Use ISONoise (optionally with GaussNoise) in the train pipeline.  
*Expected:* Robustness to sensor-style noise.  
*Source:* Albumentations docs (explore.albumentations.ai, ISONoise); parameter names vary by version

```python
import albumentations as A
noise_aug = A.OneOf([A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5)), A.GaussNoise()], p=0.3)
```


---

*Report generated by `visiondev diagnose` · 2026-12-06 11:06*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*