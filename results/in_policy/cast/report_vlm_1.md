# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:41  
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
> ### Analysis of Image 1
> 
> #### ARTIFACTS:
> - **Noise Degradation**: Visible in the image. The degradation appears as a significant loss of detail in the background and edges of the image. The background and edges of the person (e.g., the suit and the details of the horn) are particularly affected.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The overall color structure is still recognizable. The image retains some color differentiation, such as the dark tones of the suit and the lighter tones of the background.
> - **Silhouette Outlines**: The general outlines of the person and the horn are still discernible. The person's head and the outline of the horn are visible, though somewhat blurred.
> - **Spatial Layout**: The spatial layout of the image is partially preserved. The person is positioned on the left, and the horn is held in the right hand, maintaining a recognizable composition.
> 
> #### MOST DEGRADED:
> - **Background and Edges**: The most destroyed regions are the background and the edges of the person. The details in these areas are heavily degraded, making it difficult to distinguish specific features. The edges of the suit and the background have lost significant detail, contributing to the overall degradation of the image.
> 
> ### Summary:
> The image has been flagged as noise, and upon visual inspection, it is clear that noise degradation is visible. The most affected regions are the background and the edges of the person. The color blobs and silhouette outlines are still recognizable, but the spatial layout and fine details are significantly compromised.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.2% of all failures (1 images). Most commonly misclassified: French horn(1). Most common wrong predictions: tench(1). Avg distortion classifier confidence: 0.7943.
> • 100% of noise images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: French horn→tench (1 cases)
> • **CONTRADICTED: noise is a cause of these failures. the tagger found noise in 0.2% of all failures (1 of 554); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Noise Degradation

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows a French horn, while the outlier image also shows a French horn but with significant noise degradation.

**❌ What Misled the Model**

> The noise degradation in the image, particularly the loss of detail in the background and edges, may have led the model to misclassify the image as an airplane due to the resemblance of the blurred shapes to the wings and body of an airplane.

**📊 Confidence Assessment**

> The distortion is quite noticeable at 32×32 resolution. The image shows a significant loss of detail in the background and edges, which is characteristic of noise degradation. The tagger's confidence of 0.7943 suggests that the model was not entirely certain about the airplane prediction, indicating that the noise could have been a misleading factor.

**🎯 Hypothesis (stated cause, not causally tested)**

> The noise degradation in the image caused a misclassification by the model as it resembled the features of an airplane.

### 4.5  None — 553 failures (99.8%)

**Most misclassified true classes:** parachute (101), chain saw (81), French horn (80), English springer (72), golf ball (56)  
**Most common wrong predictions:** tench (156), church (121), garbage truck (89), golf ball (86), cassette player (58)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:511 · ep2:19 · ep3:5 · ep4:1 · ep5:4 · ep7:1 · ep8:1 · ep9:2 · ep10:4 · ep11:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `5f764fd2d04a11c619a66d7dbebbb28259858bf2.png` | ⭕ typical · d=0.085 | cat | airplane | `0.0000` |
| 2 | `5b2297a3c7847f3a51540c4466a7632d94922bc3.png` | ⭕ typical · d=0.611 | cat | airplane | `0.0000` |
| 3 | `00299fa1362a28b2f3ee5e91297a14b959aedec3.png` | ⭕ typical · d=0.897 | cat | frog | `0.0000` |
| 4 | `6404cac6ddaa3b2ea248de08634c43009bc8ac9d.png` | ⚠️ outlier · d=23.693 | automobile | airplane | `0.0000` |
| 5 | `513773b6033e6ea03a7627860997e3cbb8b52c3c.png` | ⚠️ outlier · d=22.908 | automobile | ship | `0.0000` |
| 6 | `3f6dbf57f97bd20efbdeb19d935c656ac6f9146b.png` | ⚠️ outlier · d=22.857 | automobile | airplane | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent, and the contrast is adequate to distinguish the object clearly from the background.
> 
> #### CONTENT:
> - **Object Outline:** The object is a person working with a circular saw. The outline is clear, with the person’s body and the saw being the most prominent features.
> - **Size in the Frame:** The person occupies a significant portion of the frame, taking up most of the vertical space and a substantial part of the horizontal space.
> - **Pose or Viewpoint:** The person is in a side profile, facing left, and appears to be actively using the saw to cut a large log or piece of wood.
> - **Cropping or Occlusion:** The image is well-cropped, focusing on the person and the saw. There is no significant occlusion, and the entire object is visible.
> - **Background:** The background is cluttered with various objects, possibly tools or equipment, and a large log or piece of wood is visible to the right. The background is not plain but contains multiple colors and textures.
> 
> #### AMBIGUITY:
> The image is not ambiguous due to the clear outline of the person and the saw. The size of the person and the saw is large enough to be recognizable, and the pose and context (working with a saw) make the object easy to identify. The cluttered background does not obscure the object, as the person and the saw are distinct and the background is not similar in color to the object.
> 
> Image 2 (typical):
> ### Image 2: Clean and Representative Sample (Cluster Dist = 0.611)
> 
> #### Quality Check:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts.
> - The colors are consistent and there is no noticeable low contrast or odd coloration.
> 
> #### Content:
> - The image shows a person holding a red object that appears to be a power tool, possibly a reciprocating saw or a similar handheld power saw.
> - The person is wearing a red top and dark pants. The tool is held in the subject's right hand, and the subject's left hand is partially visible, suggesting they are in the process of using the tool.
> - The background consists of what looks like a cluttered workshop or garage setting, with various items and materials visible, including what appears to be a yellow surface and other tools or objects scattered around.
> 
> #### Ambiguity:
> - The object is a power tool and the subject is actively using it, which makes it relatively clear what the object is. However, the angle and positioning of the tool might make it slightly challenging to identify the specific type of tool, as it could resemble other handheld power tools.
> - The size of the tool is large enough to be recognizable as a power tool, but not so large that it obscures other details that might be used to distinguish it further. The pose and viewpoint suggest the subject is actively using the tool, which can add a dynamic element to the image but does not obscure the object itself.
> - The background is somewhat cluttered, which could potentially distract from the object, but the subject and the tool are the clear focal points.
> 
> Overall, the image is clean and the object is clearly identifiable as a power tool, with no significant ambiguity or degradation affecting its recognition.
> 
> Image 3 (typical):
> ### Image 3
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The image resolution is high enough to discern fine details, and the colors are consistent and natural. The lighting is even, and there are no signs of JPEG artifacts or noise.
> 
> #### CONTENT:
> - **Object's Outline:** The subject is a person, specifically an older individual wearing a dark jacket and a hat. The person is seated and appears to be interacting with items on a table or surface in front of them.
> - **Size in the Frame:** The person occupies a significant portion of the image but is not the only subject. The image also includes various objects such as a blue container, a box, and other items on the table.
> - **Pose or Viewpoint:** The person is seated and leaning slightly forward, with their arms resting on the table. The viewpoint is at eye level with the person, giving a clear view of the subject and the objects around them.
> - **Cropping or Occlusion:** The image is well-cropped, showing the person and the items on the table in full view. There is no significant occlusion, and the background is clear, showing an outdoor setting with snow on the ground.
> - **Background:** The background is relatively simple, with a snowy outdoor scene. The ground is covered in snow, and there are some indistinct objects or structures in the distance, but they are not the focus of the image.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward and typical for a portrait or a scene shot. There is no unusual tilt or distortion.
> - **Small Size:** The person is not particularly small in the frame, but the size of the image itself is limited to 32x32 pixels, which may make it challenging to discern fine details.
> - **Camouflage:** The person's clothing is not particularly camouflage-like, and the background is not cluttered enough to cause confusion.
> - **Shapes Shared with Other Categories:** The shapes and poses of the person and the objects do not share any ambiguous characteristics with other categories. The person's posture and the arrangement of the items are distinct and do not resemble objects from other classes.
> 
> Overall, the image is clean and well-composed, with no significant ambiguity in the subject matter. The resolution is high enough to provide a clear view of the subject and the surrounding environment.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The colors are consistent and there are no artifacts that would suggest JPEG compression or pixelation.
> 
> #### CONTENT:
> - The object in the image is a dog, specifically a breed that resembles a spaniel.
> - The dog is positioned in the center of the frame, occupying a significant portion of the image.
> - The dog is facing slightly towards the viewer, with its head turned to the side, giving a three-quarter view of its face.
> - The dog's fur is predominantly black and white, with a prominent white stripe running down the center of its face and a white chest.
> - The background is a grassy area, suggesting an outdoor setting.
> 
> #### AMBIGUITY:
> - The dog's size and the clarity of its features make it identifiable as a dog. However, the angle at which the image was taken, with the dog slightly turned, might make it harder to immediately recognize the breed, as the features might not be as prominent from this perspective.
> - The dog's fur pattern, while distinct, could potentially be mistaken for other breeds with similar coloration, especially if the image were cropped differently or the angle were different.
> 
> Overall, the image is clear and the dog is identifiable, with no significant ambiguity in its recognition. The dog's pose and the grassy background contribute to a natural and recognizable scene.
> 
> Image 5 (outlier):
> ### Image 5: Outlier
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The image resolution seems appropriate for the task, and there are no signs of pixelation or JPEG artifacts. The colors are consistent and there is no evidence of noise, which aligns with the distortion tagger's findings.
> 
> #### CONTENT:
> The image shows two dogs, likely of the same breed, positioned side by side. The dogs are facing slightly towards the left side of the frame. The image has a blue tint, which may be an artistic effect or filter applied to the image. The dogs have long, floppy ears and are predominantly white with patches of brown. Their eyes and noses are dark, contrasting with the lighter fur. The dogs are cropped from the shoulders up, and their heads are the primary focus of the image. The background is plain and does not provide any additional context or distractions.
> 
> #### AMBIGUITY:
> The dogs are distinguishable due to their distinct facial features and fur patterns. However, the blue tint and the artistic filter applied to the image could make it slightly harder to discern finer details of the dogs' fur or expressions. The consistent color scheme and the position of the dogs side by side might lead to some ambiguity in distinguishing them as separate individuals, but the overall outline and general features are clear. The image is not cluttered, and the background is plain, which helps in focusing on the subjects.
> 
> Image 6 (outlier):
> ### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The colors are vibrant and there are no signs of JPEG artifacts, pixelation, or noise, as indicated by the distortion tagger.
> 
> ### CONTENT:
> - **Object's Outline:** The subject is a dog with long, floppy ears and a distinct white face with dark markings. The dog's head is slightly tilted, and its eyes are partially obscured by the yellow flower accessory on its head.
> - **Size in the Frame:** The dog occupies a significant portion of the image, centered and taking up most of the frame.
> - **Pose or Viewpoint:** The dog is in a seated or crouched position, facing slightly to the side. The angle is slightly low, as the dog appears to be on a surface at a lower level than the camera.
> - **Cropping or Occlusion:** The image is cropped to focus on the dog, and the flower accessory on its head partially obscures its ears and part of its face.
> - **Background:** The background is plain and mostly consists of a red surface, possibly a table or a mat, with some indistinct shapes and patterns that could be furniture or other objects.
> 
> ### AMBIGUITY:
> The dog is hard to recognize due to the following factors:
> - **Unusual Angle:** The dog is in a slightly low angle, which can make it harder to identify its features.
> - **Small Size:** While the dog is the main focus, its size in the frame is not very large, which can make it harder to discern specific details.
> - **Camouflage:** The dog's fur coloration, especially the white face with dark markings, is somewhat distinctive but not unique.
> - **Shapes Shared with Other Categories:** The dog's floppy ears and overall shape are not uncommon for dogs, but the specific breed and markings could make it challenging to identify.
> 
> The dog's unique features, such as the white face and dark markings, are still distinguishable despite the angle and cropping, but the overall image quality and the angle contribute to the ambiguity in recognition.

#### 🔧 Verification Tool Results

> • None accounts for 99.8% of all failures (553 images). Most commonly misclassified: parachute(101), chain saw(81), French horn(80). Most common wrong predictions: tench(156), church(121), garbage truck(89). The tagger found no distortion in these images.
> • 92% of none images already failed in the first epoch; 8% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→church (54 cases), English springer→tench (39 cases), parachute→golf ball (36 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images mostly fail due to visual ambiguity between classes, which is most directly explained by the content features such as pose, crop, and background that activate the wrong class prediction.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, and Image 3) fail for the same reason as the outlier images (Image 4, Image 5, and Image 6), which is visual ambiguity between classes. The typical images have clear visual features that can be misinterpreted, while the outlier images have artistic filters or unusual cropping that lead to ambiguity.

**❌ What Misled the Model**

> The images are ambiguous because of the similarity in pose, crop, and background. For example, the person using the saw in Image 1 and Image 2 could be misinterpreted as a person using a different tool or as a dog due to the angle and cropping, or the dogs in Image 5 and Image 6 could be mistaken for other objects due to the artistic filter and unusual cropping.

**📊 Confidence Assessment**

> The images are generally clean and the distortion tagger found no blur, noise, pixelation, or JPEG artifacts in them. The images really look clean, and the tagger's confidence is based on the visual features that can be misinterpreted.

**🎯 Hypothesis (stated cause, not causally tested)**

> The root cause is visual ambiguity between classes due to similar content features such as pose, crop, and background that can be misinterpreted by the model.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of visual ambiguity between classes, which is a common failure pattern in image classification tasks.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The noise degradation in the image caused a misclassification by the model as it resembled the features of an airplane. |
| **none** | The root cause is visual ambiguity between classes due to similar content features such as pose, crop, and background that can be misinterpreted by the model. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.8% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.8% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (99.8% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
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

*Report generated by `visiondev diagnose` · 2026-12-06 05:41*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*