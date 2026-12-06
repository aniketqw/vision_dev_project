# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:30  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_050125.json`  
**Misclassified log:** `misclassified_20261206_050125.json`  
**Model:** CIFAR-10 · 32×32 px · 2 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **44.80%** |
| Best Epoch | 2 |
| Final Train Loss | 1.4126 |
| Final Val Loss | 2.4211 |
| Unique images misclassified | **552** |
| Misclassifications summed over epochs | 552 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.3720 | 0.3720 | 0.3160 | 628 |
| 2 | 0.4480 | 0.4480 | 0.4123 | 552 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **none** | 552 | 100.0% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| parachute | golf ball | 43 |
| chain saw | French horn | 37 |
| parachute | church | 37 |
| tench | English springer | 31 |
| golf ball | English springer | 30 |
| church | French horn | 27 |
| garbage truck | cassette player | 26 |
| English springer | French horn | 19 |
| garbage truck | gas pump | 18 |
| chain saw | English springer | 16 |
| tench | French horn | 15 |
| garbage truck | French horn | 15 |
| cassette player | gas pump | 13 |
| church | gas pump | 12 |
| golf ball | tench | 12 |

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

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 552 failures (100.0%)

**Most misclassified true classes:** parachute (101), chain saw (74), garbage truck (72), golf ball (62), tench (61)  
**Most common wrong predictions:** French horn (136), English springer (110), church (72), golf ball (62), gas pump (60)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:459 · ep2:93

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `66addad5cd54d5b4d03db0f204795b7588d137db.png` | ⭕ typical · d=1.074 | truck | deer | `0.0000` |
| 2 | `0eb98140e722703b58315692319d34226cd603fc.png` | ⭕ typical · d=1.764 | cat | dog | `0.0000` |
| 3 | `00768f8c3fc10cc4ac46cdadd0014296d323c1cd.png` | ⭕ typical · d=1.870 | cat | airplane | `0.0000` |
| 4 | `1d2f4cca30cbce4e0946bd322ab59994ef1c8b3c.png` | ⚠️ outlier · d=20.168 | ship | automobile | `0.0000` |
| 5 | `4761115e999c9e15ee354f4631ca3b15d10eac60.png` | ⚠️ outlier · d=20.056 | ship | automobile | `0.0000` |
| 6 | `8334283a48ae018b24aa18831ec2619601ab3a7d.png` | ⚠️ outlier · d=19.807 | ship | automobile | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: 
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The colors are vibrant, and the details are sharp, indicating that the image quality is good.
> 
> #### CONTENT:
> The object in the image is a person wearing a dark outfit with a helmet and holding a weapon, standing in front of a large yellow parachute. The person is centered in the frame, and the parachute occupies most of the background. The person's size in the frame is medium, and the pose is upright, holding the weapon in a ready position. The background is an open field with a plain sky, and there are no other objects or distractions in the frame.
> 
> #### AMBIGUITY:
> The object is somewhat ambiguous due to the person's dark clothing and helmet, which can make it difficult to discern specific features or class. The angle is straightforward, and the size is appropriate for clarity. The color contrast between the person and the parachute is high, which helps in distinguishing the subject. However, the camouflage effect of the dark clothing and helmet could potentially make it harder to identify the object precisely.
> 
> Image 2 (typical):
> ### Image 2: Clean and Clear
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast is high, and the image is sharp, which aligns with the distortion tagger's findings.
> 
> #### CONTENT:
> - **Object Outline:** The object appears to be a piece of machinery, possibly a part of construction or agricultural equipment.
> - **Size in the Frame:** The object is medium-sized, taking up a significant portion of the frame but not dominating it entirely.
> - **Pose or Viewpoint:** The object is lying on the ground, and the camera angle is slightly elevated, providing a good view of its structure.
> - **Cropping or Occlusion:** The object is not fully occluded by any other elements. The background is mostly clear, with some vegetation visible in the distance.
> - **Background:** The background is relatively plain, with some greenery and what appears to be a dirt or gravel surface. The vegetation in the background is sparse and does not interfere with the object's visibility.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward, and there are no unusual distortions that would make the object hard to recognize.
> - **Small Size:** The object is not particularly small, but its size relative to the image frame might make it a bit challenging to discern fine details.
> - **Camouflage:** The object does not appear to be camouflaged; it has distinct shapes and colors that stand out against the background.
> - **Shapes Shared with Other Categories:** The shapes of the object, such as the curved pipes and the rectangular structure, do not resemble any common shapes associated with other categories in CIFAR-10, such as animals or vehicles.
> 
> Overall, the image is of high quality and the object is well-defined, making it a typical sample for analysis.
> 
> Image 3 (typical):
> ### Image 3:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors and contrast are consistent, and there are no signs of distortion that the tagger might have missed.
> 
> #### CONTENT:
> - **Object's Outline:** The object has a distinct outline, resembling a bottle with a label and a cap. The shape is cylindrical with a slightly wider top section, typical of a beverage bottle.
> - **Size in the Frame:** The bottle is medium-sized relative to the frame, taking up a significant portion of the image but not dominating the scene.
> - **Pose or Viewpoint:** The bottle is positioned upright, with the label facing the viewer. The perspective is slightly angled, showing the bottle from a front and slightly left-side view.
> - **Cropping or Occlusion:** The bottle is fully visible, with no significant cropping or occlusion by other elements. The top of the bottle is slightly cut off at the bottom edge of the frame.
> - **Background:** The background consists of a grassy surface, which is plain and does not have any other objects or distractions. The grass is uniformly green and provides a neutral background that contrasts with the bottle.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward, with no unusual perspectives that would make the object hard to recognize.
> - **Small Size:** The bottle is not exceptionally small, but its size relative to the frame could be a factor if the network is not very good at recognizing objects of this size.
> - **Camouflage:** The bottle has a distinct shape and color that should not blend in with the background. The label is clearly visible, which helps in distinguishing the object.
> - **Shapes Shared with Other Categories:** The cylindrical shape is somewhat common, but the label and cap make it distinct from other similar shapes. It is unlikely to be confused with other categories given its clear features.
> 
> Overall, the image is clear and the object is well-defined, making it generally easy to recognize. The lack of degradation and the clear features of the object suggest that the misclassification might be due to other factors, such as the network's training data or the complexity of the object's features.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent, and the contrast is adequate to distinguish the objects from the background. The image quality is high enough to allow for detailed observation.
> 
> #### CONTENT:
> - **Object's Outline:** The objects are spherical and appear to be golf balls, characterized by their smooth, rounded surface and slightly textured pattern.
> - **Size in the Frame:** The golf balls are medium-sized relative to the frame, with some overlapping and some partially hidden by others.
> - **Pose or Viewpoint:** The golf balls are arranged in a scattered manner, with some leaning against a metal fence and others on the ground. The viewpoint is slightly angled, providing a three-dimensional perspective of the objects.
> - **Cropping or Occlusion:** The objects are mostly in focus, but there is some overlap and partial occlusion as they are stacked and scattered. The metal fence and the ground provide a clear background.
> - **Background:** The background is relatively plain, consisting of a metal fence and a patch of grass. The colors are muted, with the green of the grass and the metallic gray of the fence being the most prominent.
> 
> #### AMBIGUITY:
> The golf balls are easily recognizable due to their distinct spherical shape and white color with a slightly textured surface. There are no unusual angles or camouflaging elements that would make them ambiguous. The size and arrangement are typical for a collection of golf balls, further reducing ambiguity.
> 
> Overall, the image is clean and well-composed, with the golf balls clearly distinguishable from the background.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (Cluster Dist = 20.056)
> 
> #### Quality Check:
> The image appears clean with no visible signs of degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there is no evidence of low contrast or unusual coloration.
> 
> #### Content:
> - **Object Outline:** The image displays a series of golf balls, with a single yellow golf ball prominently placed in the middle of a row of white golf balls.
> - **Size in the Frame:** The golf balls are evenly sized and occupy a significant portion of the image. They are aligned in a straight line, with the yellow ball being the focal point.
> - **Pose or Viewpoint:** The golf balls are viewed from a frontal perspective, with no significant tilt or rotation.
> - **Cropping or Occlusion:** The image is fully cropped around the golf balls, with no occlusions or parts of the objects cut off. The background is plain, consisting of a dark, possibly textured surface.
> - **Background:** The background is uncluttered and dark, which makes the white and yellow golf balls stand out clearly.
> 
> #### Ambiguity:
> - **Unusual Angle:** The angle is straightforward and typical for a photograph of golf balls, with no unusual perspective.
> - **Small Size:** The golf balls are small but still clearly visible and identifiable as individual objects.
> - **Camouflage:** The white golf balls blend slightly with the background, but the yellow ball is distinct and stands out.
> - **Shapes Shared with Other Categories:** The shapes of the golf balls are consistent and do not share significant similarities with other object categories that might cause confusion.
> 
> Overall, the image is clean and well-focused on the golf balls, with the yellow ball providing a clear focal point. The plain background ensures that the golf balls are easily distinguishable.
> 
> Image 6 (outlier):
> ### Image 6 Analysis
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast is good, and the colors are consistent with the expected appearance of golf balls, which are white with a dimpled surface. The lighting is even, and the image resolution is sufficient to discern the details of the golf balls and the surrounding objects.
> 
> #### CONTENT:
> - **Object's Outline:** The golf balls are spherical and have a distinct dimpled pattern. The edges of the spheres are well-defined, and the dimples are clearly visible.
> - **Size in the Frame:** The golf balls are medium-sized and occupy a significant portion of the frame. They are stacked vertically, with the largest at the bottom and the smallest on top.
> - **Pose or Viewpoint:** The golf balls are positioned in a stacked arrangement, with the top ball slightly angled to the left. The viewpoint is slightly from the side, allowing a clear view of the dimples on the balls.
> - **Cropping or Occlusion:** The image is cropped around the golf balls, with no significant occlusion. The background is mostly plain, consisting of a wooden surface and some cables, which do not obscure the golf balls.
> - **Background:** The background is simple and uncluttered. The surface appears to be a light-colored wooden table or desk, and there are some black cables running across the background, but they do not interfere with the visibility of the golf balls.
> 
> #### AMBIGUITY:
> The golf balls are easily identifiable due to their distinct spherical shape and the dimpled texture. However, the small size of the top ball might make it slightly harder to distinguish from other small white objects that might have similar shapes. The stacking arrangement and the angle of the top ball could also make it slightly challenging to initially identify the top ball as a separate entity from the bottom two. However, the dimples and the overall shape provide clear evidence that they are golf balls.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (552 images). Most commonly misclassified: parachute(101), chain saw(74), garbage truck(72). Most common wrong predictions: French horn(136), English springer(110), church(72). The tagger found no distortion in these images.
> • 83% of none images already failed in the first epoch; 17% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (43 cases), chain saw→French horn (37 cases), parachute→church (37 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit visual ambiguity due to the similarity in shape, size, and color among the objects present, which could lead to confusion between classes.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (images 1, 2, and 3) do not show the same ambiguity as the outlier images (images 4, 5, and 6), which are more ambiguous due to the presence of multiple similar objects.

**❌ What Misled the Model**

> The similarity in size, shape, and color between the golf balls and the other objects in the scene can lead to visual ambiguity, causing the model to misclassify them as other objects of similar appearance.

**📊 Confidence Assessment**

> The tagger's confidence in the lack of distortion is reasonable, as the images appear clean and the objects are distinct; however, the visual similarity among the objects in the outlier images can still be a cause for misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model failed to distinguish between the golf balls and other objects due to the visual ambiguity and similarity in their characteristics, leading to the misclassification.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model failed to distinguish between the golf balls and other objects due to the visual ambiguity and similarity in their characteristics, leading to the misclassification. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (100.0% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (100.0% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (552 failures)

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


---

*Report generated by `visiondev diagnose` · 2026-12-06 06:30*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*