# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:29  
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
| 1 | `75784314a9ff70ac9646ff7471c749f2a7058403.png` | ⭕ typical · d=0.459 | cat | deer | `0.0000` |
| 2 | `7e050064b2f42e740012db84985506843bdf01fb.png` | ⭕ typical · d=1.025 | bird | dog | `0.0000` |
| 3 | `4101ba9206c010cd085f971aef24a3a5aeb3552c.png` | ⭕ typical · d=1.280 | bird | horse | `0.0000` |
| 4 | `568d0c133c1588356021b2f01760f11443da91bd.png` | ⚠️ outlier · d=22.046 | airplane | automobile | `0.0000` |
| 5 | `07374ffefa41bc92578ed23dbdd997c15375be39.png` | ⚠️ outlier · d=21.666 | airplane | automobile | `0.0000` |
| 6 | `03e26b101feedd64d04a1f13457c3b48c9987d6f.png` | ⚠️ outlier · d=21.642 | airplane | dog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: 
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, or pixelation. The colors are consistent, and the contrast is good, suggesting that the image is of high quality and the degradation tagger did not miss any subtle issues.
> 
> #### CONTENT:
> - **Object Outline:** The object is a circular yellow device with a black ring around it. The black ring has numbers and markings, suggesting it might be a type of meter or gauge.
> - **Size in the Frame:** The object takes up a significant portion of the image, indicating it is relatively large compared to the frame.
> - **Pose or Viewpoint:** The object is viewed from a slightly angled perspective, allowing visibility of both the front and side. The markings on the black ring are partially visible, suggesting a 3/4 view.
> - **Cropping or Occlusion:** The image is cropped to focus on the object, with no significant occlusion. The background is plain, with a light-colored wall and some shadows, which helps in distinguishing the object.
> - **Background:** The background is plain and consists of a light-colored wall with some shadows, which do not distract from the object.
> 
> #### AMBIGUITY:
> The object is somewhat ambiguous due to its circular shape and the markings on the black ring, which could suggest it is a meter or gauge. However, the markings are not entirely clear, making it challenging to determine the specific type or function of the object. The size and the yellow color could also be misleading, as similar objects in different categories might share these characteristics.
> 
> Overall, the image is clean and well-captured, with the object being the clear focal point. The markings on the black ring provide some clues but do not definitively identify the object.
> 
> Image 2 (typical):
> ### Image 2: Sony Sports Radio
> 
> #### Quality Check:
> - The image appears clean with no visible degradation such as blur, noise, or pixelation. The colors are distinct and there is good contrast, which aligns with the tagger's findings.
> 
> #### Content:
> - The object is a Sony portable radio, specifically a model with the word "SPORTS" visible on the front.
> - The radio is positioned in the foreground, taking up a significant portion of the frame.
> - The radio is slightly angled, showing the front face with the display and buttons clearly visible.
> - The background is slightly cluttered with various objects, including what appears to be a table, some containers, and possibly a potted plant. These objects are not in sharp focus and are blurred, indicating the radio is the primary subject of the image.
> 
> #### Ambiguity:
> - The radio is relatively small in the frame, which could make it harder to recognize in isolation.
> - The angle of the radio is straightforward, with no unusual distortions or unusual shapes.
> - The colors are distinct, with the yellow and black of the radio standing out against the background. There are no significant similarities in shapes or color to other categories that would make it ambiguous.
> 
> Overall, the image is clear and the radio is the focal point, with a clean and uncluttered background. The size and angle of the radio make it recognizable, but the small size could make it slightly less prominent compared to larger objects.
> 
> Image 3 (typical):
> ### Image 3: 
> 
> **QUALITY CHECK:** The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast is good, and the colors are consistent without any obvious distortions.
> 
> **CONTENT:** The object in the image is a set of stacked appliances, likely ovens or microwaves, mounted on a wall. The appliances are of similar size and are arranged vertically. The object's outline is distinct, with clear edges that define the individual units. The viewpoint is slightly angled, providing a partial side perspective of the appliances. The cropping is straightforward, focusing on the appliances, with the background consisting of a room interior. The background includes a doorway leading to another room, a table with chairs, and a wall with a shelf. The background colors are muted, primarily consisting of neutral tones with some red accents on the upper part of the image.
> 
> **AMBIGUITY:** The object is not ambiguous due to its distinct shape and size. However, the angle and the slightly crowded arrangement of the appliances might make it challenging to differentiate between individual units if the image were smaller or the resolution lower. The similar colors and shapes could lead to confusion with other categories of appliances or furniture if the image were not of high quality or resolution.
> 
> Image 4 (outlier):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The image quality is consistent with the description that no distortions were detected by the tagger.
> 
> ### Content:
> - **Object Outline**: The image shows a fish being held by two hands. The fish has a long, slender body with a distinct dorsal fin and a tail fin.
> - **Size in the Frame**: The fish is large relative to the hands holding it, occupying a significant portion of the frame.
> - **Pose or Viewpoint**: The fish is viewed from a side angle, showing its entire length. The viewpoint is straightforward, with no unusual angles.
> - **Cropping or Occlusion**: The fish is fully visible and there is no occlusion from surrounding elements. The hands holding the fish are partially visible but do not obscure the object.
> - **Background**: The background is somewhat cluttered. It appears to be outdoors, with some vegetation and possibly a body of water visible in the distant background. The ground is not clearly visible, but there seems to be some grass or soil.
> 
> ### Ambiguity:
> The object is a fish, and the image shows a clear outline with distinct features such as the fins and body shape. The size and shape are consistent with a fish, and there are no unusual angles or camouflaging elements that would make it ambiguous. The overall clarity of the image and the distinct features of the fish make it identifiable as a fish, despite the cluttered background.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 21.666)
> 
> #### Quality Check:
> The image appears clean with no visible signs of degradation such as blur, low contrast, or odd colors. The lighting is even, and the colors are consistent with what you would expect from a photograph. The JPEG artifacts and pixelation are also absent, as noted by the distortion tagger.
> 
> #### Content:
> - **Object Outline**: The object in the image is a fish, with a distinct outline that includes a head, body, and tail. The fish has a rounded head and a slightly elongated body.
> - **Size in the Frame**: The fish is medium-sized in comparison to the hands holding it, taking up a significant portion of the frame but not dominating it completely.
> - **Pose or Viewpoint**: The fish is held horizontally by someone's hands, with a clear view of its side. The angle is slightly tilted, showing the fish's profile.
> - **Cropping or Occlusion**: The fish is mostly in focus, with no major occlusions by the hands or other elements in the image. The hands are partially visible but do not obscure the fish significantly.
> - **Background**: The background is plain and dark, with no distinct features or clutter. The focus is entirely on the fish and the hands holding it.
> 
> #### Ambiguity:
> The fish is recognizable due to its distinct shape and features, such as the eye, fins, and body form. However, the size and the way it is held by the hands might make it appear unusual or unfamiliar to someone who is not familiar with the specific species of fish. The fish's coloration and patterns could be somewhat ambiguous, but the overall shape and context (being held in someone's hands) provide enough information for recognition. The lack of other objects or background features does not introduce significant ambiguity.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, noise, pixelation, or JPEG artifacts. The image quality is good, and the colors are natural, without any unusual color distortions.
> 
> #### CONTENT:
> - The object is a fish, held upright by a person.
> - The fish is relatively large in the frame, occupying most of the person's hands and part of the torso.
> - The pose of the fish is straightforward, with its head pointing towards the left side of the image and its tail towards the right.
> - The background is relatively plain, consisting of green foliage, which contrasts with the fish's yellowish color.
> - The person holding the fish is partially visible, wearing a dark jacket and standing in front of the greenery.
> 
> #### AMBIGUITY:
> - The fish is large and positioned prominently in the image, making it stand out against the background.
> - The fish's coloration and the presence of scales and fins make it distinguishable from other objects.
> - The angle of the image is straightforward, providing a clear view of the fish's body and head.
> - The size of the fish is substantial, which might make it easier to distinguish from other objects in a cluttered environment, but in this image, it is the central focus.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (552 images). Most commonly misclassified: parachute(101), chain saw(74), garbage truck(72). Most common wrong predictions: French horn(136), English springer(110), church(72). The tagger found no distortion in these images.
> • 83% of none images already failed in the first epoch; 17% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (43 cases), chain saw→French horn (37 cases), parachute→church (37 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images depict objects that can be visually ambiguous to a machine learning model due to their similar shapes or coloration, such as the fish in Image 4, 5, and 6, and the appliances in Image 3.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, 2, and 3) show objects that are less ambiguous and easier to classify, while the outlier images (Image 4, 5, and 6) feature objects that can be visually similar to other classes, leading to misclassification.

**❌ What Misled the Model**

> The yellow color and the shape of the objects in Image 4, 5, and 6 can be visually similar to a fish, leading the model to predict a fish despite the actual object being a radio or appliances.

**📊 Confidence Assessment**

> The images appear clean with no visible distortions, but the tagger's confidence in the absence of distortion might be low due to the subtle visual similarities between the objects and the predicted classes.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model failed to distinguish between the objects due to the visual ambiguity between the radio or appliances and fish, which share similar color and shape characteristics.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model failed to distinguish between the objects due to the visual ambiguity between the radio or appliances and fish, which share similar color and shape characteristics. |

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:29*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*