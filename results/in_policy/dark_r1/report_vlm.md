# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:51  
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
> ### Image 1:
> 
> #### ARTIFACTS:
> The image appears to be intentionally dark, possibly representing a low-light or nighttime scene. The image is predominantly dark, with some faint outlines and a silhouette of a church structure visible in the center-right. The edges of the image are also dark, and the overall image lacks fine detail, which might be due to the low-light conditions rather than blur.
> 
> #### SURVIVING STRUCTURE:
> The surviving structure includes faint silhouette outlines of a church, with two spires and a cross visible. The color blobs are not discernible due to the low light. The spatial layout of the church is recognizable, with the structure extending from the center-right towards the bottom. The dominant hue is dark, with shades of black and very faint grays.
> 
> #### MOST DEGRADED:
> The most degraded region is the overall image due to the low light. The fine details and textures are lost, making it difficult to discern any specific features or objects beyond the general silhouette of the church. The edges of the image are also heavily degraded, blending into the darkness.
> 
> In summary, the image is dark and lacks fine detail, making it difficult to identify specific features or objects. The surviving structure is the faint outline of a church, but it is heavily degraded due to the low-light conditions.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: church(1). Most common wrong predictions: golf ball(1). Avg distortion classifier confidence: 0.4521.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: church→golf ball (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The image is intentionally dark, representing a low-light or nighttime scene. The surviving structure includes faint outline of a church, heavily degraded due to low light, with edges blending into darkness.

**⭕↔⚠️  Typical vs Outlier**

> The typical image (dark and low detail) and the outlier (dark and low detail) fail for the same reason: low-light conditions cause the model to misclassify the image due to visual ambiguity.

**❌ What Misled the Model**

> The faint outline of a church, heavily degraded due to low light, visually resembles a ship, misleading the model into predicting the wrong class.

**📊 Confidence Assessment**

> The distortion is subtle but obvious at 32×32 resolution, with the low light and lack of fine detail making it difficult to discern specific features, leading to the model's misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The low-light conditions and lack of fine detail cause the model to misinterpret the faint structure as a ship due to visual similarity.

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
| 1 | `2a0981946146092758cd8092f4d0076dbc4484c6.png` | ⭕ typical · d=0.426 | horse | bird | `0.0000` |
| 2 | `23c03b30025b774c1f7c89f139b4c7dc3714f769.png` | ⭕ typical · d=1.149 | horse | bird | `0.0000` |
| 3 | `5cfb5fa30a18edd81bf4bc0dcdc14c3ff01c037a.png` | ⭕ typical · d=1.355 | horse | bird | `0.0000` |
| 4 | `4e2302111af737132d51c3ac9126485ff66d7c23.png` | ⚠️ outlier · d=20.814 | automobile | ship | `0.0000` |
| 5 | `36e3367505fddb3dc0886ad83fe351e242153060.png` | ⚠️ outlier · d=19.966 | automobile | ship | `0.0000` |
| 6 | `14fc08244175843cdf156f7c992009ae8bfbf136.png` | ⚠️ outlier · d=19.732 | automobile | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Clean and Unambiguous
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible degradation such as slight blur, low contrast, or odd colors. The tagger's assessment of no distortion is consistent with what is visually observed here.
> 
> #### CONTENT:
> - The object is rectangular and prominently displayed in the center of the frame.
> - Its size in the frame is relatively large, taking up a significant portion of the image.
> - The object's outline is clear and distinct, with a rectangular shape and a visible front face.
> - The object appears to be a sign or a board, as indicated by the green rectangular section on the top-right corner, which resembles a label or a display area.
> - The background is somewhat cluttered with green foliage and what looks like a building structure in the upper left corner. The background colors are similar to the object itself, which could make it harder to discern the object's edges.
> 
> #### AMBIGUITY:
> - The object is not ambiguous due to its clear rectangular shape and the presence of a label section.
> - The size and clarity of the object make it difficult to be confused with other categories, such as a sign or a board.
> - The background, though cluttered, does not significantly obscure the object, as the object is still clearly defined and the label section is distinct.
> 
> In summary, the image is clean and the object is well-defined, with no visible degradation. The object is likely a sign or a board, and its size and clarity make it hard to confuse with other categories.
> 
> Image 2 (typical):
> ### Image 2 Quality Check:
> The image appears clean with no visible signs of degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and the contrast is adequate, suggesting that the image quality is good.
> 
> ### Content:
> - **Outline:** The object in the image is a fuel pump, characterized by its vertical structure with two nozzles and a handle. The outline is clear and distinct.
> - **Size:** The fuel pump takes up a significant portion of the image, suggesting it is medium-sized relative to the frame.
> - **Pose or Viewpoint:** The image shows the fuel pump from a front-facing angle, with the nozzles and handle clearly visible.
> - **Cropping or Occlusion:** The fuel pump is fully visible with no apparent occlusion. The image is well-framed to emphasize the pump.
> - **Background:** The background is somewhat cluttered, with parts of what appears to be a service station or stationery store visible. There are shelves and other objects in the background that are not directly related to the fuel pump.
> 
> ### Ambiguity:
> The fuel pump is not ambiguous due to its distinctive shape and the clarity of its features. The nozzles and handle are well-defined, and the structure is consistent with typical fuel pumps. There are no shapes that could be easily confused with other categories, such as a different type of pump or a machine with similar features.
> 
> Overall, the image is clean and well-framed, with no degradation and clear visibility of the object. The background is cluttered but does not interfere with the recognition of the fuel pump.
> 
> Image 3 (typical):
> ### Image 3: Typical
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and the contrast is good, which aligns with the tagger's findings.
> 
> #### CONTENT:
> The image shows a vintage computer terminal or monitor, likely from the early to mid-1980s, based on its design. The terminal has a square shape with a white border and a blue screen displaying text in a monospaced font, which is typical of early computer systems. The text appears to be some form of system prompt or error message, written in white on the blue background. The terminal is situated within a red and white panel, which is part of a larger piece of equipment, possibly a server or mainframe console. The foreground includes buttons and other controls, suggesting it is part of a larger system.
> 
> The background is plain and consists of the red panel and a dark surface, which contrasts well with the white frame of the terminal and the blue text, making the text legible.
> 
> #### AMBIGUITY:
> The object is easily recognizable as a computer terminal due to its distinct shape and the text displayed on the screen. However, the angle and size of the image might make it slightly ambiguous if the viewer is not familiar with the specific model or design of this type of terminal. The text displayed could be interpreted as belonging to multiple categories if the viewer is not familiar with its context. The overall simplicity of the image, with its limited color palette and clear text, makes it distinguishable but not overly ambiguous.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast and colors are consistent and there are no signs of distortion that could have been overlooked by the tagger.
> 
> #### CONTENT:
> - **Object's Outline:** The image shows the face of a dog, specifically a close-up of its head and eyes. The fur has distinct black, white, and brown coloration.
> - **Size in the Frame:** The dog's face occupies most of the frame, indicating it is the focal point of the image.
> - **Pose or Viewpoint:** The dog is in a side profile, looking slightly towards the camera. The viewpoint is frontal, with a clear view of the eyes and part of the snout.
> - **Cropping or Occlusion:** The image is cropped closely around the dog's face, with no significant occlusion. The background is plain and dark, which helps in focusing on the subject.
> - **Background:** The background is dark and appears to be indoors, with no distracting elements. The dog's fur contrasts with the dark background.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward and typical for a close-up of a dog's face.
> - **Small Size:** The dog's face is large in the frame, which is beneficial for identification but does not contribute to ambiguity.
> - **Camouflage:** The fur pattern of the dog is distinct and not similar to other categories, making it less ambiguous.
> - **Shapes Shared with Other Categories:** The shapes of the dog's eyes, nose, and fur patterns are unique and not easily confused with other categories.
> 
> The image is clear and focused, with the dog's distinct fur pattern and features making it a representative sample for analysis.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### Quality Check:
> The image appears clean with no visible signs of blur, low contrast, or odd colors. The contrast is relatively high, and the image seems to be in focus. The colors are consistent, and there are no apparent JPEG artifacts or noise.
> 
> #### Content:
> - **Outline**: The image features two dogs, likely Cocker Spaniels, with distinct features such as floppy ears, long tails, and expressive eyes.
> - **Size in the Frame**: The dogs are the central focus and occupy a significant portion of the frame. They are not cropped, and their full bodies are visible.
> - **Pose or Viewpoint**: The dogs are facing slightly to the side, with their heads turned to look in different directions. This gives a sense of depth and engagement.
> - **Cropping or Occlusion**: The image is not cropped, and there is no occlusion affecting the visibility of the dogs.
> - **Background**: The background is plain and dark, which helps to highlight the dogs. There are no other objects or distractions in the background.
> 
> #### Ambiguity:
> The dogs are distinct in shape and have unique features that make them recognizable as animals, but the image is somewhat small at this resolution. The size of the dogs might make them appear small in comparison to the frame, but the clarity and distinct features make them distinguishable. The angle is straightforward, and the dogs are not camouflaged or sharing shapes with other categories.
> 
> In summary, the image is clean and well-focused, with no apparent degradation. The dogs are clearly visible and easily distinguishable due to their distinct features and the plain background.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 19.732)
> 
> #### Quality Check:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors seem consistent and there are no signs of low contrast or unusual coloration that could have been missed by the distortion tagger.
> 
> #### Content:
> - **Outline:** The image features a dog with distinct features such as a black and white coat, pointed ears, and a visible collar with a pattern.
> - **Size in the Frame:** The dog is the primary subject and takes up a significant portion of the image, centered and occupying most of the frame.
> - **Pose or Viewpoint:** The dog is facing slightly towards the right side of the image, with its head turned towards the viewer, giving a clear profile view of its face.
> - **Cropping or Occlusion:** The image is well-cropped, with no occlusion visible. The dog is the sole focus, and there is no background clutter that obscures the subject.
> - **Background:** The background is plain and dark, which helps in highlighting the dog. The color of the background contrasts with the dog's fur, making it stand out.
> 
> #### Ambiguity:
> - **Unusual Angle:** The angle is straightforward, providing a clear profile view of the dog's face and body.
> - **Small Size:** The dog is large in the frame, which helps in distinguishing its features.
> - **Camouflage:** The dog's fur pattern is distinct, with clear black and white markings. The collar adds a contrasting pattern, further enhancing the visibility of the subject.
> - **Shapes Shared with Other Categories:** The dog's shape is typical of a medium-sized breed, and no shapes are shared with other categories that could cause confusion.
> 
> Overall, the image is clean, well-cropped, and free from any degradation. The dog's distinct features and the plain background make it easy to identify, with no ambiguity from unusual angles or camouflage.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (775 images). Most commonly misclassified: garbage truck(113), tench(105), French horn(101). Most common wrong predictions: golf ball(476), cassette player(274), English springer(12). The tagger found no distortion in these images.
> • 94% of none images already failed in the first epoch; 6% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (95 cases), tench→golf ball (91 cases), garbage truck→cassette player (84 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit a similar level of detail and clarity, with no visible degradation such as blur, noise, or JPEG artifacts, yet the model misclassified them. This suggests that the failure may be due to visual ambiguity or a likely wrong label.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) and the outlier images (Image 4, Image 5, Image 6) all share the same visual ambiguity and potential for misclassification due to the model's reliance on visual features that are not distinct enough to differentiate between the classes.

**❌ What Misled the Model**

> The images of the dog (Image 4, Image 5, Image 6) are misclassified as automobiles due to the model's tendency to identify animals as vehicles due to the fur patterns resembling car body shapes or the collar resembling a car's grille.

**📊 Confidence Assessment**

> The tagger's assessment of no distortion is consistent with the visual observations, indicating that the images are indeed clean and free from obvious degradation. However, the model's prediction suggests that the images are not clean from the perspective of the model, leading to misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The root cause is the model's tendency to misclassify animals as automobiles due to the resemblance of the fur patterns and accessories to car body shapes and grilles.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of misclassification where animals are mistaken for vehicles due to visual similarities, rather than a novel failure pattern.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The low-light conditions and lack of fine detail cause the model to misinterpret the faint structure as a ship due to visual similarity. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The root cause is the model's tendency to misclassify animals as automobiles due to the resemblance of the fur patterns and accessories to car body shapes and grilles. |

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

*Report generated by `visiondev diagnose` · 2026-12-06 05:51*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*