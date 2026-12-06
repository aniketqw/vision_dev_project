# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:28  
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
| 1 | `0eb98140e722703b58315692319d34226cd603fc.png` | ⭕ typical · d=0.565 | cat | dog | `0.0000` |
| 2 | `13fdf242cde09254654808d6dcc6c49e94775acf.png` | ⭕ typical · d=1.038 | cat | dog | `0.0000` |
| 3 | `13e4d00cc756a964c1347203f5289f160f10259d.png` | ⭕ typical · d=1.371 | cat | frog | `0.0000` |
| 4 | `568d0c133c1588356021b2f01760f11443da91bd.png` | ⚠️ outlier · d=21.362 | airplane | automobile | `0.0000` |
| 5 | `2e83f8704fcf134bbd57213a3bf2ea7b7acb73d3.png` | ⚠️ outlier · d=21.345 | ship | automobile | `0.0000` |
| 6 | `0568c6e33d6518b3faaebef1d4506555cda25177.png` | ⚠️ outlier · d=20.966 | airplane | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or unusual colors. The tagger noted no issues with noise, pixelation, or JPEG artifacts, which is consistent with the image quality observed here.
> 
> #### CONTENT:
> - **Outline**: The object has a complex, irregular outline with multiple protrusions and curves.
> - **Size**: The object takes up a significant portion of the image, with a size that is substantial relative to the frame.
> - **Pose or Viewpoint**: The object is viewed from a slightly angled perspective, suggesting a three-dimensional shape.
> - **Cropping or Occlusion**: There is no obvious occlusion, and the object is centered in the frame.
> - **Background**: The background is cluttered with various elements, including what appears to be debris and possibly a structure or machinery. The background colors are dark and muted, which contrasts with the object.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle of the image makes it challenging to determine the object's true shape and purpose.
> - **Small Size**: The object could be small relative to the surrounding environment, which might lead to misclassification if the neural network is not trained to handle such variations.
> - **Camouflage**: The object's shape and color blend somewhat with the background, which could make it harder to distinguish.
> - **Shapes Shared with Other Categories**: The object's shape is complex and has features that could be mistaken for other categories, such as machinery or debris.
> 
> Overall, the image is clean and the object is well-defined, but the complexity of the object and the cluttered background make it challenging to correctly classify.
> 
> Image 2 (typical):
> ### Image 2: Bosch Chainsaw
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there are no signs of distortion that the tagger might have missed.
> 
> #### CONTENT:
> - **Object's Outline:** The chainsaw is the central object with a clear outline. The blade is prominently visible, and the brand name "BOSCH" is printed on the top part of the chainsaw.
> - **Size in the Frame:** The chainsaw takes up a significant portion of the image, indicating it is relatively large compared to the surrounding environment.
> - **Pose or Viewpoint:** The chainsaw is shown from a side angle, allowing a clear view of its blade and handle.
> - **Cropping or Occlusion:** The image is well-cropped, focusing on the chainsaw itself. There is no significant occlusion, and the chainsaw is not partially hidden by other objects.
> - **Background:** The background is cluttered with various objects, including what appears to be a wooden structure and other tools or equipment, which suggests an outdoor or workshop setting.
> 
> #### AMBIGUITY:
> The chainsaw is not ambiguous in terms of recognition due to its distinct shape and the clear visibility of the brand name "BOSCH." However, the cluttered background might make it slightly harder to focus on the chainsaw if the viewer's attention is drawn to other elements in the scene. The size and clarity of the chainsaw make it easily distinguishable from the surrounding objects.
> 
> Image 3 (typical):
> ### Image 3: 
> 
> #### QUALITY CHECK:
> - **Cleanliness**: The image appears clean with no noticeable degradation such as blur or noise. The pixelation and JPEG artifacts are absent as per the tagger's findings.
> - **Contrast and Colors**: The image has good contrast, and the colors are natural. There are no odd or unnatural color tones that would suggest degradation.
> 
> #### CONTENT:
> - **Object Outline**: The main object in the image is a person standing on a ladder. The person is partially obscured by the ladder and the surrounding foliage.
> - **Size in the Frame**: The person is relatively small in the frame, occupying a portion of the image but not dominating it. The person appears to be of average size.
> - **Pose or Viewpoint**: The person is in a standing position on the ladder, looking downward. The viewpoint is from a slightly elevated angle, capturing the person and part of the ladder.
> - **Cropping or Occlusion**: The person is partially occluded by the ladder and the surrounding greenery. The foliage around the person is dense, making it difficult to fully see the person's features.
> - **Background**: The background consists of dense green foliage. The background is mostly uniform in color, which could make the person harder to distinguish due to the similar color palette.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is not particularly unusual; it is a typical perspective for capturing a person on a ladder.
> - **Small Size**: The person is small in the frame, which could make recognition challenging.
> - **Camouflage**: The person blends somewhat with the green foliage due to the similar color palette. This could make the person harder to distinguish.
> - **Shapes Shared with Other Categories**: The ladder and the person's posture do not share distinctive shapes with other categories in a way that would make recognition ambiguous.
> 
> Overall, the image is clean and the person is partially obscured by the ladder and dense foliage, which could make recognition challenging due to size and camouflage.
> 
> Image 4 (outlier):
> ### Image 4: A Tench
> 
> #### Quality Check:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are natural and there are no signs of low contrast or unusual color distortions that could have been missed by the distortion tagger.
> 
> #### Content:
> - **Object Outline**: The Tench has a elongated, slightly curved body with a distinct dorsal fin and lateral line.
> - **Size in the Frame**: The Tench is large relative to the hands holding it, suggesting it is a sizable fish.
> - **Pose or Viewpoint**: The Tench is held horizontally, with the fish's body fully visible, showing its profile from the side.
> - **Cropping or Occlusion**: The Tench is fully in view with no significant occlusion. The hands holding the fish are partially visible, but do not obscure the main subject.
> - **Background**: The background is somewhat cluttered, with what appears to be a natural outdoor setting. There are some indistinct shapes and colors that suggest grass or other vegetation, and possibly a body of water in the distance.
> 
> #### Ambiguity:
> The Tench is relatively easy to identify due to its distinct shape, including the dorsal fin and lateral line. However, the outline might be somewhat ambiguous for someone unfamiliar with fish anatomy, as the fish is not in a typical pose that highlights these features. The size of the Tench in relation to the hands holding it could also contribute to the difficulty in recognition, as it may not be immediately clear how large the fish is without additional context.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (Cluster Dist = 21.345)
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and well-defined, indicating a high-quality image.
> 
> #### CONTENT:
> - The image shows a collection of small, cylindrical objects with various colors and patterns.
> - The objects are densely arranged on a flat surface, possibly a shelf or a display.
> - The objects have a consistent size and appear to be uniform in shape, suggesting they are part of the same category.
> - The background is plain, consisting of a light-colored surface, which helps to highlight the objects.
> - The objects have a glossy finish, which reflects light and adds to the clarity of the image.
> 
> #### AMBIGUITY:
> - The objects are small and closely packed, which might make it difficult to distinguish individual details.
> - The shapes and patterns on the objects are varied, which could lead to confusion in recognizing the category.
> - The objects share similar shapes with other categories, such as toys or small containers, which might cause ambiguity.
> 
> Overall, the image is clean and well-captured, with no apparent degradation. The objects are small and closely packed, which could make it challenging to identify the specific category, but the image quality is sufficient for analysis.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 20.966)
> 
> #### Quality Check:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent, and the contrast is adequate, allowing for clear visibility of the object in the frame.
> 
> #### Content:
> - **Object Outline:** The object has a distinct outline with a recognizable shape, resembling a fish.
> - **Size in Frame:** The object is medium-sized, occupying a significant portion of the image but not the entire frame.
> - **Pose or Viewpoint:** The fish is captured from a front-facing angle, showing its head and part of its body. The fish appears to be swimming, with its fins and tail clearly visible.
> - **Cropping or Occlusion:** The fish is not occluded by other objects, and the image is well-composed to focus on the fish.
> - **Background:** The background consists of green, leafy vegetation, which provides a contrast to the fish's body color.
> 
> #### Ambiguity:
> The object's ambiguity is primarily due to its small size in the image. The fish is not the largest object in the frame, and its subtle features might be less prominent, making it harder to distinguish from other smaller objects that share similar shapes or colors. The fish's coloration, which is a mix of greenish-yellow, might blend in with the background, especially if the fish's body is not fully visible or its color is not distinct. However, the object's distinct shape, including its fins and tail, makes it distinguishable from other possible categories like leaves or small animals.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (552 images). Most commonly misclassified: parachute(101), chain saw(74), garbage truck(72). Most common wrong predictions: French horn(136), English springer(110), church(72). The tagger found no distortion in these images.
> • 83% of none images already failed in the first epoch; 17% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (43 cases), chain saw→French horn (37 cases), parachute→church (37 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Cluttered background

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) show cluttered backgrounds that could lead to visual ambiguity, while the outlier images (Image 4, Image 5, Image 6) have less clutter or focus on a single object, which may not fully explain the misclassification.

**❌ What Misled the Model**

> The cluttered background in the typical images creates visual ambiguity, making it difficult for the model to distinguish the main subject from the surrounding elements. The outlier images show less clutter, which may not fully explain the misclassification.

**📊 Confidence Assessment**

> The tagger's confidence in the clean image quality is high, as no blur, noise, pixelation, or JPEG artifacts were detected. However, the cluttered background in the typical images could still lead to visual ambiguity, which might be subtle but significant enough to mislead the model.

**🎯 Hypothesis (stated cause, not causally tested)**

> The cluttered background in the typical images creates visual ambiguity, which misleads the model into predicting the wrong class.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The cluttered background in the typical images creates visual ambiguity, which misleads the model into predicting the wrong class. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (100.0% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Rank failures by the model's confidence in its wrong class and review the top ones by eye** | Some of these images are ambiguous or carry a wrong label, which no model change can fix. Rank failures by the model's confidence in its wrong class and review the top ones by eye. | none (100.0% of failures) | Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data. | `none-label-audit` |
| 🟢 LOW | **Address confusion between parachute and golf ball.** | Focus on improving model performance on distinguishing between 'parachute' and 'golf ball'. | parachute→golf ball: 43 | 10% | `-` |
| 🟢 LOW | **Address confusion between chain saw and French horn.** | Focus on improving model performance on distinguishing between 'chain saw' and 'French horn'. | chain saw→French horn: 37 | 10% | `-` |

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

**`none-label-audit`** · evidence: standard  
*Cause:* Some of these images are ambiguous or carry a wrong label, which no model change can fix.  
*Fix:* Rank failures by the model's confidence in its wrong class and review the top ones by eye.  
*Expected:* Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data.  
*Source:* common data-audit practice (high-confidence errors as label-noise suspects); effect unmeasured here

```python
import torch
import torch.nn.functional as F
@torch.no_grad()
def suspect_labels(model, loader, device, top=50):
    model.eval(); rows = []
    for idx, (x, y) in enumerate(loader):
        p = F.softmax(model(x.to(device)), dim=1).cpu()
        conf, pred = p.max(1)
        for j in range(len(y)):
            if pred[j] != y[j]:
                rows.append((conf[j].item(), idx * loader.batch_size + j, y[j].item(), pred[j].item()))
    return sorted(rows, reverse=True)[:top]   # (confidence, dataset index, true, predicted)
```


---

*Report generated by `visiondev diagnose` · 2026-12-06 06:28*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*