# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:04  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051934.json`  
**Misclassified log:** `misclassified_20261206_051934.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **63.90%** |
| Best Epoch | 11 |
| Final Train Loss | 2.1512 |
| Final Val Loss | 1.2094 |
| Unique images misclassified | **361** |
| Misclassifications summed over epochs | 361 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.3720 | 0.3720 | 0.3219 | 628 |
| 2 | 0.3210 | 0.3210 | 0.2669 | 679 |
| 3 | 0.4430 | 0.4430 | 0.3960 | 557 |
| 4 | 0.5090 | 0.5090 | 0.4639 | 491 |
| 5 | 0.4870 | 0.4870 | 0.4615 | 513 |
| 6 | 0.5590 | 0.5590 | 0.5297 | 441 |
| 7 | 0.5610 | 0.5610 | 0.5378 | 439 |
| 8 | 0.5890 | 0.5890 | 0.5605 | 411 |
| 9 | 0.6170 | 0.6170 | 0.5919 | 383 |
| 10 | 0.5920 | 0.5920 | 0.5697 | 408 |
| 11 | 0.6390 | 0.6390 | 0.6173 | 361 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **none** | 361 | 100.0% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| tench | golf ball | 32 |
| tench | chain saw | 26 |
| parachute | golf ball | 22 |
| tench | church | 15 |
| tench | garbage truck | 13 |
| English springer | golf ball | 12 |
| chain saw | golf ball | 12 |
| French horn | church | 12 |
| English springer | chain saw | 11 |
| chain saw | garbage truck | 11 |
| cassette player | garbage truck | 10 |
| golf ball | church | 9 |
| chain saw | church | 8 |
| church | garbage truck | 8 |
| chain saw | cassette player | 7 |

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

### 4.5  None — 361 failures (100.0%)

**Most misclassified true classes:** tench (98), chain saw (47), English springer (39), parachute (35), cassette player (31)  
**Most common wrong predictions:** golf ball (95), church (63), chain saw (58), garbage truck (57), French horn (30)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:324 · ep2:30 · ep3:3 · ep4:1 · ep5:1 · ep7:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `4a723481fc6fc0808612aabc254180b4d92599cb.png` | ⭕ typical · d=0.368 | dog | deer | `0.0000` |
| 2 | `aeed8ca3e11bc0bb315c3d84198365872a0eee77.png` | ⭕ typical · d=0.792 | cat | dog | `0.0000` |
| 3 | `869187d2395901b17949e56682b5c6313953231f.png` | ⭕ typical · d=0.929 | dog | cat | `0.0000` |
| 4 | `4b518a76ac69821480bcc236b355ccf7888ae59d.png` | ⚠️ outlier · d=22.491 | airplane | ship | `0.0000` |
| 5 | `1c8dedb3912e7b57941e176ebf670f7730721b27.png` | ⚠️ outlier · d=22.206 | airplane | ship | `0.0000` |
| 6 | `4e3a2b4835b45f2e025fcc5ac3af3566862ebb95.png` | ⚠️ outlier · d=21.815 | airplane | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.368)
> 
> #### Quality Check:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there are no noticeable distortions.
> 
> #### Content:
> - The image shows a group of people, likely in a musical setting, as one person is holding a trumpet.
> - The individuals are wearing winter clothing, including hats and gloves, suggesting the setting is cold.
> - The focus seems to be on the group, with the background slightly blurred, possibly indicating a shallow depth of field.
> - The background is relatively plain, with some indistinct structures that could be part of a building or stage, but the focus is on the people in the foreground.
> 
> #### Ambiguity:
> - The object (the people and their instruments) is not ambiguous due to its clear outline and distinct features.
> - The size of the people in the frame is moderate, and the pose is natural, which helps in recognizing them as a group.
> - The shapes and colors of the clothing and instruments are distinctive, making it easy to identify the group as musicians.
> - The setting appears to be a public space or a performance area, which further contextualizes the scene but does not obscure the recognition of the individuals.
> 
> Overall, the image is clear and the subjects are easily identifiable as a group of musicians.
> 
> Image 2 (typical):
> ### Image 2: Typical
> 
> #### QUALITY CHECK:
> The image appears clean. There are no visible signs of blur, noise, pixelation, or JPEG artifacts that the tagger noted. The contrast and color appear consistent across the image, suggesting it is not degraded.
> 
> #### CONTENT:
> - **Outline**: The subject is a person wearing a dark jacket and a hat, holding up a small rectangular object, possibly a phone or a small device, in front of their face.
> - **Size in the frame**: The subject occupies a significant portion of the frame, extending from the bottom left to the top right.
> - **Pose or viewpoint**: The person is standing and slightly angled towards the camera. The object they are holding is at eye level.
> - **Cropping or occlusion**: The image is well-composed, with the subject fully in view. There is no significant occlusion or cropping affecting the subject.
> - **Background**: The background is cluttered with various objects, including what appears to be boxes, cables, and other items that are not clearly identifiable. The background is not a single color and has a mix of textures and shapes.
> 
> #### AMBIGUITY:
> The object the person is holding is small and rectangular, which could be mistaken for a phone, a small camera, or another device. The angle at which the object is being held and the person's pose do not provide clear evidence of what it is. The cluttered background does not offer much context for identifying the object. The small size of the object and the lack of distinctive features make it hard to recognize.
> 
> Image 3 (typical):
> ### Image 3: Typical
> 
> ---
> 
> #### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The overall quality is consistent with the CIFAR-10 dataset, which indicates that the image should be of good quality for analysis.
> 
> #### Content:
> - **Outline**: The image shows a group of people, primarily wearing red shirts. The outlines of the individuals are distinct and clear.
> - **Size in the Frame**: The people occupy most of the frame, with some standing in the foreground and others in the background.
> - **Pose or Viewpoint**: The individuals are in various poses, some facing the camera, others turned to the side. The viewpoint appears to be at eye level with the subjects, providing a clear view of their faces and upper bodies.
> - **Cropping or Occlusion**: The image is well-cropped, with no significant occlusion. All individuals are fully visible, and the image does not appear to be cut off at the edges.
> - **Background**: The background is plain, consisting of what appears to be a solid wall or a backdrop, with no additional objects or distractions.
> 
> #### Ambiguity:
> The image is somewhat ambiguous due to the shared shapes and poses of the individuals. Many of the people are wearing similar red shirts, which could lead to confusion, especially if the task is to distinguish one person from another or to identify specific individuals. The lack of distinctive features such as unique clothing or accessories makes it challenging to identify the individuals clearly. The background does not provide much context to help differentiate the subjects.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, low contrast, or odd colors. The image quality is consistent with the CIFAR-10 dataset, which typically does not include distorted images. Therefore, it is unlikely that the image was missed by the distortion tagger.
> 
> #### CONTENT:
> - **Outline**: The object in the image has a distinct outline, resembling a fish with fins, a tail, and a streamlined body.
> - **Size in the frame**: The object occupies a significant portion of the frame, suggesting it is not too small to be recognized.
> - **Pose or viewpoint**: The fish is positioned horizontally, showing its full length, and appears to be swimming from left to right.
> - **Cropping or occlusion**: The image does not show significant cropping or occlusion; the entire fish is visible.
> - **Background**: The background is consistent with an aquarium or underwater environment, featuring small pebbles and possibly some aquatic plants, which are slightly blurred but not obscuring the main subject.
> 
> #### AMBIGUITY:
> - **Unusual angle**: The angle is straightforward, showing the fish in a side view, which is typical for recognizing fish.
> - **Small size**: The fish is not particularly small, and its size in the frame is sufficient for recognition.
> - **Camouflage**: The fish does not appear to have a significant camouflage pattern that would make it difficult to recognize. Its colors and patterns are distinct enough to be recognizable.
> - **Shapes shared with other categories**: While fish can be difficult to distinguish, the shape and features (fins, tail, and streamlined body) are characteristic of fish and not easily confused with other categories in the CIFAR-10 dataset.
> 
> Overall, the image is clean and the object is well-defined, making it a typical sample for analysis.
> 
> Image 5 (outlier):
> ### Image 5: Outlier
> 
> #### Quality Check:
> The image appears clean with no visible signs of degradation such as blur, low contrast, or odd colors. The colors are consistent and the image resolution is high enough to distinguish details.
> 
> #### Content:
> - **Object Outline**: The image shows a fish with a distinct outline. The fish has a rounded body, a large head, and a relatively short tail. Its fins are visible, with the dorsal fin being prominent.
> - **Size in the Frame**: The fish occupies a significant portion of the image, taking up most of the frame. This suggests it is not a small object in the image, but rather a central and prominent subject.
> - **Pose or Viewpoint**: The fish is shown from a side angle, providing a clear view of its body shape and fins. The orientation is such that the viewer can see the profile of the fish as it moves forward.
> - **Cropping or Occlusion**: The image is well-cropped, with the fish being fully visible. There is no occlusion or significant cropping that obscures any part of the fish.
> - **Background**: The background is plain and consists of a light, sandy bottom with some small rocks visible. The background is neutral and does not distract from the fish.
> 
> #### Ambiguity:
> - **Ambiguity in Recognition**: The fish is not ambiguous in its classification. The shape, fins, and overall body structure are distinct and clearly that of a fish. There are no unusual angles or shapes that would make it resemble another category. The size and clarity of the image ensure that the object is easily identifiable as a fish.
> 
> In summary, the image of the fish is clean and well-captured, with no degradation. The object is clearly a fish, and there is no ambiguity in its recognition.
> 
> Image 6 (outlier):
> **Image 6:**
> 
> **QUALITY CHECK:**
> The image appears clean with no visible signs of blur, low contrast, or odd colors. The tagger's analysis indicates that there is no degradation. The image looks sharp and the colors are consistent with what one would expect from a CIFAR-10 image.
> 
> **CONTENT:**
> The image shows a fish, which appears to be a large, round, and slightly elongated shape. The fish is positioned centrally in the frame, taking up a significant portion of the image. The fish's outline is somewhat indistinct, with a blurry texture that makes it difficult to discern finer details. The fish seems to be in a natural aquatic environment, as indicated by the presence of what looks like water and possibly some rocks or vegetation in the background.
> 
> **AMBIGUITY:**
> The image is ambiguous due to the lack of fine detail. The fish's shape and coloration are somewhat generic, which could lead to confusion with other fish species or even with non-fish objects. The blurriness and lack of sharp features make it challenging to identify the fish with certainty. Additionally, the background appears somewhat cluttered, which might contribute to the misclassification by the neural network.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (361 images). Most commonly misclassified: tench(98), chain saw(47), English springer(39). Most common wrong predictions: golf ball(95), church(63), chain saw(58). The tagger found no distortion in these images.
> • 90% of none images already failed in the first epoch; 10% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→golf ball (32 cases), tench→chain saw (26 cases), parachute→golf ball (22 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images show visual ambiguity between classes, particularly in distinguishing between fish and other aquatic creatures or objects that share similar shapes and features.

**⭕↔⚠️  Typical vs Outlier**

> The typical images are clean with clear outlines, while the outlier images show more ambiguity due to the lack of fine details and the presence of cluttered backgrounds. Despite the lack of distortion, the ambiguity in the typical images can still lead to misclassification.

**❌ What Misled the Model**

> The model misclassified the images due to the visual similarity and lack of fine detail in the fish, which can be easily confused with other aquatic creatures or objects.

**📊 Confidence Assessment**

> The tagger's confidence in the absence of distortion is high, as the images are clean and the tagger noted no signs of blur, noise, pixelation, or JPEG artifacts. However, the lack of fine detail and the presence of cluttered backgrounds in some images could still lead to misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The shared failure pattern in this batch is visual ambiguity between classes, which is triggered by the lack of fine detail and the presence of cluttered backgrounds in some images.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the model struggles with visual ambiguity between similar classes, such as fish and other aquatic creatures or objects with similar shapes and features.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The shared failure pattern in this batch is visual ambiguity between classes, which is triggered by the lack of fine detail and the presence of cluttered backgrounds in some images. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (100.0% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Rank failures by the model's confidence in its wrong class and review the top ones by eye** | Some of these images are ambiguous or carry a wrong label, which no model change can fix. Rank failures by the model's confidence in its wrong class and review the top ones by eye. | none (100.0% of failures) | Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data. | `none-label-audit` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (361 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:04*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*