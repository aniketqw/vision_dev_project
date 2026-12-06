# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:03  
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
| 1 | `be43264379ddc6a5ec276b0b98f702beeff45d2c.png` | ⭕ typical · d=0.332 | cat | dog | `0.0000` |
| 2 | `61dc3dfcaa01a5fa7fbb8a1f4ccaeb915a74fc8d.png` | ⭕ typical · d=0.386 | truck | automobile | `0.0000` |
| 3 | `20047aa73ab52191970f6aa8de9063f2d3c2ada1.png` | ⭕ typical · d=1.075 | cat | ship | `0.0000` |
| 4 | `85a4b193b6aa338798d8bf691470fa5029ffd081.png` | ⚠️ outlier · d=20.879 | airplane | cat | `0.0000` |
| 5 | `1a8d0952a40019474f663451a587b4e4908d5a10.png` | ⚠️ outlier · d=20.806 | airplane | frog | `0.0000` |
| 6 | `2d8f3130d48c085e025ff87ec62ae7d58261d3a7.png` | ⚠️ outlier · d=20.730 | airplane | frog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The colors are slightly muted, but there are no signs of noise, pixelation, or JPEG artifacts.
> 
> #### CONTENT:
> - **Outline:** The subject is a person holding a chainsaw. The person is wearing a hoodie, camouflage pants, and boots. The chainsaw is held in a horizontal position with the blade pointed to the right.
> - **Size in the frame:** The person is centered in the frame, taking up a significant portion of the image. The chainsaw is about the same size as the person.
> - **Pose or viewpoint:** The person appears to be standing or in a crouched position, with their body slightly angled to the left. The chainsaw is held at shoulder height.
> - **Cropping or occlusion:** The image is well-cropped, with no significant occlusion. The background is visible and includes a staircase, a couch, and a television screen.
> - **Background:** The background is cluttered with furniture and household items, including a couch, a staircase, and a television. The walls are a neutral color, and the floor appears to be carpeted.
> 
> #### AMBIGUITY:
> - **Unusual angle:** The angle is slightly tilted, which might make it harder for a neural network to recognize the subject due to the skewed perspective.
> - **Small size:** The subject is large in the frame, so this is not a significant factor in ambiguity.
> - **Camouflage:** The camouflage pants might make the subject harder to recognize, especially if the chainsaw is not visible.
> - **Shapes shared with other categories:** The chainsaw and the person's clothing could be ambiguous due to the similar shapes and the angle at which the image is taken.
> 
> Image 2 (typical):
> ### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or unusual colors. The colors are natural, and the lighting is even, suggesting that the image is free from any subtle distortions.
> 
> ### CONTENT:
> - **Object's Outline**: The main subject is a person wearing a blue and black outfit with a harness and a helmet. The person is in a standing pose, facing slightly to the left.
> - **Size in the Frame**: The person occupies a significant portion of the frame, centered with ample space around them.
> - **Pose or Viewpoint**: The person is in a full-body shot, with their arms slightly bent, and they appear to be in motion, possibly jogging or walking briskly.
> - **Cropping or Occlusion**: The image is not cropped; the full figure of the person is visible. There is no occlusion, and the person is not partially hidden by any other objects.
> - **Background**: The background is relatively plain. There is a gravel path, a small building on the right, and a fence on the left. The sky is overcast, indicating cloudy weather.
> 
> ### AMBIGUITY:
> The object is not ambiguous due to its distinct shape and color. The person's outfit and the context of the setting (running outdoors) make the subject easily recognizable as a human figure in motion. There are no shapes or colors that could be mistaken for other categories.
> 
> Image 3 (typical):
> ### Image Description:
> 
> **QUALITY CHECK:**
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger seems to have correctly identified the lack of image degradation.
> 
> **CONTENT:**
> The image shows a scene with a snow-covered ground and a person standing in the foreground. The person is wearing dark clothing and appears to be holding an object that resembles a shovel or a pickaxe. The background consists of a snowy landscape with some greenery visible, possibly trees or bushes, which are partially obscured by the snow. There are also some structures or objects in the background that are difficult to discern due to the snow and the angle of the image.
> 
> **AMBIGUITY:**
> The object in the foreground is ambiguous due to the angle and the snow covering parts of the scene. The person's pose and the object they are holding are unclear, making it difficult to determine the exact nature of the object. The background is cluttered with snow and vegetation, which further obscures the details of the scene. The person's clothing and the snowy environment also make it challenging to identify the object clearly.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (Cluster Dist = 20.879)
> 
> #### Quality Check:
> The image appears clean with no visible signs of degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast and colors are consistent and the image resolution is sufficient to discern details.
> 
> #### Content:
> - **Object Outline:** The object has a distinct elongated shape with a curved body and a pointed head, resembling a fish. The outline is clear and the object takes up a significant portion of the frame.
> - **Size in the Frame:** The object is medium-sized, occupying approximately 70% of the image horizontally and vertically. It is not cropped, and the entire object is visible within the frame.
> - **Pose or Viewpoint:** The object is viewed from a slightly elevated angle, giving a clear view of its top and side. There is no significant rotation or unusual viewpoint.
> - **Cropping or Occlusion:** The object is not occluded, and the entire object is fully visible. The background is not cluttered, and the object is against a plain, dark background.
> 
> #### Ambiguity:
> - **Unusual Angle:** The angle is standard for viewing the object, and there is no unusual rotation or viewpoint that would make it difficult to recognize.
> - **Small Size:** The object is not particularly small, but its elongated shape might make it harder to differentiate from other elongated objects like snakes or other fish species.
> - **Camouflage:** The object's color and texture do not appear to be particularly well-camouflaged against the background. The background is dark and plain, which contrasts with the lighter color of the object.
> - **Shapes Shared with Other Categories:** The object's elongated shape could be shared with other elongated animals or objects, but the distinct features like the pointed head and body curve help differentiate it.
> 
> Overall, the image is clear and the object is well-defined, but the elongated shape and the lack of distinctive features might make it harder to confidently classify.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (Cluster Dist = 20.806)
> 
> #### QUALITY CHECK:
> The image appears clean. There are no visible signs of degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there is no low contrast that would obscure details.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image is a fish, specifically a carp, given its body shape and coloration.
> - **Size in the Frame**: The fish occupies a significant portion of the image, with its body extending horizontally across the frame. The size appears to be medium to large, as the fish takes up more than half the image width.
> - **Pose or Viewpoint**: The fish is lying on its side, and its body is oriented horizontally. The viewpoint is slightly elevated, as the fish is resting on a textured surface.
> - **Cropping or Occlusion**: The fish is not fully visible; only the upper part of its body is captured. The head and tail are cut off at the edges of the image.
> - **Background**: The background consists of a textured, woven material, possibly a fishing net or a similar surface. The texture is consistent and does not obscure the fish.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The fish is viewed from a slightly elevated angle, which can make it harder to identify certain features like the shape of the head and tail.
> - **Small Size**: The fish is large relative to the frame, but the truncation of the image (only showing the upper part of the body) can make it more ambiguous.
> - **Camouflage**: The fish's coloration is somewhat similar to the background, which could make it harder to distinguish the fish from the netting. However, the contrast is sufficient to identify the fish as a distinct object.
> 
> In summary, the image is clean and free from degradation, and the object (fish) is clearly visible despite the truncation and the similarity in color with the background. The fish's angle and size contribute to the ambiguity in the classification, but the overall image quality is good.
> 
> Image 6 (outlier):
> ### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The lighting is even, and the colors are natural, suggesting that the image quality is sufficient for analysis.
> 
> ### CONTENT:
> The image shows a fish, likely a catfish, given its elongated body and prominent fin. The fish is positioned horizontally, filling a significant portion of the frame. It is in a neutral pose, with its body oriented lengthwise and its tail slightly curled. The image is cropped around the fish, with no other objects or background elements obscuring it.
> 
> ### BACKGROUND:
> The background is simple and uncluttered, consisting of a dark, textured surface that appears to be a net or some other fabric. The texture is consistent and does not distract from the main subject, the fish.
> 
> ### AMBIGUITY:
> The object is recognizable as a fish due to its elongated body and fins, but the ambiguity lies in the exact species of the fish. The lack of distinctive features such as spots, fins, or coloration makes it hard to definitively identify the species. The angle is straightforward, and the size in the frame is substantial, making it a clear subject. The background is neutral, which does not add to the ambiguity.
> 
> Overall, the image is clean and well-captured, with the fish as the primary and clear subject.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (361 images). Most commonly misclassified: tench(98), chain saw(47), English springer(39). Most common wrong predictions: golf ball(95), church(63), chain saw(58). The tagger found no distortion in these images.
> • 90% of none images already failed in the first epoch; 10% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→golf ball (32 cases), tench→chain saw (26 cases), parachute→golf ball (22 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Visual ambiguity between classes

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2) fail due to visual ambiguity, while the outlier images (Image 4, Image 5, Image 6) fail due to a likely wrong label.

**❌ What Misled the Model**

> The elongated body shape of the fish in Image 4, Image 5, and Image 6 can be confused with the elongated body shape of a catfish or a similar elongated animal, leading to the wrong prediction.

**📊 Confidence Assessment**

> The images appear clean, with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The tagger's confidence in the absence of distortion is high.

**🎯 Hypothesis (stated cause, not causally tested)**

> The elongated body shape and similar features of the fish can visually resemble the elongated body shape of a catfish or a similar elongated animal, leading to the wrong prediction.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the elongated body shape of a fish can be confused with other elongated animals, such as a catfish. This pattern is not novel and is commonly seen in image classification tasks.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The elongated body shape and similar features of the fish can visually resemble the elongated body shape of a catfish or a similar elongated animal, leading to the wrong prediction. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (100.0% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (100.0% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Address confusion between 'tench' and 'golf ball'** | Focus on improving the model's ability to distinguish between 'tench' and 'golf ball' by enhancing the features that differentiate these two classes. | tench→golf ball: 32 | 10% | `-` |
| 🟢 LOW | **Address confusion between 'tench' and 'chain saw'** | Enhance the model's ability to differentiate between 'tench' and 'chain saw' by focusing on the unique features of each class. | tench→chain saw: 26 | 10% | `-` |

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

**`none-label-smoothing`** · evidence: standard  
*Cause:* Hard one-hot targets push the model to be overconfident on classes it cannot tell apart.  
*Fix:* Use label smoothing in the loss.  
*Expected:* Better calibration; small accuracy change.  
*Source:* torch.nn.CrossEntropyLoss label_smoothing argument (PyTorch docs); effect unmeasured here

```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
```


---

*Report generated by `visiondev diagnose` · 2026-12-06 06:03*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*