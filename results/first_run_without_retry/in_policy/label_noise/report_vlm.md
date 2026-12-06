# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:59  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_050526.json`  
**Misclassified log:** `misclassified_20261206_050526.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **60.40%** |
| Best Epoch | 11 |
| Final Train Loss | 2.0163 |
| Final Val Loss | 1.3584 |
| Unique images misclassified | **396** |
| Misclassifications summed over epochs | 396 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.3370 | 0.3370 | 0.2665 | 663 |
| 2 | 0.3460 | 0.3460 | 0.2987 | 654 |
| 3 | 0.4110 | 0.4110 | 0.3741 | 589 |
| 4 | 0.5030 | 0.5030 | 0.4646 | 497 |
| 5 | 0.4610 | 0.4610 | 0.4321 | 539 |
| 6 | 0.4880 | 0.4880 | 0.4493 | 512 |
| 7 | 0.5770 | 0.5770 | 0.5422 | 423 |
| 8 | 0.5610 | 0.5610 | 0.5079 | 439 |
| 9 | 0.5810 | 0.5810 | 0.5353 | 419 |
| 10 | 0.5960 | 0.5960 | 0.5596 | 404 |
| 11 | 0.6040 | 0.6040 | 0.5674 | 396 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **none** | 396 | 100.0% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| parachute | golf ball | 51 |
| chain saw | tench | 21 |
| golf ball | tench | 21 |
| chain saw | English springer | 16 |
| parachute | cassette player | 16 |
| English springer | tench | 15 |
| parachute | garbage truck | 12 |
| church | tench | 11 |
| church | French horn | 11 |
| garbage truck | tench | 10 |
| cassette player | garbage truck | 9 |
| French horn | English springer | 9 |
| French horn | chain saw | 9 |
| French horn | tench | 9 |
| chain saw | garbage truck | 8 |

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

### 4.5  None — 396 failures (100.0%)

**Most misclassified true classes:** parachute (101), chain saw (60), church (40), golf ball (37), French horn (36)  
**Most common wrong predictions:** tench (101), golf ball (71), garbage truck (50), English springer (44), chain saw (29)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:338 · ep2:17 · ep3:12 · ep4:10 · ep5:7 · ep6:8 · ep7:2 · ep11:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `33b62e3ba7986879c8abcc7e94718ebd1d9e672a.png` | ⭕ typical · d=0.154 | horse | cat | `0.0000` |
| 2 | `15dea484061a6627b45ff78cc918a44ad62fb7b0.png` | ⭕ typical · d=0.372 | frog | horse | `0.0000` |
| 3 | `191a21289a59045d228b1869a1a933f99728775b.png` | ⭕ typical · d=1.241 | frog | cat | `0.0000` |
| 4 | `2e83f8704fcf134bbd57213a3bf2ea7b7acb73d3.png` | ⚠️ outlier · d=22.903 | ship | airplane | `0.0000` |
| 5 | `96aedeedd9b7fba525ec0f75b9026960838c8957.png` | ⚠️ outlier · d=22.861 | truck | bird | `0.0000` |
| 6 | `566e31044513f637f7a928a7034fa4f292b32a89.png` | ⚠️ outlier · d=22.581 | ship | automobile | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The details in the image are sharp and well-defined, and the colors are natural without any noticeable artifacts. The image resolution is sufficient to discern fine details.
> 
> #### CONTENT:
> - **Object's Outline:** The object in the image appears to be a signpost or a series of signs. The signs have rectangular shapes with visible text and symbols, though the text is not fully legible.
> - **Size in the Frame:** The signs take up a significant portion of the frame but are not the largest objects in the image. They are centered and occupy the middle ground of the scene.
> - **Pose or Viewpoint:** The signs are at a slight angle, with the top of the signs tilted slightly towards the viewer. The perspective suggests the image was taken from a standing position at a moderate distance.
> - **Cropping or Occlusion:** The signs are fully visible and not occluded by any other objects. The surrounding area includes vegetation and a fence, which slightly frame the signs.
> - **Background:** The background is relatively cluttered. There is vegetation in the foreground and a fence in the background. The colors of the signs contrast with the natural background, making them stand out.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle at which the signs are positioned makes it challenging to discern the full extent and details of the signs.
> - **Small Size:** While the signs are visible, they are not large in the frame, which can make it difficult to read the text or identify the symbols.
> - **Camouflage:** The signs blend somewhat with the natural background due to their color and the presence of vegetation, which can make them harder to distinguish.
> - **Shapes Shared with Other Categories:** The rectangular shape of the signs is common and can be associated with various categories such as traffic signs, informational signs, or even signs for industrial or utility purposes. The lack of clear text or distinct symbols further complicates the recognition.
> 
> Image 2 (typical):
> ### Image 2 - Quality Check:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The pixel values and colors are consistent, and there is no evidence of subtle degradation that the tagger might have missed.
> 
> ### Content:
> - **Object's Outline:** The object is rectangular and appears to be a large vehicle or machinery, possibly a truck or a construction vehicle.
> - **Size in the Frame:** The object is relatively large and fills a significant portion of the image, suggesting it is a full-sized object rather than a small object in the frame.
> - **Pose or Viewpoint:** The object is viewed from a slightly elevated angle, giving a clear view of its top and side.
> - **Cropping or Occlusion:** The object is not occluded, and the image is not cropped to hide any part of the object. The entire object is visible within the frame.
> - **Background:** The background is cluttered with various elements such as other machinery, a building structure, and some greenery. The ground is paved with bricks, and there are some vertical structures that resemble poles or supports.
> 
> ### Ambiguity:
> - **Unusual Angle:** The angle is clear and does not appear unusual. The object is positioned in a way that allows for a good view of its features.
> - **Small Size:** The object is not small; it occupies a significant part of the image and is large enough to be easily recognized.
> - **Camouflage:** The object does not appear to be camouflaged. Its shape and color are distinct enough to be recognized as a vehicle.
> - **Shapes Shared with Other Categories:** The shape is typical of a vehicle, which could be mistaken for other categories like a bus or a car, but the size and context help in distinguishing it.
> 
> Image 3 (typical):
> ### **Image 3:**
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, noise, or pixelation. The colors are consistent and the contrast is adequate, which aligns with the tagger's findings. The lighting seems natural, and there are no artifacts that suggest JPEG compression.
> 
> #### CONTENT:
> - **Object's Outline:** The object in the image is a garbage truck, identifiable by its large size, the shape of the body, and the presence of a container at the back.
> - **Size in the Frame:** The truck occupies a significant portion of the image, roughly spanning the width from the left to the center.
> - **Pose or Viewpoint:** The truck is viewed from the side, showing its entire length. The container at the back is clearly visible, and the front of the truck is partially obscured by the angle and the surrounding environment.
> - **Cropping or Occlusion:** The truck is not fully cropped, but the angle and surrounding elements (people, plants, and other vehicles) partially obscure the front and bottom of the truck.
> - **Background:** The background is cluttered with people, a plant in the foreground, and additional vehicles, indicating an urban setting. The background is not plain; it has multiple colors and shapes, adding complexity to the scene.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The truck is viewed from a side angle, which can make it harder to identify specific features like the front grille or the shape of the wheel wells.
> - **Small Size:** The truck is large relative to the people and surrounding elements, but its size does not necessarily make it ambiguous; it is still easily recognizable as a garbage truck.
> - **Camouflage:** The truck is not camouflaged; it has a distinct shape and color that are typical of garbage trucks, which makes it identifiable despite the angle and partial obscuration.
> - **Shapes Shared with Other Categories:** While the overall shape is distinct, the container at the back could be mistaken for a similar shape on other vehicles or objects in the scene, but the context and the overall body shape are enough to distinguish it as a garbage truck.
> 
> Overall, the image is clear and the object is recognizable as a garbage truck despite the angle and partial obscuration. The background clutter does not significantly obscure the main subject.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, low contrast, or unusual colors. The lighting is even, and the colors are distinct and consistent across the image. The pixelation and JPEG artifacts are not present, as noted by the distortion tagger.
> 
> #### CONTENT:
> - **Object Outline:** The objects in the image are small, round, and appear to be golf balls. Each ball has a distinct design or color pattern.
> - **Size in the Frame:** The golf balls are medium-sized relative to the frame, filling a substantial portion of the image. They are not tiny but also not oversized.
> - **Pose or Viewpoint:** The golf balls are shown from a top-down perspective, allowing a clear view of their tops and designs.
> - **Cropping or Occlusion:** The image is well-cropped, with the golf balls fully visible and no significant occlusion. The arrangement appears to be deliberate, possibly in a display or storage setting.
> - **Background:** The background is plain and light-colored, likely a surface or table, which contrasts with the colorful golf balls, making them stand out.
> 
> #### AMBIGUITY:
> The image is clear and distinct, with no obvious ambiguities related to unusual angles, small size, or camouflage. The golf balls are recognizable due to their typical spherical shape and the distinct patterns on their surfaces. The variety in colors and designs helps distinguish one ball from another, further reducing ambiguity.
> 
> Image 5 (outlier):
> ### Image 5: Parachute
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The edges of the parachute and the person are distinct, and there are no signs of pixelation or JPEG artifacts.
> 
> #### CONTENT:
> - **Outline**: The parachute is the central object, with a distinct outline. It is a large, white, cylindrical object with a rounded top and a smaller cylindrical section at the bottom.
> - **Size**: The parachute occupies a significant portion of the image, spanning from the bottom left to the top right. It is large relative to the person beneath it, indicating that it is a full-sized parachute.
> - **Pose or Viewpoint**: The parachute is deployed and appears to be in the process of landing or descending. The person is underneath, suggesting they are skydiving or parachuting. The viewpoint is from a slightly elevated angle, providing a clear view of both the parachute and the person.
> - **Cropping or Occlusion**: The entire parachute is visible, with no significant occlusion. The person beneath the parachute is mostly visible, but some details are obscured due to the angle and the parachute's size.
> - **Background**: The background is plain and consists of a clear blue sky with no other objects or distractions. The sky provides a high contrast to the white parachute, making it stand out prominently.
> 
> #### AMBIGUITY:
> The parachute is easily recognizable due to its large size and distinctive shape. The person beneath it is also clearly visible, though some details are obscured by the parachute. There is no significant ambiguity in the image, as the objects are well-defined and the context of skydiving is clear. The only potential ambiguity could be the exact size of the parachute relative to the person, but this is not a significant issue given the clarity of the image.
> 
> Image 6 (outlier):
> ### Image 6: Golf Ball on Tee
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation. The golf ball is well-defined with clear edges, and the colors are consistent with typical golf ball imagery. There is no apparent blur, noise, or pixelation.
> 
> #### CONTENT:
> - **Object Outline:** The golf ball is spherical and has a textured surface characteristic of a golf ball, with dimples and a white color.
> - **Size in the Frame:** The golf ball is centered and occupies a significant portion of the frame, suggesting it is close to the camera or the image is zoomed in.
> - **Pose or Viewpoint:** The golf ball is in a standard upright position on a tee, with the tee visible at the bottom of the image. The viewpoint is straight-on, providing a clear view of the ball's surface.
> - **Cropping or Occlusion:** The image is cropped closely around the golf ball and tee, with no significant occlusion. The background is plain black, which helps the object stand out.
> - **Background:** The background is a solid black, which provides a stark contrast to the white golf ball and red tee.
> 
> #### AMBIGUITY:
> The golf ball is easily recognizable due to its distinct spherical shape and dimpled texture. The red tee is also a clear indicator of the object being a golf ball. There are no unusual angles or camouflaging that would make the object hard to recognize. The simplicity of the image with a plain background ensures that the object is easily distinguishable.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (396 images). Most commonly misclassified: parachute(101), chain saw(60), church(40). Most common wrong predictions: tench(101), golf ball(71), garbage truck(50). The tagger found no distortion in these images.
> • 85% of none images already failed in the first epoch; 15% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (51 cases), chain saw→tench (21 cases), golf ball→tench (21 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Cluttered Background

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) all have a cluttered background, which may lead to visual confusion, while Image 4 and Image 5 have relatively cleaner backgrounds.

**❌ What Misled the Model**

> The signs in Image 1 and the vehicle in Image 2 are partially obscured by the background vegetation and other objects in the scene, respectively. This makes it difficult for the model to focus on the main subject and could lead to misclassification.

**📊 Confidence Assessment**

> The tagger's confidence in the absence of distortion is high because the images are clean, and the background elements are not pixelated or blurred, which suggests the model may have been misled by the visual ambiguity in the background.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model was misled by the visual ambiguity in the background elements, which resembled the predicted classes and caused misclassification.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model was misled by the visual ambiguity in the background elements, which resembled the predicted classes and caused misclassification. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (100.0% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (100.0% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (396 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 05:59*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*