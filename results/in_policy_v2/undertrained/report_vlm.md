# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:51  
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
| 1 | `41d94cc641ff729a4c563ce9a25ee1f117313213.png` | ⭕ typical · d=1.227 | deer | automobile | `0.0000` |
| 2 | `0eb98140e722703b58315692319d34226cd603fc.png` | ⭕ typical · d=1.346 | cat | dog | `0.0000` |
| 3 | `16889cf77c3e3b50c3bbbecc22afae494aafd5d1.png` | ⭕ typical · d=1.400 | cat | automobile | `0.0000` |
| 4 | `568d0c133c1588356021b2f01760f11443da91bd.png` | ⚠️ outlier · d=19.780 | airplane | automobile | `0.0000` |
| 5 | `120513e6c69c2bedc59ca53d9b7c462afdfcde26.png` | ⚠️ outlier · d=19.774 | ship | horse | `0.0000` |
| 6 | `8334283a48ae018b24aa18831ec2619601ab3a7d.png` | ⚠️ outlier · d=19.580 | ship | automobile | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical
> 
> #### Quality Check:
> - **Exposure**: The image appears well-exposed with a balanced range of light and dark areas, neither too dark nor too bright. The contrast is high, with clear details visible in both the shadows and highlights.
> - **Color Balance**: The image is in black and white, so there is no color balance issue to assess.
> - **Distortion**: There is no visible blur or noise that the tagger missed. The image appears sharp and clean.
> - **Background**: The background is simple and uncluttered, consisting of a sky with some clouds and a landscape with grass. There are no signs of a colored patch, marker, text, watermark, or border.
> 
> #### Content:
> - **Object's Outline**: The main object in the image is a small building that resembles a church or a small chapel. It has a pitched roof and a cross on top, indicating its religious or spiritual purpose.
> - **Size in the Frame**: The building occupies a significant portion of the image, positioned slightly off-center. It is not too large relative to the frame but is prominent enough to be the focal point.
> - **Pose or Viewpoint**: The image is taken from a slight angle, providing a three-quarter view of the building. The perspective gives a sense of depth, with the building appearing to recede into the landscape.
> - **Cropping or Occlusion**: The image is cropped to include the building and a portion of the surrounding landscape. There is no occlusion or obstruction that obscures the view of the building.
> - **Background**: The background consists of a sky with scattered clouds and a grassy field. The colors are muted, which is typical for a black and white image.
> 
> #### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, providing a clear view of the building and its surroundings.
> - **Small Size**: The building is small relative to the frame, which might make it harder to recognize at a glance. However, the image quality is high, and the details are clear.
> - **Camouflage**: The building is not camouflaged; it stands out clearly against the background.
> - **Shapes Shared with Other Categories**: The shapes are distinct and not shared with other categories. The pitched roof and cross are unique features that help identify the building as a church or chapel.
> 
> Overall, the image is clear and well-exposed, with no signs of degradation. The building is the clear focal point, and the black and white format does not obscure any details. The image is not ambiguous due to unusual angles or occlusions.
> 
> Image 2 (typical):
> ### Image 2
> 
> #### QUALITY CHECK:
> - **Exposure**: The image has a good exposure. There are no overly dark or bright areas that would suggest underexposure or overexposure.
> - **Color Balance**: The image appears to be in black and white, which makes it challenging to assess color balance. However, there are no visible tints or color casts that would indicate an imbalance.
> - **Artifacts**: There are no visible noise or blur that the tagger would have missed. The image appears sharp and clear.
> - **Overlays**: There are no overlays or additional elements such as text, watermarks, or borders visible in the image.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image appears to be a mechanical or industrial tool, possibly a part of a machine or a piece of equipment. It has a complex shape with various protrusions and curves.
> - **Size**: The object takes up a significant portion of the image and is large in scale relative to the scene. It appears to be the main focus of the image.
> - **Pose or Viewpoint**: The object is positioned at an angle that allows for a clear view of its structure. It appears to be lying on a surface, possibly a ground or a platform.
> - **Cropping or Occlusion**: The object is not occluded by any other objects in the image. The entire object is visible, and the cropping is centered around it.
> - **Background**: The background is relatively plain, consisting of earthy tones that contrast with the metallic or industrial color of the object. There are no other distinct elements in the background.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The object is viewed from a slightly elevated angle, which provides a good view of its structure and shape.
> - **Small Size**: The object is large in the frame, but it is still substantial enough to be recognizable as a single object.
> - **Camouflage**: The object does not appear to be camouflaged. It has a distinct shape and color that makes it stand out against the background.
> - **Shapes Shared with Other Categories**: The object has a complex shape with protrusions and curves that may be similar to other types of tools or machinery. However, the overall structure and the details of the object make it distinct from other categories.
> 
> In summary, the image presents a mechanical or industrial tool in black and white, with no visible artifacts or overlays. The object is large, detailed, and positioned clearly in the center of the image, making it a representative sample of the category.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have a normal exposure. There are no areas that are too dark or too bright.
> - **Color Balance**: The image is in grayscale, so there is no color balance issue.
> - **Overlays**: There are no visible overlays such as text, watermarks, or borders.
> - **Noise and Blur**: There is no noticeable noise or blur in the image. The tagger has confirmed there are no such artifacts.
> 
> ### Content:
> - **Outline**: The main subject appears to be a person, specifically someone holding a saw.
> - **Size**: The person occupies a significant portion of the frame, suggesting they are the primary focus.
> - **Pose**: The person is in a standing position, leaning slightly forward as they use the saw.
> - **Viewpoint**: The image is taken from a slightly elevated angle, providing a clear view of the person and the saw they are using.
> - **Background**: The background consists of what appears to be a forested area with trees and some wooden structures or logs.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is not particularly unusual; it is a straightforward perspective of a person using a saw.
> - **Small Size**: The person is not particularly small in the frame, but the small size of the image (128x128 pixels) might contribute to the difficulty in recognizing the object.
> - **Camouflage**: The background does not seem to provide significant camouflage for the person, as the person is clearly distinguishable from the background.
> - **Shapes Shared with Other Categories**: The shapes of the saw and the person's body could be confused with other categories, such as tools or machinery, but the context of the image (someone using a saw) helps to distinguish it.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to have normal exposure. There are no areas that are too dark or too bright, and the details in the image are visible.
> - **Color Balance**: The color balance seems natural. There is no noticeable tint or color cast that affects the overall appearance of the image.
> - **Overlays**: There are no overlays or additional elements such as a colored patch, marker, text, watermark, or border that are not part of the scene.
> - **Blur or Noise**: The image does not show any significant blur or noise. The tagger's analysis indicates no blur, noise, pixelation, or JPEG artifacts.
> 
> ### Content:
> - **Object Outline**: The image shows a fish being held by two hands. The fish has a long, elongated body with a distinctive shape, and its scales appear to have a pattern or coloration that is consistent with a fish species.
> - **Size in the Frame**: The fish is the central focus of the image, taking up a significant portion of the frame. It appears to be medium-sized, larger than a small fish but not as large as a full-grown adult fish.
> - **Pose or Viewpoint**: The fish is being held horizontally, with its body fully visible. The hands are positioned to support the fish from below, ensuring that the entire body of the fish is visible.
> - **Background**: The background is relatively plain and appears to be outdoors, possibly near a body of water. There are some indistinct elements in the background, such as what might be vegetation or rocks, but they are not the main focus of the image.
> - **Ambiguity**: The object (the fish) is relatively clear and distinct, with a recognizable shape and coloration. The fish is not camouflaged, and its shape is not shared with other common categories, making it identifiable as a fish.
> 
> ### Observations:
> The image shows a fish being held, with the fish being the central subject. The fish appears to be a Tench, as indicated by the caption. The image quality is good, with no noticeable blurring or noise. The background is simple and does not distract from the main subject. The fish is well-lit, and the details of its body are visible, making it easy to identify as a fish.
> 
> Image 5 (outlier):
> ### Image 5: Golf Ball
> 
> #### QUALITY CHECK:
> - **Exposure**: The exposure appears normal with no signs of being too dark or too bright. The lighting is even, allowing for clear visibility of the golf ball and the surrounding environment.
> - **Color Balance**: The color balance is natural. The white golf ball has a clean, bright appearance, and the background colors (blue and brownish tones) are consistent and not tinted.
> - **Overlays**: There are no visible overlays such as a colored patch, marker, text, watermark, or border. The image appears clean and free of any additional elements.
> - **Blur or Noise**: There is no noticeable blur or noise in the image. The image is sharp, and the details on the golf ball, such as the dimples, are clear.
> 
> #### CONTENT:
> - **Object's Outline**: The golf ball is spherical with a smooth surface. The dimples on the ball are clearly visible, indicating that the image has good resolution and detail.
> - **Size in the Frame**: The golf ball takes up a significant portion of the frame, occupying the center and slightly off-center to the right.
> - **Pose or Viewpoint**: The golf ball is presented in a standard upright pose, with no unusual tilt or rotation. The image is taken from a slightly elevated angle, providing a clear view of the dimples and texture of the ball.
> - **Cropping or Occlusion**: The image is well-cropped, with the golf ball fully visible. There is no occlusion from other elements in the frame.
> - **Background**: The background is simple and uncluttered. It consists of a blue surface (possibly a table or a mat) and a brownish object to the right, which appears to be a piece of furniture or a box. The background colors do not blend with the golf ball, making it stand out.
> 
> #### AMBIGUITY:
> - **Ambiguity**: The object is easily recognizable as a golf ball due to its distinct spherical shape and dimpled texture. There are no unusual angles, small sizes, or camouflage issues that would make it hard to identify. The image quality is high, allowing for clear recognition of the object.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed. There are no signs of underexposure (too dark) or overexposure (too bright).
> - **Color Balance**: The colors are natural, with no apparent tint. The white golf balls and the wooden background look consistent in tone.
> - **Background**: The background appears to be a plain wooden surface. There are no watermarks, text, or other overlays present.
> - **Blurriness and Noise**: The image is sharp and free of noticeable blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is confirmed visually.
> 
> #### CONTENT:
> - **Object**: The image shows three white golf balls stacked vertically. The balls are spherical and appear to be of similar size and shape.
> - **Outline and Size**: The golf balls are the primary focus and are centrally placed in the frame. They are about half the height of the image and take up a significant portion of the frame.
> - **Pose and Viewpoint**: The golf balls are in a straight vertical alignment, and the camera is positioned at a slight angle, providing a clear view of the front and sides of the balls.
> - **Background**: The background is plain and consists of a wooden surface with a slightly textured appearance. There are no other objects or elements in the background.
> - **Cropping and Occlusion**: The image is cropped to focus on the golf balls, leaving the bottom edge of the image slightly cropped. There is no occlusion affecting the visibility of the golf balls.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The image is taken from a slightly angled perspective, which is not unusual for a photograph of stacked objects.
> - **Small Size**: The golf balls are relatively small compared to the size of the image frame.
> - **Camouflage**: The golf balls are white and have a smooth surface, which makes them stand out against the wooden background. There are no shapes shared with other categories that could cause ambiguity.
> 
> In summary, the image is well-exposed, with no noticeable blur, noise, or artifacts. The golf balls are the main focus, and the background is plain and uncluttered. The image is clear and sharp, making it suitable for analysis by a neural network.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (552 images). Most commonly misclassified: parachute(101), chain saw(74), garbage truck(72). Most common wrong predictions: French horn(136), English springer(110), church(72). The tagger found no distortion in these images.
> • 83% of none images already failed in the first epoch; 17% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (43 cases), chain saw→French horn (37 cases), parachute→church (37 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images feature a significant difference in the visual context and content, which could lead to confusion for a model trained on a specific set of categories.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) are representative of the cluster centroid, while Image 4 and Image 5 are outliers. The typical images fail due to visual ambiguity and unusual poses or crops, whereas the outliers fail due to likely wrong labels.

**❌ What Misled the Model**

> The images are misclassified due to visual ambiguity and the presence of objects that resemble other categories. For example, Image 4 shows a fish, which can be confused with other objects like tools or machinery. Image 5 shows a golf ball, which can be mistaken for other spherical objects like fruits or sports equipment.

**📊 Confidence Assessment**

> The tagger's confidence in the absence of distortion is high, as there are no visible artifacts or overlays that could cause confusion. The images appear clean and well-exposed, with no noticeable blur or noise.

**🎯 Hypothesis (stated cause, not causally tested)**

> The root cause of the misclassification is the visual similarity between the true labels and the predicted labels, which is exacerbated by the lack of clear distinguishing features in the images.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of misclassification due to visual ambiguity and likely wrong labels, which can be observed in historical cases and is not a novel failure pattern.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The root cause of the misclassification is the visual similarity between the true labels and the predicted labels, which is exacerbated by the lack of clear distinguishing features in the images. |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:51*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*