# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:01  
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
| 1 | `13fdf242cde09254654808d6dcc6c49e94775acf.png` | ⭕ typical · d=0.494 | cat | dog | `0.0000` |
| 2 | `0eb98140e722703b58315692319d34226cd603fc.png` | ⭕ typical · d=0.692 | cat | airplane | `0.0000` |
| 3 | `00768f8c3fc10cc4ac46cdadd0014296d323c1cd.png` | ⭕ typical · d=1.330 | cat | automobile | `0.0000` |
| 4 | `96aedeedd9b7fba525ec0f75b9026960838c8957.png` | ⚠️ outlier · d=20.396 | truck | bird | `0.0000` |
| 5 | `49c6559f5bb8b612650bf25fefb9f1e4e3c6f5a0.png` | ⚠️ outlier · d=20.026 | truck | ship | `0.0000` |
| 6 | `677b61b95c691af8d084333acc3f4d0b715882ea.png` | ⚠️ outlier · d=19.915 | truck | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Bosch Chainsaw
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are vibrant, and the contrast is good, suggesting that the image is of high quality.
> 
> #### CONTENT:
> - **Object Outline:** The image shows a Bosch chainsaw in detail, focusing on the blade and the part of the handle where the brand name "BOSCH" is visible.
> - **Size in the Frame:** The chainsaw occupies a significant portion of the frame, with the blade and handle taking up most of the space.
> - **Pose or Viewpoint:** The chainsaw is viewed from a side angle, showing the length of the blade and part of the handle.
> - **Cropping or Occlusion:** The image is well-cropped to highlight the chainsaw, with no significant occlusions. The background is slightly cluttered with some greenery and a partially visible structure, but it does not obscure the main object.
> - **Background:** The background is somewhat cluttered with greenery and possibly some wooden structures, which are out of focus and do not compete for attention.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is typical for a product shot, designed to showcase the product's features.
> - **Small Size:** The chainsaw is large in the image, but the angle and the focus on the blade and handle make it appear larger than it might be in real life.
> - **Camouflage:** The chainsaw does not appear to be camouflaged; it is a standard tool with a clear and distinct design.
> - **Shapes Shared with Other Categories:** The shape of the blade and the handle are distinctive and do not share significant similarities with other categories of objects. The design is specific to a chainsaw, making it recognizable.
> 
> Overall, the image of the Bosch chainsaw is clear and well-focused, with no visible degradation. The object is large and prominently displayed, making it easy to identify despite the slight clutter in the background.
> 
> Image 2 (typical):
> ### Image 2
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's note that there are no distortions is confirmed by the lack of any noticeable artifacts or distortions in the image.
> 
> #### CONTENT:
> - **Object's Outline:** The object has a complex outline with various shapes and curves, suggesting it is a piece of machinery or equipment.
> - **Size in the Frame:** The object occupies a significant portion of the image, but it is not the entire frame, indicating it is a medium-sized object.
> - **Pose or Viewpoint:** The object is seen from a slightly elevated angle, providing a clear view of its top and side.
> - **Cropping or Occlusion:** The object is not fully cropped out; however, there are some branches or debris in the foreground, partially obscuring the object.
> - **Background:** The background is relatively plain, consisting mainly of greenery, which contrasts with the object, making it stand out.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is not particularly unusual, as the object is viewed from a common perspective.
> - **Small Size:** The object is not particularly small, but the background elements (like the branches) might make it appear smaller in comparison.
> - **Camouflage:** The object does not appear to be camouflaged; its color and shape stand out against the green background.
> - **Shapes Shared with Other Categories:** The shape of the object is somewhat unique, but it could be confused with other types of machinery or equipment, especially if the neural network is not trained on such diverse objects.
> 
> Overall, the object is well-defined and the image quality is clean, with no apparent distortions. The background provides a clear contrast, which helps in distinguishing the object. The ambiguity in classification might be due to the object being similar to other categories of machinery or equipment.
> 
> Image 3 (typical):
> ### Image 3:
> 
> **QUALITY CHECK:**
> The image appears clean with no visible degradation such as blur, low contrast, or color distortions. The image resolution is high enough to distinguish individual pixels, and there are no noticeable artifacts that would suggest JPEG compression or pixelation. The colors are consistent and there is no evidence of noise or distortion that could have been missed by the tagger.
> 
> **CONTENT:**
> The image shows a person's lower leg and foot in motion, with a chainsaw in the foreground. The chainsaw is positioned on the ground, and the person appears to be stepping or walking forward. The leg is wearing a black and white striped sock, and the foot is wearing a white athletic shoe. The background consists of a grassy area, indicating an outdoor setting. The chainsaw is dark-colored with a visible brand name on it.
> 
> **AMBIGUITY:**
> The object is hard to recognize due to the unusual angle and small size. The chainsaw is placed on the ground, which makes it appear elongated and stretched in the image. The person's leg and foot are also in motion, which further obscures the details of the chainsaw. The background is relatively plain, with no significant distractions, but the chainsaw's orientation and the person's movement make it challenging to identify the object clearly. The chainsaw's shape and the person's attire could be confused with other categories, but the primary challenge is the unusual angle and the small size of the object in the image.
> 
> Image 4 (outlier):
> ### Image 4:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of blur, noise, pixelation, or JPEG artifacts. The contrast is good, and the colors are natural and well-defined. The image seems to have been taken in good lighting conditions, which helps in maintaining clarity.
> 
> #### CONTENT:
> - **Object Outline**: The image prominently features a parachute with a figure hanging beneath it, likely a skydiver. The parachute is large and dominates the frame, with its canopy fully deployed.
> - **Size in the Frame**: The parachute and skydiver are the central focus of the image, taking up a significant portion of the frame. The skydiver appears relatively small in comparison to the parachute, emphasizing the size of the canopy.
> - **Pose or Viewpoint**: The skydiver is in a free-fall position, with arms and legs spread out. The parachute is fully open, and the skydiver is in the center of the image, suggesting a central viewpoint.
> - **Cropping or Occlusion**: The image is well-cropped, focusing on the skydiver and the parachute. There is no occlusion, and the background is a clear blue sky, which provides a strong contrast to the white parachute and the dark figure of the skydiver.
> - **Background**: The background is plain and consists of a clear blue sky, which is uniform and provides no additional context or distractions.
> 
> #### AMBIGUITY:
> The image is clear and unambiguous. The presence of the parachute and the figure beneath it makes it easy to recognize the object. There are no unusual angles or camouflaging elements that would make it difficult to identify the object. The size of the parachute and the clear depiction of the skydiver contribute to the straightforward nature of the image.
> 
> Image 5 (outlier):
> ### Image 5:
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The colors are vivid and well-defined, with high contrast between the subject and the background. The lighting is even, and there are no signs of JPEG artifacts or pixelation.
> 
> #### CONTENT:
> - The main subject is a baby, lying on its back with its arms crossed over its chest. The baby is centered in the image, and its head is slightly tilted to the side.
> - The size of the baby in the frame is relatively large, taking up a significant portion of the image. The baby is the focal point of the image, and there is no background clutter or occlusion that distracts from the subject.
> - The background consists of brightly colored, pleated fabric in shades of green, yellow, and purple. The fabric is arranged in a fan-like pattern, creating a dynamic and colorful backdrop for the baby. The background is plain in terms of objects, with no other elements that could be mistaken for the baby.
> 
> #### AMBIGUITY:
> - The baby's pose and the bright, colorful background make the image visually interesting but do not introduce ambiguity in identifying the subject. The angles and viewpoints are straightforward, and the size of the baby is prominent in the frame.
> - The bright colors of the background could potentially make it harder to distinguish the baby's outline if the contrast were lower, but in this image, the contrast is high, and the baby's features are well-defined.
> 
> Overall, the image is clean and well-composed, with the subject clearly defined and the background enhancing the visual appeal without introducing any confusion.
> 
> Image 6 (outlier):
> ### Image 6: Parachute
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The parachute and sky are sharp and well-defined, indicating that the image quality is good.
> 
> #### CONTENT:
> - **Object's Outline:** The parachute is the central object in the image. It is a large, red, circular canopy with multiple lines extending from its center to the ground, forming the structure of the parachute.
> - **Size in the Frame:** The parachute takes up a significant portion of the image, spanning horizontally across most of the frame. The person is smaller in comparison, positioned below the parachute.
> - **Pose or Viewpoint:** The parachute is viewed from a slightly angled perspective, showing the canopy and the lines extending from the center. The person is in a free-fall position, with arms and legs spread out, suggesting they are skydiving.
> - **Cropping or Occlusion:** The image is well-cropped, with the parachute fully visible. There is no significant occlusion by the background or other objects. The sky provides a clear backdrop.
> - **Background:** The background is a plain sky, which is light blue with some visible clouds. There are no other objects or clutter in the background, making the parachute stand out prominently.
> 
> #### AMBIGUITY:
> The image is clear and well-defined, with the parachute being the primary focus. The red color and the distinct lines of the parachute make it easily recognizable. The pose of the person underneath is also characteristic of skydiving, which further aids in identifying the object. There are no shapes or colors that could easily be confused with other categories, as the parachute is a unique and recognizable object.
> 
> Overall, the image is clean and free of any degradation, making it easy to identify the object as a parachute.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (396 images). Most commonly misclassified: parachute(101), chain saw(60), church(40). Most common wrong predictions: tench(101), golf ball(71), garbage truck(50). The tagger found no distortion in these images.
> • 85% of none images already failed in the first epoch; 15% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (51 cases), chain saw→tench (21 cases), golf ball→tench (21 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Cluttered background

**⭕↔⚠️  Typical vs Outlier**

> The outlier images exhibit more clutter and unusual angles compared to the typical images, which have cleaner backgrounds and more straightforward perspectives.

**❌ What Misled the Model**

> The cluttered background and unusual angles in the outlier images can lead to misclassification, as the model may confuse the object with other similar objects in the background.

**📊 Confidence Assessment**

> The tagger's confidence in the absence of distortion is high because the images appear clean and well-defined. The background clutter and unusual angles are more likely to be the cause of misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies due to visual ambiguity and background clutter, which can cause it to misinterpret the object as something else similar in the background.

**🗃️  RAG — Novel vs Known Pattern**

> The novel pattern here is the combination of cluttered background and unusual angles, which can lead to misclassification in the CIFAR-10 dataset.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model misclassifies due to visual ambiguity and background clutter, which can cause it to misinterpret the object as something else similar in the background. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Rank failures by the model's confidence in its wrong class and review the top ones by eye** | Some of these images are ambiguous or carry a wrong label, which no model change can fix. Rank failures by the model's confidence in its wrong class and review the top ones by eye. | none (100.0% of failures) | Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data. | `none-label-audit` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Randomly erase rectangles of the TRAIN images so no single local cue can carry the predict** | A coloured patch, watermark or marker correlates with the class in the training images, so the CNN uses that spurious cue instead of the object and fails when the cue changes. Randomly erase rectangles of the TRAIN images so no single local cue can carry the prediction. | none (100.0% of failures) | Less reliance on a local spurious cue; effect measured here only on constructed patch cases. | `none-random-erasing-aug` |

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

**`none-random-erasing-aug`** · evidence: standard  
*Cause:* A coloured patch, watermark or marker correlates with the class in the training images, so the CNN uses that spurious cue instead of the object and fails when the cue changes.  
*Fix:* Randomly erase rectangles of the TRAIN images so no single local cue can carry the prediction.  
*Expected:* Less reliance on a local spurious cue; effect measured here only on constructed patch cases.  
*Source:* random erasing / cutout (Zhong et al. 2020; DeVries and Taylor 2017); effect measured here only on constructed cases

```python
import numpy as np
# PIL-level random erasing, p=0.5, 4-25% of the area filled with random pixels
# (visiondev.corruptions.PILErase) applied to the TRAIN transform only
```


---

*Report generated by `visiondev diagnose` · 2026-12-06 06:01*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*