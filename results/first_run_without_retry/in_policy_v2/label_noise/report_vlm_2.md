# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:21  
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
| 1 | `4a48bce2aa5b5ce7978ef5c3be532ddc27e1522b.png` | ⭕ typical · d=0.394 | cat | airplane | `0.0000` |
| 2 | `73ed96fc78ca047b54c63cf86d58f582c276aba7.png` | ⭕ typical · d=0.482 | cat | airplane | `0.0000` |
| 3 | `6517a4c4a092e5678752c435a2dd315ccbbd236a.png` | ⭕ typical · d=1.122 | cat | airplane | `0.0000` |
| 4 | `96aedeedd9b7fba525ec0f75b9026960838c8957.png` | ⚠️ outlier · d=20.872 | truck | bird | `0.0000` |
| 5 | `385ae52ad3417298565f2e58e4d4fb232ffcbfdc.png` | ⚠️ outlier · d=20.203 | truck | ship | `0.0000` |
| 6 | `2e83f8704fcf134bbd57213a3bf2ea7b7acb73d3.png` | ⚠️ outlier · d=20.025 | ship | airplane | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have normal exposure. The lighting is even, with no areas that are overly bright or dark.
> - **Color Balance**: The color balance seems natural. There is no apparent tint or color cast that would indicate a problem with color balance.
> - **Overlays or Distractions**: There are no visible overlays, such as text, watermarks, or borders. The image is clean and free of such elements.
> - **Noise and Blur**: There is no noticeable noise or blur. The image appears sharp and clear, with no artifacts that a distortion tagger would have missed.
> 
> ### Content:
> - **Object Outline**: The object in the image is a person wearing a yellow helmet, a gray jacket, and red pants. The person is standing and appears to be engaged in some form of work or activity, possibly related to construction or maintenance.
> - **Size in the Frame**: The person occupies a significant portion of the image, but is not entirely filling the frame. They are positioned centrally, with the upper body and head clearly visible.
> - **Pose or Viewpoint**: The person is standing upright, facing slightly towards the left side of the frame. The pose is natural, and the viewpoint is straightforward, providing a clear view of the person.
> - **Cropping or Occlusion**: The image is not cropped in a way that obscures any significant part of the person. The entire figure is visible, with no parts cut off or hidden.
> - **Background**: The background is cluttered with various elements. There are trees, bushes, and what appears to be a piece of equipment or machinery to the right. The background is not plain and provides context for the setting.
> 
> ### Ambiguity:
> - **Ambiguity**: The person in the image is wearing a helmet and appears to be engaged in some form of manual labor. However, due to the lack of additional context or distinguishing features, it is difficult to determine the exact nature of the activity or the specific role of the person. The uniform and protective gear suggest a profession that involves safety and possibly outdoor work, but the exact object class (e.g., worker, construction worker, maintenance worker) is not clear from the image alone.
> 
> Overall, the image quality is good, with no apparent distortions or issues affecting the clarity of the subject. The content is clear, and the object is well-defined, although the specific role or activity of the person is ambiguous without additional context.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed with neither overexposed nor underexposed areas. The brightness level seems balanced.
> - **Color Balance**: The colors appear natural with no apparent tint. The orange of the jacket and the green of the foliage seem accurate.
> - **Overlays**: There are no visible overlays, such as colored patches, markers, text, watermarks, or borders, on the image.
> - **Noise and Blur**: The image does not show any noticeable noise or blur. The tagger's report of no blur, noise, pixelation, or JPEG artifacts is confirmed.
> 
> ### Content:
> - **Object Outline**: The main subject is a person holding a chainsaw. The outline is clear, with the person's body and the chainsaw being distinguishable.
> - **Size in the Frame**: The person is positioned centrally in the frame, and the chainsaw is a significant part of the image. The subject occupies a large portion of the image.
> - **Pose or Viewpoint**: The person is in a side profile, facing to the right. The chainsaw is held at chest height, suggesting a working stance. The viewpoint is straightforward, with no unusual angles.
> - **Cropping or Occlusion**: The image is well-cropped around the subject. There is no significant occlusion, and the background does not obscure any major features of the subject.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is standard and does not obscure any critical features of the subject.
> - **Small Size**: The subject is not particularly small in the frame, but the size could be ambiguous in a larger context without additional reference points.
> - **Camouflage**: The subject's clothing does not blend into the background significantly. The orange jacket stands out against the green foliage.
> - **Shapes Shared with Other Categories**: The shape of the person and the chainsaw are distinct and do not resemble any other common categories that could cause confusion.
> 
> The image appears to be of good quality, with no apparent degradation or distortion. The subject is well-defined, and the image is clear and well-exposed, making it unlikely that the neural network misclassification is due to image quality issues. The subject and object are recognizable, and there is no ambiguity in the visual content.
> 
> Image 3 (typical):
> ### Image 3
> 
> #### QUALITY CHECK:
> - **Exposure**: The exposure appears normal. The image is not too dark or too bright. The lighting seems even, with no significant overexposed or underexposed areas.
> - **Color Balance**: The color balance looks natural. There are no apparent tints or unnatural color shifts.
> - **Layovers**: There are no visible elements laid over the picture that are not part of the scene. The image does not have any colored patches, markers, text, watermarks, or borders.
> - **Blur or Noise**: The image is clear with no noticeable blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is confirmed.
> 
> #### CONTENT:
> - **Object Outline**: The main object in the image is a person holding a chainsaw. The outline is clear, with the person wearing a dark jacket and jeans.
> - **Size in the Frame**: The person is the central subject and takes up a significant portion of the frame, indicating they are the primary focus.
> - **Pose or Viewpoint**: The person is standing and appears to be in the act of using the chainsaw, which is held in front of them. The viewpoint is at eye level, giving a clear view of the subject.
> - **Cropping or Occlusion**: The image is well-cropped, with the person's body and the chainsaw fully visible. There is no occlusion or significant cropping affecting the subject.
> - **Background**: The background is a natural outdoor setting with trees and some fallen leaves on the ground. The background is cluttered with greenery and some red flowers, which provide context but do not obscure the main subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward and typical for a photograph of a person using a chainsaw.
> - **Small Size**: The person is not particularly small in the frame, but the chainsaw and the person's hands holding it could be considered small relative to the overall image.
> - **Camouflage**: The person's clothing and the chainsaw do not seem to be camouflaged. The chainsaw is orange, which stands out against the green background.
> - **Shapes Shared with Other Categories**: There are no shapes in the image that are shared with other categories, making the object easily distinguishable.
> 
> Overall, the image appears to be of high quality with no degradation, and the subject is clearly visible and well-framed.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed. The sky is bright but not overly washed out, suggesting a good balance between light and shadow.
> - **Color Balance**: The color balance is natural. The sky is blue, and the parachute is white, which looks appropriate for the scene.
> - **Overlays**: There are no visible overlays or text on the image. The sky and parachute are the only elements present.
> - **Blur or Noise**: There is no noticeable blur or noise. The image appears sharp and clear.
> 
> ### Content:
> - **Object Outline**: The parachute is the central object, with a distinct outline and clear structure.
> - **Size**: The parachute is large, occupying a significant portion of the image, and the figure is smaller relative to the parachute, indicating it is a person parachuting.
> - **Pose or Viewpoint**: The person is in a typical parachuting position, with arms and legs extended, and the parachute fully deployed.
> - **Cropping or Occlusion**: The image is well-composed, with no significant cropping or occlusion affecting the main subject.
> - **Background**: The background is plain, consisting of a clear blue sky, which helps the parachute stand out.
> 
> ### Ambiguity:
> - **Unusual Angle**: The image is taken from a side angle, which is common in parachute photography.
> - **Small Size**: The person is relatively small in the image, which might make it harder to discern finer details of the figure.
> - **Camouflage**: There is no camouflage present in the image; the parachute and the sky provide a stark contrast, making the subject easily recognizable.
> - **Shapes Shared with Other Categories**: The shapes of the parachute and the person could be confused with other objects, such as a kite or a large, stylized kite, but the context of the image (clear sky, open space) suggests parachuting.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure:** The image is well-exposed; there is no apparent underexposure or overexposure.
> - **Color Balance:** The colors appear natural and balanced. The parachute and the sky have a realistic color palette.
> - **Overlays:** There are no visible overlays, such as a colored patch, marker, text, watermark, or border.
> - **Blur or Noise:** There is no noticeable blur or noise in the image. The edges of the parachute and the person are sharp and clear.
> 
> ### Content:
> - **Object Outline:** The object in the image is a parachute, which is the main focus. It is a large, rectangular shape with a distinct pattern of blue and yellow sections.
> - **Size in the Frame:** The parachute occupies a significant portion of the image, but is not the only element. The sky and a small part of a paper airplane are also visible.
> - **Pose or Viewpoint:** The parachute is open and appears to be in mid-flight. The person is attached to the parachute, and the viewpoint is from below, looking up at the parachute.
> - **Cropping or Occlusion:** The image is well-cropped, with the parachute fully visible. There is no occlusion, and the entire object is in frame.
> 
> ### Ambiguity:
> - **Unusual Angle:** The image is taken from a low angle, looking up at the parachute. This angle is not ambiguous and clearly shows the parachute in its context.
> - **Small Size:** The parachute is quite large in the frame, which helps in identifying it. The size is not a factor in ambiguity.
> - **Camouflage:** The parachute has a distinct pattern, which makes it easily recognizable. There are no shapes that could be confused with other categories.
> - **Shapes Shared with Other Categories:** The shape of the parachute is unique and does not resemble any other object in the image. The paper airplane in the corner is a small, separate object and does not contribute to ambiguity.
> 
> Image 6 (outlier):
> ### QUALITY CHECK:
> - **Exposure**: The image is well-exposed. There are no areas that appear too dark or too bright.
> - **Color Balance**: The colors appear natural. There is no strong tint affecting the overall appearance.
> - **Additional Elements**: There are no colored patches, markers, text, watermarks, or borders visible on the image.
> - **Blur and Noise**: No blur or noise is detected. The image appears sharp and clean.
> 
> ### CONTENT:
> - **Object Outline**: The objects in the image are circular, resembling golf balls or similar objects. They have a distinct shape with a smooth surface and a central dimple.
> - **Size**: The objects are medium-sized, taking up a significant portion of the frame. They are arranged in a grid-like pattern.
> - **Pose or Viewpoint**: The objects are viewed from a slightly elevated angle, providing a clear view of their tops and sides.
> - **Cropping or Occlusion**: The image is not cropped, and all objects are fully visible. There is no occlusion from other objects.
> - **Background**: The background is plain and consists of what appears to be a light brown surface, possibly a table or a display shelf.
> 
> ### AMBIGUITY:
> - The objects are circular and have a dimple in the center, which could be a characteristic of golf balls or similar items. However, the lack of context makes it difficult to definitively identify the objects. The similarity in shape and size with other categories (such as baseballs or similar sports equipment) could lead to ambiguity. The lack of distinctive features such as logos, text, or unique patterns further complicates the identification.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (396 images). Most commonly misclassified: parachute(101), chain saw(60), church(40). Most common wrong predictions: tench(101), golf ball(71), garbage truck(50). The tagger found no distortion in these images.
> • 85% of none images already failed in the first epoch; 15% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (51 cases), chain saw→tench (21 cases), golf ball→tench (21 cases)
> • SUPPORTED: parachute is confused with golf ball. 51 images, rank #1 of the measured pairs.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Visual ambiguity between classes

**⭕↔⚠️  Typical vs Outlier**

> The typical images (images 1, 2, 3) do not fail for the same reason as the outlier images (images 4, 5, 6). The typical images are correctly predicted as 'cat,' while the outliers are misclassified as 'truck' and 'ship.'

**❌ What Misled the Model**

> The person in the image is wearing protective gear, such as a helmet and a jacket, which could be visually similar to the gear worn by workers in the typical images. However, the actual class of the image is not a person but rather an object, such as a parachute or golf balls.

**📊 Confidence Assessment**

> The images appear clean and free of distortions, with no obvious artifacts or blurs. The tagger's confidence in the absence of distortion is high.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies the images due to visual ambiguity between the class of 'person' and 'object,' as the protective gear worn by the person in the image resembles the gear worn by workers in the typical images.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the model confuses the class of 'person' with 'object' due to visual similarity in protective gear.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model misclassifies the images due to visual ambiguity between the class of 'person' and 'object,' as the protective gear worn by the person in the image resembles the gear worn by workers in the typical images. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Randomly erase rectangles of the TRAIN images so no single local cue can carry the predict** | A coloured patch, watermark or marker correlates with the class in the training images, so the CNN uses that spurious cue instead of the object and fails when the cue changes. Randomly erase rectangles of the TRAIN images so no single local cue can carry the prediction. | none (100.0% of failures) | Less reliance on a local spurious cue; effect measured here only on constructed patch cases. | `none-random-erasing-aug` |
| 🔴 HIGH | **Rank failures by the model's confidence in its wrong class and review the top ones by eye** | Some of these images are ambiguous or carry a wrong label, which no model change can fix. Rank failures by the model's confidence in its wrong class and review the top ones by eye. | none (100.0% of failures) | Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data. | `none-label-audit` |
| 🟢 LOW | **Address Parachute → Golf Ball Confusion** | Focus on improving the model's discrimination between parachute and golf ball, as these are the most frequent confusion pair. | parachute→golf ball | 10% | `-` |
| 🟢 LOW | **Address Chain Saw → Tench Confusion** | Improve the model's ability to distinguish between chain saw and tench, as these are the second most frequent confusion pair. | chain saw→tench | 10% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:21*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*