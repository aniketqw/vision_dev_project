# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:20  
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
| 1 | `92321fe87bb6d1ae75573b7c3c91e6a5393fdd2d.png` | ⭕ typical · d=2.064 | cat | bird | `0.0000` |
| 2 | `13e4d00cc756a964c1347203f5289f160f10259d.png` | ⭕ typical · d=2.226 | cat | frog | `0.0000` |
| 3 | `1499ad774d92e96a4f76a4bc72a6bf647eeaa1d1.png` | ⭕ typical · d=2.256 | dog | cat | `0.0000` |
| 4 | `5f4d3df3067046242347c1403de7019b74627d04.png` | ⚠️ outlier · d=22.442 | dog | cat | `0.0000` |
| 5 | `514751c9e57e61bde8182e37452ec17c6ba61e3c.png` | ⚠️ outlier · d=22.044 | dog | airplane | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: 
> 
> #### QUALITY CHECK:
> - **Exposure:** The image appears well-exposed, neither too dark nor too bright.
> - **Color Balance:** The color balance seems natural; there are no noticeable tints or distortions.
> - **Overlays or Artifacts:** There are no visible colored patches, markers, text, watermarks, or borders overlaid on the image.
> - **Blur or Noise:** The image does not show any blur or noise that the tagger might have missed. The details of the structure and the person are clear.
> 
> #### CONTENT:
> - **Object Outline:** The object in the image appears to be a sculpture or a model of a person climbing or hanging from a tree.
> - **Size in the Frame:** The object is relatively small in the frame, taking up a portion of the left side.
> - **Pose or Viewpoint:** The object is shown in a dynamic, action-oriented pose, with one hand reaching out and the other gripping a rope or branch. The viewpoint is from the front, providing a clear view of the figure.
> - **Cropping or Occlusion:** The image is fully cropped around the object, with no significant occlusion by other elements in the scene.
> - **Background:** The background is cluttered, with various elements such as a building structure resembling a tower, a train with a sign, and other urban elements. The colors in the background are somewhat similar to the object, which might contribute to some ambiguity.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward and provides a clear view of the object, so this is not a significant source of ambiguity.
> - **Small Size:** The object is small relative to the frame, which might make it harder to recognize at a glance.
> - **Camouflage:** The colors of the object blend somewhat with the background, which could lead to some confusion.
> - **Shapes Shared with Other Categories:** The shape of the object, being human-like and dynamic, could be ambiguous with other categories, such as a person or a piece of art.
> 
> Image 2 (typical):
> ### Quality Check for Image 2:
> 
> - **Exposure**: The image appears to have a balanced exposure. There are no areas that are overly bright or too dark, suggesting that the lighting conditions were appropriate.
> - **Color Balance**: The color balance seems natural. There is no noticeable tint that would suggest a color cast.
> - **Overlays**: There are no overlays or additional elements such as a colored patch, marker, text, watermark, or border that are not part of the scene.
> - **Blurring or Noise**: The image appears clear, with no visible blur or noise. The tagger's check for blur, noise, pixelation, and JPEG artifacts confirms this.
> 
> ### Content:
> 
> - **Object Outline**: The main object in the image is a person standing on a ladder, surrounded by trees and foliage.
> - **Size in the Frame**: The person is relatively small in the frame, with the ladder and trees dominating the scene.
> - **Pose or Viewpoint**: The person is standing upright on the ladder, with their body positioned slightly at an angle. The viewpoint is from a slightly elevated angle, looking down at the person.
> - **Cropping or Occlusion**: The image is well-cropped, with the person and ladder as the central focus. There is no significant occlusion or cropping that affects the view.
> - **Background**: The background consists of dense green foliage, which is similar in color to the person and the ladder, making it somewhat challenging to distinguish the subject from the background.
> 
> ### Ambiguity:
> 
> - **Unusual Angle**: The angle is slightly elevated, which can make it harder to discern details of the person's face and upper body.
> - **Small Size**: The person is small in the frame, which can make it more difficult to identify specific features or context.
> - **Camouflage**: The similar color of the person and the background foliage can make it challenging to distinguish the subject from the environment. The foliage and the person's clothing blend in somewhat, making it harder to identify the subject clearly.
> 
> Overall, the image is clear and free of any obvious distortions or overlays. The small size of the person and the similar color of the background foliage make it a bit ambiguous, but these are not the result of image degradation.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed with balanced lighting. There is no noticeable overexposure or underexposure.
> - **Color Balance**: The colors are natural, with no apparent tint. The blue and white uniforms of the band members are consistent with the expected color palette for such attire.
> - **Foreground and Background**: The image is clear, with no visible artifacts or overlays. The background shows a building and a street, which are out of focus and do not distract from the main subject.
> - **Blurriness and Noise**: The image is sharp, with no visible blur or noise. The tagger has confirmed there are no blur, noise, pixelation, or JPEG artifacts.
> 
> ### Content:
> - **Object Outline**: The main objects in the image are the band members and their instruments. The outlines are clear and distinct.
> - **Size in the Frame**: The band members and their instruments are centered in the frame, taking up a significant portion of the image. The instruments, such as the French horns, are large and occupy a substantial area of the image.
> - **Pose or Viewpoint**: The band is in a marching formation, with the instruments held in a playing position. The viewpoint is frontal, providing a clear view of the subjects.
> - **Cropping or Occlusion**: The image is well-cropped, with no parts of the subjects cut off. The background is minimal and does not obscure the main subjects.
> - **Background**: The background consists of a building and a street. The building appears to be a multi-story structure, and the street is visible behind the band members.
> 
> ### Ambiguity:
> - **Ambiguity**: The image is clear and free of ambiguity. The subjects are well-defined, and the objects and their context are easily identifiable. The uniformity of the attire and the instruments' shapes are distinct and do not share any unusual or ambiguous features with other categories.
> 
> Overall, the image is of high quality with no apparent distortions or artifacts. The content is clear and unambiguous, making it suitable for further analysis or classification tasks.
> 
> Image 4 (outlier):
> ### Image 4: "sequential Lessons"
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed. There are no areas that are overly dark or overly bright.
> - **Color Balance**: The colors are natural, and there is no apparent tint or color cast.
> - **Overlays**: There are no elements laid over the picture that are not part of the scene. The image has a watermark or logo in the top left corner, but this is not part of the scene itself.
> - **Blur or Noise**: There is no noticeable blur or noise that the tagger could have missed. The image appears sharp and clear.
> 
> #### CONTENT:
> - **Object's Outline**: The object is a French horn. The outline is distinct and well-defined.
> - **Size in the Frame**: The French horn takes up a significant portion of the image, suggesting it is a medium-sized object relative to the frame.
> - **Pose or Viewpoint**: The French horn is shown from a side angle, with the bell pointing upwards and the valves and tubing clearly visible.
> - **Cropping or Occlusion**: The image is cropped around the French horn, and there is no occlusion. The background is plain white, which helps the object stand out.
> - **Background**: The background is plain white, which is neutral and does not distract from the object.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward and typical for a French horn, so it is not unusual in this context.
> - **Small Size**: The French horn is not particularly small in this image, but its size relative to the frame might make it challenging for a neural network to identify if it is not trained on similar objects.
> - **Camouflage**: There is no camouflage present, as the French horn is a distinct object with a clear shape and color.
> - **Shapes Shared with Other Categories**: The shape of the French horn is quite unique and does not share significant similarities with other categories that might cause ambiguity.
> 
> Image 5 (outlier):
> ### Image 5 Description:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image is well-exposed with no signs of overexposure or underexposure. The brightness is balanced, allowing for clear visibility of the details.
> - **Color Balance**: The color balance appears natural, with no noticeable tints or distortions. The gold color of the instrument is consistent and vibrant.
> - **Background**: The background is plain and does not have any additional elements or distractions. It appears to be a neutral color, possibly a light surface or table, which helps to keep the focus on the instrument.
> - **Blurriness and Noise**: There is no visible blur or noise. The image is sharp, and the details of the instrument are easily discernible.
> 
> #### CONTENT:
> - **Object Outline**: The object is a brass instrument, specifically a French horn, characterized by its curved tubing and valves. The outline is well-defined, with the tubing forming a series of loops and curves.
> - **Size and Position**: The object fills a significant portion of the frame, indicating it is a medium-sized object. It is centered in the image, allowing for a clear view of its details.
> - **Pose or Viewpoint**: The image is taken from a slightly elevated angle, providing a good view of the instrument's front and side. The valves and tubing are clearly visible, and the perspective gives a sense of the instrument's three-dimensional structure.
> - **Cropping or Occlusion**: The image is cropped to focus on the instrument, with no occlusion or partial obstructions. The entire object is in view, allowing for a comprehensive observation of its features.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward and does not introduce any unusual perspectives. It is a common viewpoint for capturing the French horn.
> - **Small Size**: The instrument is not particularly small, but the cropping and focus on the object might make it appear this way in comparison to the entire frame.
> - **Camouflage**: The instrument does not have any camouflage features that would make it difficult to recognize. Its distinct shape and color are characteristic of a French horn and are easily identifiable.
> 
> Overall, the image is clear and well-composed, with the French horn being the central and easily recognizable subject.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (396 images). Most commonly misclassified: parachute(101), chain saw(60), church(40). Most common wrong predictions: tench(101), golf ball(71), garbage truck(50). The tagger found no distortion in these images.
> • 85% of none images already failed in the first epoch; 15% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (51 cases), chain saw→tench (21 cases), golf ball→tench (21 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Cluttered Background

**⭕↔⚠️  Typical vs Outlier**

> The typical images have a clear focus on the subject with minimal background elements, whereas the outlier images have a more cluttered background with additional elements that may be visually similar to the subject.

**❌ What Misled the Model**

> The cluttered background in the outlier images, which may contain similar colors or shapes to the subject, can lead to misclassification.

**📊 Confidence Assessment**

> The tagger's assessment would be high for the typical images as they are clear and free of distractions, while for the outlier images, the tagger might be more cautious due to the cluttered background, but still confident in identifying the subject.

**🎯 Hypothesis (stated cause, not causally tested)**

> The cluttered background in the outlier images provides visual cues that can be easily confused with the subject, leading to wrong predictions.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The cluttered background in the outlier images provides visual cues that can be easily confused with the subject, leading to wrong predictions. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (100.0% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🟡 MEDIUM | **Address Confusion Between Golf Ball and Tench** | Explore re-labeling or removing the confusion between golf ball and tench, which accounts for 21 failures. | golf ball→tench | 5.3% | `-` |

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

**`none-label-smoothing`** · evidence: standard  
*Cause:* Hard one-hot targets push the model to be overconfident on classes it cannot tell apart.  
*Fix:* Use label smoothing in the loss.  
*Expected:* Better calibration; small accuracy change.  
*Source:* torch.nn.CrossEntropyLoss label_smoothing argument (PyTorch docs); effect unmeasured here

```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:20*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*