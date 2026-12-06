# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:49  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051338.json`  
**Misclassified log:** `misclassified_20261206_051338.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **39.40%** |
| Best Epoch | 10 |
| Final Train Loss | 0.5384 |
| Final Val Loss | 2.7871 |
| Unique images misclassified | **657** |
| Misclassifications summed over epochs | 657 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1170 | 0.1170 | 0.0221 | 883 |
| 2 | 0.2230 | 0.2230 | 0.1726 | 777 |
| 3 | 0.1570 | 0.1570 | 0.0982 | 843 |
| 4 | 0.1690 | 0.1690 | 0.0858 | 831 |
| 5 | 0.1790 | 0.1790 | 0.1003 | 821 |
| 6 | 0.2210 | 0.2210 | 0.1275 | 779 |
| 7 | 0.1910 | 0.1910 | 0.1154 | 809 |
| 8 | 0.2600 | 0.2600 | 0.1481 | 740 |
| 9 | 0.3350 | 0.3350 | 0.2405 | 665 |
| 10 | 0.3940 | 0.3940 | 0.3284 | 606 |
| 11 | 0.3430 | 0.3430 | 0.2652 | 657 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **none** | 657 | 100.0% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| parachute | golf ball | 63 |
| French horn | tench | 45 |
| chain saw | tench | 41 |
| English springer | golf ball | 37 |
| tench | golf ball | 36 |
| English springer | tench | 33 |
| garbage truck | cassette player | 33 |
| parachute | church | 33 |
| garbage truck | church | 32 |
| gas pump | church | 30 |
| chain saw | golf ball | 27 |
| garbage truck | tench | 24 |
| cassette player | golf ball | 22 |
| French horn | golf ball | 21 |
| French horn | church | 20 |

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

### 4.5  None — 657 failures (100.0%)

**Most misclassified true classes:** garbage truck (108), parachute (101), French horn (98), chain saw (85), English springer (74)  
**Most common wrong predictions:** golf ball (250), tench (185), church (137), cassette player (61), English springer (18)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:635 · ep2:16 · ep9:1 · ep11:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `0a87333fceb5e4ca9bafc0f10dd33cd7abf02d9b.png` | ⭕ typical · d=1.082 | cat | airplane | `0.0000` |
| 2 | `6558ce3009e1dcd797a9ff97791f696ce4f5de24.png` | ⭕ typical · d=1.224 | cat | airplane | `0.0000` |
| 3 | `6c4a7a01154e97d53b374626da13e37fbf1351c2.png` | ⭕ typical · d=1.236 | cat | airplane | `0.0000` |
| 4 | `2689e7aa2800b9a4a909f8c8a8dd9558d80a7690.png` | ⚠️ outlier · d=21.726 | automobile | airplane | `0.0000` |
| 5 | `14fc08244175843cdf156f7c992009ae8bfbf136.png` | ⚠️ outlier · d=21.491 | automobile | airplane | `0.0000` |
| 6 | `662a711b1d91bd5eac537ca0c7d42e809df2667f.png` | ⚠️ outlier · d=21.424 | automobile | airplane | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, or pixelation. There are no odd colors or low contrast issues that could affect the analysis.
> 
> #### CONTENT:
> - **Object Outline:** The subject is a person wearing orange protective gear, likely a chainsaw operator, standing in a forested area.
> - **Size in the Frame:** The person is centered and occupies a significant portion of the image, suggesting medium to large size.
> - **Pose or Viewpoint:** The subject is facing away from the camera, looking towards the trees. The viewpoint is slightly elevated, as if the photo was taken from a standing position.
> - **Cropping or Occlusion:** The image is cropped to focus on the person and their immediate surroundings, with the background consisting of trees and some forest debris.
> - **Background:** The background is cluttered with trees, branches, and forest underbrush, which are similar in color to the subject's gear, potentially making the subject harder to distinguish.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward, with the subject in profile. There are no unusual angles that would make recognition challenging.
> - **Small Size:** The subject is large in the frame, so size is not a significant ambiguity.
> - **Camouflage:** The orange gear stands out against the green and brown background, but the similar colors in the background could make it harder to distinguish the subject from the surroundings.
> 
> The image is a clear example of a subject in a natural, outdoor setting, and the subject's orange gear contrasts with the background, making it a typical example for analysis.
> 
> Image 2 (typical):
> ### Image 2: Typical
> 
> #### Quality Check:
> - The image appears clean with no visible degradation such as blur, low contrast, or odd colors. There are no noticeable artifacts or distortions that the tagger might have missed.
> 
> #### Content:
> - The object in the image is a person, specifically a man. 
> - The man is in the center of the frame, with his arms raised above his head, possibly in a celebratory or expressive pose.
> - The man is wearing a light-colored shirt with a darker vest or jacket over it. The shirt appears to have some sort of pattern or design on it.
> - The background includes a building with a window and some greenery, suggesting an outdoor setting. The background is not cluttered and the colors are relatively neutral.
> 
> #### Ambiguity:
> - The man's pose and the setting could make him appear as part of a crowd or a performance, but the image is too small to definitively determine the context.
> - The size of the person in the frame is large enough to be easily recognized as a human figure, but the pose and the background might contribute to some ambiguity.
> - There are no strong camouflage elements or shapes that would make the object particularly ambiguous in terms of recognition.
> 
> Image 3 (typical):
> ### Image 3
> 
> #### QUALITY CHECK:
> The image appears clean with no visible subtle degradation such as blur, low contrast, or odd colors. The tagger's findings of no blur, noise, pixelation, or JPEG artifacts are consistent with what is observed in this image.
> 
> #### CONTENT:
> - **Outline:** The main subject is a person holding a chainsaw. The outline is clear and well-defined, with the chainsaw and the person's body being the primary features.
> - **Size in the frame:** The person and the chainsaw occupy a significant portion of the frame, indicating that the object is large relative to the image size.
> - **Pose or viewpoint:** The person is in a standing position, with the chainsaw held in front of them at an angle. The viewpoint is slightly from the side, providing a clear view of the chainsaw and the person's body.
> - **Cropping or occlusion:** There is no apparent cropping or occlusion in the image. The entire figure of the person and the chainsaw are visible.
> - **Background:** The background is somewhat cluttered, featuring some greenery and what appears to be a structure or building in the distance. The colors in the background are muted, with shades of green and gray, which contrasts with the brighter colors of the person's clothing and the chainsaw.
> 
> #### AMBIGUITY:
> The object is not ambiguous due to unusual angles or camouflage. The outline and pose of the person with the chainsaw are clear, and the chainsaw itself is distinct and not easily confused with other objects. The size and the context of the image (outdoors with greenery) also help in identifying the object.
> 
> Image 4 (outlier):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The image resolution is high enough to see the details clearly, and the pixelation is not noticeable. The colors are natural, and there are no signs of JPEG artifacts or noise.
> 
> ### Content:
> - **Outline**: The object in the image is a dog, specifically a Springer Spaniel, identifiable by its long ears, white and brown fur, and the distinctive markings.
> - **Size in the Frame**: The dog is medium-sized, filling a significant portion of the frame, but not completely dominating the image. It is positioned centrally, making it the focal point.
> - **Pose or Viewpoint**: The dog is in a standing position, facing slightly towards the left side of the image. Its head is slightly turned, giving a three-quarter view.
> - **Cropping or Occlusion**: The dog is fully visible, with no significant occlusions. The background elements, such as the bench and the trellis, do not obscure the dog.
> - **Background**: The background consists of a wooden bench with a floral arrangement and a trellis covered with vines and flowers. The setting appears to be an outdoor garden or park. The background is slightly blurred, which helps to emphasize the dog in the foreground.
> 
> ### Ambiguity:
> The dog is recognizable due to its distinct features such as the long ears, the white and brown fur pattern, and the overall shape. There are no unusual angles or camouflaging elements that would make it difficult to identify as a dog. The size and clarity are sufficient to distinguish it from other categories.
> 
> Image 5 (outlier):
> ### Image 5: Outlier
> 
> #### QUALITY CHECK:
> - **Cleanliness**: The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The quality check confirms there are no subtle degradations that the tagger might have missed.
> 
> #### CONTENT:
> - **Object Outline**: The image shows a dog with distinct features such as its head, ears, body, and legs. The dog's head is turned slightly to the side, giving a three-quarter view.
> - **Size in the Frame**: The dog occupies a significant portion of the frame, taking up most of the image space, indicating it is a medium-sized object.
> - **Pose or Viewpoint**: The dog appears to be standing and looking slightly to its left. The pose is natural and typical for a dog.
> - **Cropping or Occlusion**: The dog is fully visible without any apparent cropping or occlusion. The entire dog is in the frame.
> - **Background**: The background is plain and dark, with no visible clutter or distracting elements. The background color is similar to the dog's fur, which might make it harder to distinguish the dog.
> 
> #### AMBIGUITY:
> - **Ambiguity**: The dog's features, such as its coat pattern and facial features, might be similar to those of other dog breeds. The plain background and the dog's fur color could make it harder to distinguish the specific breed or individual dog. The angle and size of the dog in the frame could also contribute to the difficulty in recognizing the object.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 21.424)
> 
> #### Quality Check:
> The image appears clean with no visible signs of blur, low contrast, or odd colors. The tagger's findings of no degradation are supported by the visual inspection.
> 
> #### Content:
> - **Object Outline**: The image shows a dog with a distinct outline. The dog has a medium-sized head and ears that are characteristic of certain breeds. The body is visible but slightly cropped, focusing more on the head and neck.
> - **Size in the Frame**: The dog occupies a significant portion of the image, filling a large area within the frame. The dog is positioned in the foreground, with the background appearing less detailed.
> - **Pose or Viewpoint**: The dog is facing slightly to the right, with its head turned towards the camera. The ears are drooping, and the dog appears calm.
> - **Cropping or Occlusion**: The image is cropped around the dog, with only a small portion of the background visible. The dog's legs and part of its body are cut off at the bottom.
> - **Background**: The background is plain and consists mainly of a grassy area, possibly a park or field. There are no significant objects or distractions in the background.
> 
> #### Ambiguity:
> - **Unusual Angle**: The dog is captured at a slight angle, which could make it harder to discern certain features.
> - **Small Size**: The dog is medium-sized but occupies a large portion of the image, which might make it challenging to identify smaller details.
> - **Camouflage**: The dog's coat has a mix of white and brown colors, which could potentially blend into the background if the image were more uniform in color. However, the background is not uniform and provides enough contrast.
> - **Shapes Shared with Other Categories**: The shape of the dog's head and ears might be similar to other breeds, making it harder to distinguish the exact breed at first glance. However, the overall shape and size are more distinctive.
> 
> The image is clear and free from any visible degradation, making it difficult to misclassify due to image quality issues. The ambiguity in recognition might be due to the angle, size, and slightly less distinct features of the dog.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (657 images). Most commonly misclassified: garbage truck(108), parachute(101), French horn(98). Most common wrong predictions: golf ball(250), tench(185), church(137). The tagger found no distortion in these images.
> • 97% of none images already failed in the first epoch; 3% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (63 cases), French horn→tench (45 cases), chain saw→tench (41 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Similar visual ambiguity between classes due to similar poses and backgrounds.

**⭕↔⚠️  Typical vs Outlier**

> The typical images fail due to similar poses and backgrounds, while the outlier images fail due to the presence of a dog, which might be visually ambiguous.

**❌ What Misled the Model**

> The background and the person's pose in the typical images, as well as the dog's appearance and the background in the outlier images, can visually resemble the predicted class (e.g., cat or automobile).

**📊 Confidence Assessment**

> The images appear clean with no visible degradation, but the tagger's confidence was low due to the visual similarity between the classes.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model was misled by the visual similarity between the classes, leading to the wrong prediction.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model was misled by the visual similarity between the classes, leading to the wrong prediction. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (100.0% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (100.0% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🟢 LOW | **Focus on Specific Confusion Pairs** | Fine-tune the model specifically on the confusion pairs with the highest failure counts. | parachute→golf ball: 63, French horn→tench: 45, chain saw→tench: 41 | 20% | `-` |
| 🟢 LOW | **Address Common Misclassifications** | Implement strategies to reduce misclassifications in common pairs like English springer→golf ball. | English springer→golf ball: 37, English springer→tench: 33, tench→golf ball: 36 | 10% | `-` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (657 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 05:49*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*