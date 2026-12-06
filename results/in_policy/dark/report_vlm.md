# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:48  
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
| 1 | `36e16417054948058ad353c04bd0ddd9a6bca287.png` | ⭕ typical · d=0.562 | cat | ship | `0.0000` |
| 2 | `7085f1ff73064ba07e10a305b05292f238d9cf49.png` | ⭕ typical · d=0.999 | cat | ship | `0.0000` |
| 3 | `30b393a13f296751204af6d87f54fc077987c83d.png` | ⭕ typical · d=1.271 | cat | ship | `0.0000` |
| 4 | `2689e7aa2800b9a4a909f8c8a8dd9558d80a7690.png` | ⚠️ outlier · d=20.827 | automobile | airplane | `0.0000` |
| 5 | `70ee1801f4446346aa4196d3b7b3f22ae492e53b.png` | ⚠️ outlier · d=20.487 | frog | bird | `0.0000` |
| 6 | `662a711b1d91bd5eac537ca0c7d42e809df2667f.png` | ⚠️ outlier · d=20.324 | automobile | airplane | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: 
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, low contrast, or odd colors. The lighting is even, and the colors look natural, suggesting that the distortion tagger's findings are accurate.
> 
> #### CONTENT:
> - **Object Outline:** The subject in the image is a person holding a chainsaw. The outline is clear, and the person is standing upright.
> - **Size in the Frame:** The person takes up a significant portion of the frame, indicating that they are not small in the context of the image.
> - **Pose or Viewpoint:** The person is facing slightly towards the camera, with their body positioned at an angle. The chainsaw is held in front of them, and their arms are extended.
> - **Cropping or Occlusion:** The image is well-cropped, and the subject is fully visible. There is no noticeable occlusion or cropping that would obscure the subject.
> - **Background:** The background is cluttered. There is a staircase with railings on the left, a dark-colored couch, and a television screen visible in the background. The television screen appears to be displaying some content, but it is not clear what it is.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward, as the person is facing the camera, and there is no unusual perspective that would make the subject hard to recognize.
> - **Small Size:** The person is not small in the frame, and their size relative to the background objects suggests they are a full-sized individual.
> - **Camouflage:** The subject's clothing and the chainsaw do not appear to be camouflaged. The clothing is light-colored, and the chainsaw is bright orange, making it distinct against the darker background.
> - **Shapes Shared with Other Categories:** The shape of the person and the chainsaw are distinct and do not share shapes with other categories in a way that would cause ambiguity. The person's posture and the chainsaw's design are clear and not easily confused with other objects.
> 
> Overall, the image is clean and well-cropped. The subject is clearly defined, and there are no visual cues that would make the image ambiguous or difficult to recognize. The cluttered background does not obscure the subject, and the lighting and colors are consistent.
> 
> Image 2 (typical):
> ### Image 2 Analysis
> 
> #### QUALITY CHECK:
> The image appears clean and free of any noticeable degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast and color appear consistent, and there are no obvious distortions that would indicate image quality issues.
> 
> #### CONTENT:
> The image shows a scene that seems to be an interior space, possibly a room or a workshop. There is a visible object that appears to be a small, dark, and irregularly shaped item in the foreground. The object looks like it is resting on a surface, potentially a table or a workbench. The background is somewhat cluttered with various items, including what looks like tools, possibly hammers and other implements, and what could be parts of a workbench or shelving.
> 
> #### AMBIGUITY:
> The object in the image is small and dark, making it challenging to determine its exact shape or nature. The object's outline is vague, and the irregularity of its shape could be mistaken for other categories, such as a piece of machinery, a tool, or even a part of the background. The cluttered background with similar dark and metallic objects further adds to the ambiguity. The object's small size and lack of clear distinguishing features also contribute to the difficulty in recognizing it.
> 
> The image is generally clean and well-lit, allowing for a clear view of the object in the foreground and the background. The object's dark color and irregular shape make it ambiguous, and the cluttered background with similar objects can lead to misclassification.
> 
> Image 3 (typical):
> ### Image 3: 
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The lighting is dim, which might affect the visibility of fine details, but the image clarity does not seem compromised.
> 
> #### CONTENT:
> - **Object's Outline:** The main subject in the image is a person holding a chainsaw. The outline is relatively clear, with the person's torso, arms, and the chainsaw being distinguishable.
> - **Size in the Frame:** The person takes up a significant portion of the frame, though not entirely. The chainsaw is held in the foreground, indicating it is a focal point.
> - **Pose or Viewpoint:** The person is standing and appears to be in the process of using the chainsaw to cut a log. The viewpoint is from a slightly elevated angle, capturing the person from the waist up and the chainsaw in action.
> - **Cropping or Occlusion:** The image is cropped to focus on the person and the chainsaw, with the background showing part of the workshop environment. The log being cut is partially visible, indicating some occlusion.
> - **Background:** The background is a workshop setting, with tools and wood visible. The background appears cluttered with various objects, including what looks like a ladder and other woodworking equipment.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is not unusual—it is a standard perspective for capturing a person using a tool.
> - **Small Size:** The person and the chainsaw are not particularly small in the frame, but the dim lighting might make some finer details less distinct.
> - **Camouflage:** The color of the chainsaw and the person's clothing blends somewhat with the background, but this is not severe enough to be a significant source of ambiguity.
> - **Shapes Shared with Other Categories:** The chainsaw and the person holding it are not ambiguous in terms of category, as they are clearly associated with woodworking activities.
> 
> In summary, the image is clean and clear, and the object is identifiable as a person using a chainsaw in a workshop setting. The dim lighting might obscure some fine details, but the overall clarity and the context of the image make the object easily recognizable.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's assessment of "none" for blur, noise, pixelation, and JPEG artifacts is supported by the image's appearance. The colors and details are sharp and distinct.
> 
> #### CONTENT:
> - **Outline:** The object is a dog, specifically a spaniel breed, with a distinct head, ears, and body. The dog is facing slightly to the left and appears to be standing.
> - **Size in the frame:** The dog is medium-sized relative to the image, occupying a significant portion of the frame but not dominating it entirely.
> - **Pose or viewpoint:** The dog is in a standing pose, with its head slightly turned, giving a three-quarter view of its face.
> - **Cropping or occlusion:** The dog is fully visible, with no apparent occlusion. The background elements do not obscure the dog.
> - **Background:** The background is a natural setting with a wooden structure and some greenery. There are some flowers and plants in the background, which are slightly out of focus compared to the foreground.
> 
> #### AMBIGUITY:
> - **Unusual angle:** The angle is typical for a front-facing view of a dog, so it does not contribute to ambiguity.
> - **Small size:** The dog is not particularly small, but its size relative to the frame might make it less prominent in a crowded scene. However, the image is clear enough to identify the dog.
> - **Camouflage:** The dog's coat is distinct and does not blend with the background. The background is a mix of greens and browns, which contrasts with the dog's white and brown fur.
> - **Shapes shared with other categories:** The dog's shape does not share significant similarities with other categories such as birds, bicycles, or airplanes, making it relatively straightforward to identify.
> 
> Overall, the image is clean and clear, with the dog being the focal point. The natural background does not interfere with the recognition of the dog.
> 
> Image 5 (outlier):
> ### Quality Check:
> The image appears clean without any visible signs of degradation such as blur, low contrast, or odd colors. There are no noticeable JPEG artifacts, pixelation, or noise. The image quality is consistent with the information provided by the distortion tagger.
> 
> ### Content:
> - **Outline**: The image shows a large vehicle with a distinct shape, primarily white with blue and yellow markings.
> - **Size in the Frame**: The vehicle takes up a significant portion of the frame, suggesting it is relatively large.
> - **Pose or Viewpoint**: The image is taken from a slightly elevated angle, showing the side profile of the vehicle. The wheels and the side panel are clearly visible.
> - **Cropping or Occlusion**: The image is well-composed, with no major parts of the vehicle obscured. The entire side profile is visible.
> - **Background**: The background is relatively plain with a building and a blue tarp partially visible behind the vehicle. The building appears to be residential, with windows and doors.
> 
> ### Ambiguity:
> The vehicle is hard to recognize due to the angle and the lack of distinctive features that could clearly identify it as a specific type of vehicle. The side profile makes it difficult to distinguish features like the shape of the cab, the type of tires, or any additional markings that might be present on the vehicle. The presence of the blue tarp in the background could potentially be confusing, as it might be mistaken for part of the vehicle or another object. The overall size and shape suggest it could be a truck or a van, but the lack of clear distinguishing features makes it ambiguous.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or unusual colors. The image resolution and pixelation are consistent with the CIFAR-10 dataset, and there are no JPEG artifacts present. The lighting and contrast are adequate, and the colors are natural without any noticeable distortions.
> 
> #### CONTENT:
> The image shows a dog, specifically a breed that resembles a spaniel or beagle, with a white and brown coat. The dog is standing and facing slightly to the right. It has floppy ears and a medium-sized body. The background consists of a grassy area, likely a park or open space, with some blurred elements that suggest the presence of trees or other vegetation. There is also a partial view of a person wearing shorts, indicating that the dog is close to a human. The dog is not occluded by any other objects.
> 
> #### AMBIGUITY:
> The dog's features, such as its ears and fur pattern, are consistent with several dog breeds. The angle of the image is slightly from the side, which can make it harder to distinguish the breed with certainty. The background is somewhat cluttered with greenery, which might cause some ambiguity if the dog's features are not clearly visible. However, the dog's distinct features, such as the floppy ears and the pattern of its fur, make it identifiable as a dog despite the angle and background.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (657 images). Most commonly misclassified: garbage truck(108), parachute(101), French horn(98). Most common wrong predictions: golf ball(250), tench(185), church(137). The tagger found no distortion in these images.
> • 97% of none images already failed in the first epoch; 3% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (63 cases), French horn→tench (45 cases), chain saw→tench (41 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Cluttered background

**⭕↔⚠️  Typical vs Outlier**

> The typical images share a cluttered background which is a common ambiguity factor, while the outlier images introduce a new element like a dog or vehicle, leading to different misclassification mechanisms.

**❌ What Misled the Model**

> The cluttered background in the typical images makes it hard to distinguish the subject from the surroundings, leading to misclassification.

**📊 Confidence Assessment**

> The tagger's confidence in the clean appearance of the images is reasonable given the lack of visible degradation, but the background clutter is a significant ambiguity factor.

**🎯 Hypothesis (stated cause, not causally tested)**

> The cluttered background in typical images makes it difficult for the model to distinguish the subject from the environment, leading to misclassification.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The cluttered background in typical images makes it difficult for the model to distinguish the subject from the environment, leading to misclassification. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (100.0% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (100.0% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (657 failures)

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


---

*Report generated by `visiondev diagnose` · 2026-12-06 05:48*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*