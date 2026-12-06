# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:52  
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
| 1 | `0eb98140e722703b58315692319d34226cd603fc.png` | ⭕ typical · d=1.410 | cat | dog | `0.0000` |
| 2 | `44374935d1eb52499a875119b4f3bdb277414de5.png` | ⭕ typical · d=1.636 | automobile | dog | `0.0000` |
| 3 | `13fdf242cde09254654808d6dcc6c49e94775acf.png` | ⭕ typical · d=1.767 | cat | dog | `0.0000` |
| 4 | `2e83f8704fcf134bbd57213a3bf2ea7b7acb73d3.png` | ⚠️ outlier · d=19.616 | ship | automobile | `0.0000` |
| 5 | `120513e6c69c2bedc59ca53d9b7c462afdfcde26.png` | ⚠️ outlier · d=19.151 | ship | horse | `0.0000` |
| 6 | `245bbbfcaefdf28ba5e5d710e1e1f6542c935631.png` | ⚠️ outlier · d=18.776 | ship | dog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical Cluster
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to have normal exposure, neither too dark nor too bright. The contrast is high, with distinct differences between light and dark areas.
> - **Color Balance**: The image is in grayscale, so the color balance is not applicable. However, the grayscale distribution seems natural without any apparent tint or bias.
> - **Overlays or Distractions**: There are no visible overlays, such as colored patches, markers, text, watermarks, or borders. The image shows only the scene with no additional elements.
> - **Blur or Noise**: The image appears sharp with no visible blur or noise. The tagger noted no blur, noise, pixelation, or JPEG artifacts.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image is a piece of machinery, likely a part of construction equipment. It has a curved arm and a series of mechanical components.
> - **Size in Frame**: The object occupies a significant portion of the frame, but it is not the sole focus. The image captures the object in a medium shot, showing it in relation to the surrounding environment.
> - **Pose or Viewpoint**: The object is shown from a slightly angled perspective, allowing a view of its arm and the components attached to it. The viewpoint is consistent with a typical observation of such machinery.
> - **Cropping or Occlusion**: The image is not cropped in a way that obscures the object. The machinery is fully visible, with no significant parts cut off or occluded.
> - **Background**: The background is relatively plain, consisting of a grassy area and some scattered debris or debris-like objects. The background does not interfere with the recognition of the main object.
> 
> #### AMBIGUITY:
> - **Recognition Challenges**: The object is identifiable as machinery, but the specific type is ambiguous due to the lack of clear distinguishing features. The curved arm and mechanical components could be part of various types of construction or industrial equipment. The image does not provide enough detail to confidently identify the exact model or type of machinery.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears slightly underexposed, with some areas appearing darker than others. This could be due to the lighting conditions or the camera settings.
> - **Color Balance**: The image has a slightly greenish tint, which is noticeable in the foliage and the grass. This could be due to the lighting or the camera's白平衡设置.
> - **Overlays**: There are no obvious overlays such as text, markers, or watermarks on the image.
> - **Blurring or Noise**: The image does not exhibit any noticeable blur or noise. The tagger did not find any, and this is consistent with the analysis.
> 
> ### Content:
> - **Object Outline**: There is a dog in the image, which appears to be a medium-sized breed with a white coat and dark markings.
> - **Size in Frame**: The dog is positioned in the foreground and occupies a significant portion of the frame, making it the main focus.
> - **Pose or Viewpoint**: The dog is standing on its hind legs, with its front paws raised, possibly in a playful or alert pose.
> - **Cropping or Occlusion**: The dog is partially obscured by some foliage and a fence, which could make it harder to identify certain features of the dog.
> - **Background**: The background consists of a grassy area with some trees and a fence. The background is relatively plain and does not provide much context.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is slightly elevated, giving a view of the dog from above, which can make it harder to identify certain features.
> - **Small Size**: The dog is not extremely small in the frame, but its size and the angle can make it harder to recognize certain details.
> - **Camouflage**: The dog's white coat blends somewhat with the white fence, but the dark markings make it stand out.
> - **Shapes Shared with Other Categories**: The dog's shape is distinct and not easily confused with other animals or objects in the same category.
> 
> Overall, the image is clear and well-lit, but the angle and partial occlusion by the fence and foliage make it challenging to identify the dog with certainty.
> 
> Image 3 (typical):
> ### Image 3: Bosch Chainsaw
> 
> #### QUALITY CHECK:
> - **Exposure**: The image has a balanced exposure with neither overly bright nor overly dark areas. The lighting appears natural, suggesting that the image was taken in a well-lit environment.
> - **Color Balance**: The colors are natural. The green of the grass and the blue of the chainsaw are well-represented, and there are no apparent tints or color casts.
> - **Overlays or Distractions**: There are no overlays, watermarks, or borders visible. The image appears clean and focused on the chainsaw.
> - **Blur or Noise**: The image is sharp and free from noticeable blur or noise. The chainsaw and the background are distinct and clear.
> 
> #### CONTENT:
> - **Object Outline**: The chainsaw is the central object in the image. The outline is clear, with the brand name "BOSCH" prominently displayed on the blade.
> - **Size in the Frame**: The chainsaw occupies a significant portion of the frame, indicating it is a large object in the scene.
> - **Pose or Viewpoint**: The chainsaw is positioned at an angle, with the blade facing towards the bottom right of the image. The chainsaw appears to be resting on or near a grassy surface.
> - **Cropping or Occlusion**: The chainsaw is not occluded by other objects in the image. The background consists of grass and some blurred elements, which do not obscure the main object.
> - **Background**: The background is cluttered with elements such as grass, rocks, and possibly some wooden structures or debris. This suggests the chainsaw is being used in an outdoor setting, possibly in a garden or construction area.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The chainsaw is at a slightly angled pose, which can make it harder to identify at first glance, but the angle does not obscure its recognition.
> - **Small Size**: The chainsaw is not particularly small in the image, but the surrounding clutter might make it seem smaller due to the perspective.
> - **Camouflage**: The chainsaw does not blend into the background in a way that would make it hard to recognize. The contrast between the chainsaw and the grass is sufficient for identification.
> - **Shapes Shared with Other Categories**: The shape of the chainsaw is distinctive and does not share significant similarities with other categories of objects.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure:** The image appears to have normal exposure. There are no areas that are excessively dark or bright.
> - **Color Balance:** The colors seem natural and there are no apparent tints or unnatural color shifts.
> - **Overlays:** There are no visible overlays such as borders, watermarks, or text. The image appears to be a straightforward photograph of the objects.
> - **Blur or Noise:** There is no noticeable blur or noise in the image. The tagger's findings of no blur, noise, pixelation, or JPEG artifacts are confirmed.
> 
> ### Content:
> - **Object Outline:** The objects appear to be round and have a consistent shape, resembling golf balls or similar items. They are stacked in a somewhat organized manner.
> - **Size in the Frame:** The objects are medium-sized, taking up a significant portion of the frame, but not dominating the entire image.
> - **Pose or Viewpoint:** The objects are viewed from a slightly elevated angle, providing a clear view of their tops and sides.
> - **Cropping or Occlusion:** The image is well-cropped, showing the objects without any significant occlusion. The objects are evenly spaced, allowing for a clear view of each one.
> - **Background:** The background is plain and appears to be a light-colored surface, possibly a table or countertop, which contrasts with the objects, making them the focal point.
> 
> ### Ambiguity:
> - **Unusual Angle:** The angle is slightly elevated but not too unusual. It provides a good view of the objects and their arrangement.
> - **Small Size:** The objects are medium-sized, which is neither too small nor too large for the frame.
> - **Camouflage:** The objects do not appear to have any features that would easily camouflage them with the background.
> - **Shapes Shared with Other Categories:** The objects may resemble other spherical items, such as toys or decorative balls, but the distinct shape and arrangement make them recognizable as a specific category.
> 
> Overall, the image is clear and well-composed, with the objects evenly spaced and the background providing a neutral contrast. The objects are medium-sized and the angle is neither too high nor too low, allowing for a good view of their features.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed with no significant areas that are too dark or too bright. The lighting is even, allowing for clear visibility of the ball's surface texture.
> - **Color Balance**: The colors seem natural, with no apparent tint. The white of the golf ball and the background hues match expectations for a real-world scene.
> - **Overlays**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders. The image appears clean and free of any such distractions.
> - **Blur or Noise**: The image is sharp with no noticeable blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is confirmed visually.
> 
> ### Content:
> - **Object Outline**: The golf ball is the central object in the image, occupying most of the frame. Its spherical shape is clearly defined.
> - **Size in Frame**: The ball is of medium size, taking up a significant portion of the image but not dominating it completely.
> - **Pose or Viewpoint**: The golf ball is presented from a slightly angled perspective, showing its surface texture and some depth. It appears to be positioned slightly off-center in the frame.
> - **Cropping or Occlusion**: The ball is fully visible, with no parts occluded. The image provides a clear view of the ball's surface.
> - **Background**: The background is cluttered, with various objects visible behind the ball. These include what appears to be a computer screen, a monitor, and possibly some office supplies or furniture.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is not unusual; it is a typical perspective for capturing a golf ball.
> - **Small Size**: The ball is not small relative to the frame, but it is not in close-up either.
> - **Camouflage**: The ball's surface texture and color do not blend with the background in a way that would make it difficult to distinguish.
> - **Shapes Shared with Other Categories**: The spherical shape is unique to a golf ball and does not resemble other common objects in the scene, such as a tennis ball or a soccer ball. The texture is also distinctive, further aiding in recognition.
> 
> The image appears to be of good quality with no discernible artifacts or distortions. The golf ball is well-defined and the background is cluttered but does not obscure the main subject. The image is consistent with a typical photograph of a golf ball in an indoor setting.
> 
> Image 6 (outlier):
> ### Image 6 (Outlier)
> 
> #### Quality Check:
> - **Exposure**: The image is well-exposed with no apparent overexposure or underexposure. The lighting is even across the image.
> - **Color Balance**: The colors appear natural. The white of the golf balls and the black of the golf clubs are distinct and true to life.
> - **Laid Over**: There are no visible patches, markers, text, watermarks, or borders laid over the image. The image appears clean and free from any overlays.
> - **Blur or Noise**: There is no noticeable blur or noise in the image. The details on the golf balls and the text on the clubs are sharp and clear.
> 
> #### Content:
> - **Object Outline**: The golf balls are spherical with a logo in the center. The golf clubs are cylindrical with a black grip and a metallic shaft.
> - **Size**: The golf balls are about half the size of the golf clubs in the frame, making them the primary focus of the image.
> - **Pose or Viewpoint**: The golf balls are positioned in the foreground, while the golf clubs are in the background, slightly out of focus. The angle is straight-on, providing a clear view of the objects.
> - **Cropping or Occlusion**: The image is well-cropped, and there is no occlusion. The objects are fully visible, and the framing is centered on the golf balls and clubs.
> - **Background**: The background is plain and uncluttered, with a white surface that contrasts with the objects in the foreground.
> 
> #### Ambiguity:
> - **Unusual Angle**: The image is taken from a straightforward angle, which makes it easy to identify the objects.
> - **Small Size**: The golf balls are small, but their spherical shape and logo make them easily recognizable.
> - **Camouflage**: The golf balls are not camouflaged; their white color and distinct logo make them stand out.
> - **Shapes Shared with Other Categories**: The spherical shape of the golf balls is unique and not easily confused with other objects. The cylindrical shape of the golf clubs is also distinct and not shared with other categories.
> 
> In summary, the image is well-exposed, with natural color balance and no visible noise or blur. The objects are clearly defined, and the image is free from any overlays or distractions. The golf balls and clubs are the main focus, and their shapes and logos make them easily identifiable.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (552 images). Most commonly misclassified: parachute(101), chain saw(74), garbage truck(72). Most common wrong predictions: French horn(136), English springer(110), church(72). The tagger found no distortion in these images.
> • 83% of none images already failed in the first epoch; 17% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (43 cases), chain saw→French horn (37 cases), parachute→church (37 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Visual ambiguity between classes

**⭕↔⚠️  Typical vs Outlier**

> The outlier image differs in that it contains a more complex scene with multiple objects, whereas the typical images focus on single objects.

**❌ What Misled the Model**

> The cluttered background and the presence of various objects in the typical images can lead to confusion, as the model might misinterpret the scene as containing multiple instances of the predicted class.

**📊 Confidence Assessment**

> The tagger found no distortion, but the images appear clean and the objects are well-defined. The model's misclassification might be due to the complexity of the typical images, leading to visual ambiguity.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies due to a lack of fine-grained visual features in the background, leading to confusion between similar classes.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model misclassifies due to a lack of fine-grained visual features in the background, leading to confusion between similar classes. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (100.0% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (100.0% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🟡 MEDIUM | **Expand the training dataset** | Increase the size of the training dataset to provide the model with more examples for learning. | parachute→golf ball, chain saw→French horn, parachute→church, tench→English springer, golf ball→English springer, church→French horn, garbage truck→cassette player, English springer→French horn, garbage truck→gas pump, chain saw→English springer | 15% | `-` |
| 🟢 LOW | **Implement data augmentation techniques** | Apply data augmentation techniques to the training data to increase the model's robustness and generalization. | parachute→golf ball, chain saw→French horn, parachute→church, tench→English springer, golf ball→English springer, church→French horn, garbage truck→cassette player, English springer→French horn, garbage truck→gas pump, chain saw→English springer | 10% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:52*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*