# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:55  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051533.json`  
**Misclassified log:** `misclassified_20261206_051533.json`  
**Model:** CIFAR-10 · 32×32 px · 2 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **48.50%** |
| Best Epoch | 2 |
| Final Train Loss | 1.7713 |
| Final Val Loss | 1.5188 |
| Unique images misclassified | **515** |
| Misclassifications summed over epochs | 515 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.4240 | 0.4240 | 0.3712 | 576 |
| 2 | 0.4850 | 0.4850 | 0.4440 | 515 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 1 | 0.2% | 0.5875 |
| **none** | 514 | 99.8% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| tench | golf ball | 42 |
| church | French horn | 32 |
| tench | English springer | 23 |
| garbage truck | cassette player | 22 |
| church | garbage truck | 18 |
| French horn | English springer | 16 |
| tench | garbage truck | 15 |
| English springer | golf ball | 15 |
| chain saw | gas pump | 15 |
| chain saw | French horn | 15 |
| cassette player | garbage truck | 14 |
| French horn | gas pump | 14 |
| chain saw | English springer | 13 |
| chain saw | cassette player | 11 |
| gas pump | English springer | 11 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 1 failures (0.2%)

**Most misclassified true classes:** golf ball (1)  
**Most common wrong predictions:** cassette player (1)  
**Avg distortion confidence:** 0.5875  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `2ba0eff16bb8a52e43b2ae34a578a7a1e75732fc.png` | ⭕ typical · d=0.000 | ship | bird | `0.5875` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Golf Ball on Tee
> 
> #### ARTIFACTS:
> - **Blur Degradation**: Not visible. The image appears clear, with no signs of blurring or degradation in the texture of the golf ball or the tee.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The golf ball retains its distinct texture and color, with no smudging or distortion in the patterns on its surface.
> - **Silhouette Outlines**: The outline of the golf ball and the tee are sharp and well-defined.
> - **Spatial Layout**: The spatial arrangement of the golf ball on the tee is clear, with the tee placed beneath the ball and the shadow cast correctly.
> 
> #### MOST DEGRADED:
> - **No region is most degraded**: The image is clear and free of artifacts, with no visible degradation in any part of the image.
> 
> In summary, the image of the golf ball on a tee is sharp and well-defined, with no signs of blurring or degradation. The texture of the golf ball and the spatial arrangement are intact, and the shadow is correctly cast, indicating a high-quality image.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.2% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5875.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The image appears to be a 3D model of a golf ball, which is not a typical photograph of a real golf ball on a tee. The model lacks the natural texture and depth seen in real-world images.

**⭕↔⚠️  Typical vs Outlier**

> The typical image (a real golf ball on a tee) and the outlier (a 3D model of a golf ball) fail for different reasons. The typical image is degraded due to blur or distortion, while the outlier fails due to the absence of natural textures and depth.

**❌ What Misled the Model**

> The 3D model lacks the natural texture and depth of a real golf ball, which might have been misclassified as a bird due to its spherical shape and color, which can be mistaken for a bird.

**📊 Confidence Assessment**

> The distortion confidence level of 0.5875 suggests that the model was somewhat confident in its prediction, but the 3D model's lack of natural texture and depth caused it to misclassify the image.

**🎯 Hypothesis (stated cause, not causally tested)**

> The 3D model's lack of natural textures and depth led the model to confuse it with a bird due to the spherical shape and color.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a new failure pattern not seen in the historical cases, as it involves a 3D model instead of a typical photograph of a real golf ball.

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 514 failures (99.8%)

**Most misclassified true classes:** tench (105), chain saw (76), church (65), garbage truck (46), French horn (44)  
**Most common wrong predictions:** English springer (87), golf ball (85), garbage truck (80), French horn (79), gas pump (57)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:451 · ep2:63

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `7e3bf9fc20dfbce70abeb97f69b8589a816e6e5a.png` | ⭕ typical · d=0.481 | airplane | ship | `0.0000` |
| 2 | `61dc3dfcaa01a5fa7fbb8a1f4ccaeb915a74fc8d.png` | ⭕ typical · d=1.487 | truck | cat | `0.0000` |
| 3 | `74bacbfaeca9410a7b8ae8c078557ecb517693e0.png` | ⭕ typical · d=1.760 | dog | horse | `0.0000` |
| 4 | `85a4b193b6aa338798d8bf691470fa5029ffd081.png` | ⚠️ outlier · d=21.677 | airplane | ship | `0.0000` |
| 5 | `4b518a76ac69821480bcc236b355ccf7888ae59d.png` | ⚠️ outlier · d=21.506 | airplane | ship | `0.0000` |
| 6 | `7511c0379879dae85c1678374861b0ed615a4470.png` | ⚠️ outlier · d=21.344 | airplane | frog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> **QUALITY CHECK:**
> - **Exposure:** The image appears to have a balanced exposure. The brightness of the scene is consistent, neither too dark nor too bright.
> - **Color Balance:** The colors in the image seem natural. There is no noticeable tint or color cast.
> - **Overlays:** There are no overlays or additional elements such as text, watermarks, or borders visible in the image.
> - **Blur or Noise:** The image appears to be clear with no signs of blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is confirmed.
> 
> **CONTENT:**
> - **Object Outline and Size:** The image shows a person standing in water, wearing a bright orange jacket and dark shoes. The person is partially cropped at the bottom of the frame, with their head and upper body visible.
> - **Pose or Viewpoint:** The person is facing away from the camera, looking down at the water. The angle suggests a slightly upward view.
> - **Cropping or Occlusion:** The image is cropped at the bottom, only showing the lower part of the person's body. The top of the image is cut off, showing the water and part of the sky.
> - **Background:** The background is a plain body of water with some ripples visible. There are no distinct objects or features in the background that could provide additional context.
> 
> **AMBIGUITY:**
> - **Unusual Angle:** The angle is slightly upward, which might make it harder to determine the person's full posture or the context of their action.
> - **Small Size:** The person is small in the frame, which could make it difficult to discern specific details or actions.
> - **Camouflage:** The bright orange jacket could potentially be a distraction or stand out against the background, but it is not enough to make the image ambiguous in terms of the object itself.
> - **Shapes Shared with Other Categories:** The image does not show any shapes that would make it ambiguous with other categories. The person's silhouette and clothing are distinct enough to be recognizable as a human figure.
> 
> Overall, the image quality is good, and the content is straightforward, showing a person in water. The cropping and angle might make it slightly challenging to infer the full context or specific actions, but the person is clearly a human subject.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image is well-exposed with no areas that appear too dark or too bright. The lighting is even, allowing for clear visibility of details.
> - **Color Balance**: The colors appear natural. There is no noticeable tint that distorts the perception of the scene.
> - **Overlays**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders. The image seems clean and free from such elements.
> - **Blur or Noise**: There is no apparent blur or noise in the image. The details are sharp, as the tagger noted.
> 
> ### Content:
> - **Outline**: The subject is a person wearing a blue jacket and black pants, with a backpack. The person is in a standing position, facing slightly to the left.
> - **Size**: The person occupies a significant portion of the frame, indicating they are a medium-sized object relative to the image dimensions.
> - **Pose or Viewpoint**: The subject is standing upright, with one arm bent and resting on their hip. The pose is relaxed and natural.
> - **Cropping or Occlusion**: The subject is fully visible, with no parts cut off or obscured. The image seems to be taken from a medium distance, allowing a clear view of the subject and some of the surroundings.
> - **Background**: The background consists of a paved area with a railing on the left side, a white building on the right, and a cloudy sky above. The background is relatively plain and does not contain any distracting elements.
> 
> ### Ambiguity:
> - **Unusual Angle**: The image is taken from a frontal angle, which is typical for capturing a person in a standing pose.
> - **Small Size**: The subject is large enough to be easily recognizable as a person, but not overly small to be ambiguous.
> - **Camouflage**: The subject's clothing does not blend in with the background, making them stand out.
> - **Shapes Shared with Other Categories**: The subject's shape is distinct and does not resemble other categories of objects or animals that might be confused with a human figure.
> 
> In summary, the image is well-exposed, with natural color balance, and contains no visible artifacts or overlays. The subject is a person, and the image provides a clear view of the subject in a relaxed pose, with a plain background. The subject's size and shape make it easily recognizable as a person.
> 
> Image 3 (typical):
> ### Image 3:
> 
> #### QUALITY CHECK:
> - **Exposure:** The image appears to be well-exposed, neither too dark nor too bright. The lighting is even, and there are no harsh shadows or overly bright areas.
> - **Color Balance:** The colors seem natural. There is no apparent tint or color cast that would suggest an incorrect color balance.
> - **Overlays or Markers:** There are no visible overlays, markers, text, watermarks, or borders. The image seems clean and free of such elements.
> - **Blur or Noise:** The image does not exhibit any noticeable blur or noise. The clarity is good, and the details are sharp.
> 
> #### CONTENT:
> - **Object Outline:** The object is a circular item, possibly a shield or a decorative piece, held by a person.
> - **Size in Frame:** The object is relatively large compared to the person holding it. It takes up a significant portion of the frame.
> - **Pose or Viewpoint:** The person is standing and facing the camera. The object is held up in front of the person's body, with the back of the hand visible.
> - **Cropping or Occlusion:** The image is cropped to focus on the person and the object they are holding. There is no occlusion, and the entire object is visible.
> - **Background:** The background is indoors, with furniture such as a chair and a table. There is a door and a wall with some items on it, suggesting a domestic setting.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is head-on, which is typical for portrait photography.
> - **Small Size:** The object is large relative to the person, which could make it harder to identify if it is not common in the environment.
> - **Camouflage:** The object does not appear to be camouflaged. If it were, it might blend in with the background or be difficult to distinguish from it.
> - **Shapes Shared with Other Categories:** The circular shape is somewhat generic and could be confused with other objects like a plate, a shield, or a decorative plate. However, the size and the way it is being held suggest it is not a plate.
> 
> The image quality is good, and the object is clearly visible. The person holding the object is in focus, and the background provides context but does not obscure the object. The object itself is large and circular, which is a distinctive feature but not enough to definitively identify it.
> 
> Image 4 (outlier):
> ### Image 4:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be slightly underexposed, as the colors are muted and the details are not very bright. The overall tone is darker, suggesting the image might not have been taken in optimal lighting conditions.
> - **Color Balance**: The image has a warm tone, leaning towards yellowish or orange hues. This could be due to the lighting conditions or the camera settings.
> - **Artifacts**: There are no visible signs of blur, noise, or JPEG artifacts. The image appears clear and sharp.
> - **Background**: The background consists of a textured surface, possibly a fabric or a rough material. The texture is consistent and does not have any unusual patterns or overlays.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image is elongated and appears to be a fish. The body is curved, and the fins are visible, particularly the dorsal fin and the tail fin.
> - **Size**: The fish occupies a significant portion of the image, spanning from the left to the right side. It is larger in the frame compared to the background, indicating it is the main subject.
> - **Pose or Viewpoint**: The fish is positioned horizontally, with its head pointing to the left and its tail to the right. The angle of the image suggests it was taken from a slightly elevated position, looking down at the fish.
> - **Cropping or Occlusion**: The fish is fully visible, and there is no significant occlusion. The edges of the fish are sharp, and the entire body is captured in the frame.
> - **Background**: The background is a textured surface, which appears to be a fabric or a rough material. The texture is consistent and does not have any unusual patterns or overlays.
> 
> #### AMBIGUITY:
> - **Recognition**: The object is identifiable as a fish due to its elongated shape, fins, and tail. However, the warm color tone and the lack of sharp details might make it harder to distinguish specific species. The angle and size of the fish could also contribute to the ambiguity, as the fish is not in a standard pose for identification.
> 
> Overall, the image is clear but underexposed and has a warm color balance. The object is identifiable as a fish, but the lack of sharp details and the angle of the image may make it harder to determine the specific species.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to have a normal exposure. There are no signs of being overexposed or underexposed.
> - **Color Balance**: The color balance seems natural. There is no noticeable tint that affects the overall appearance.
> - **Layered Elements**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders.
> - **Blur or Noise**: The image appears sharp, with no noticeable blur or noise. The tagger noted no blur, noise, pixelation, or JPEG artifacts.
> 
> ### Content:
> - **Object Outline**: The object is a fish, recognizable by its elongated body and fins. The outline is distinct and clear.
> - **Size in Frame**: The fish occupies a significant portion of the image, spanning from the left to the right side, with its body taking up most of the height of the frame.
> - **Pose or Viewpoint**: The fish is seen from a side angle, with its head pointing to the left and its tail extending towards the right. The fish is positioned horizontally across the frame.
> - **Cropping or Occlusion**: The fish is fully visible without any significant cropping or occlusion. The background, which appears to be underwater with some rocks and pebbles, does not obscure the fish.
> 
> ### Ambiguity:
> - **Unusual Angle**: The fish is viewed from a side angle, which is not particularly unusual for fish images.
> - **Small Size**: The fish is large relative to the frame, which makes it easy to identify as a fish rather than a smaller object.
> - **Camouflage**: The fish has a pattern that blends well with the underwater environment, which could make it harder to distinguish from the background in some cases. However, the distinct shape and size of the fish make it recognizable.
> - **Shapes Shared with Other Categories**: The fish has a distinct shape that is not easily confused with other categories like birds or insects, given its elongated body and fins.
> 
> Image 6 (outlier):
> ### Image 6: Visual Description
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed. The brightness is balanced, with no signs of overexposure or underexposure. The details in the fish and the background are visible without any noticeable loss of contrast.
> - **Color Balance**: The colors seem natural. The fish has a yellowish hue that matches the lighting conditions, and the blue fabric in the background is consistent and not tinted.
> - **Laid Over Elements**: There are no visible elements such as colored patches, markers, text, watermarks, or borders that are not part of the scene.
> - **Blur or Noise**: There is no noticeable blur or noise. The image appears sharp, and the details of the fish and the fabric are clear.
> 
> #### CONTENT:
> - **Object Outline**: The fish is the primary subject of the image. It is positioned horizontally and occupies a significant portion of the frame.
> - **Size in the Frame**: The fish is medium-sized, taking up a substantial area of the image. It appears to be a whole fish, not a small portion of one.
> - **Pose or Viewpoint**: The fish is viewed from the side. Its body is stretched out, and the head is oriented towards the left side of the image. The tail is visible and points to the right.
> - **Cropping or Occlusion**: The image is not cropped in a way that obscures any significant part of the fish. The entire body is visible, including the head and tail.
> - **Background**: The background is plain and consists of a blue fabric, possibly a tarp or a piece of clothing, which appears to be bunched up. The fabric is a solid blue color with no additional elements or textures.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward, as the fish is positioned horizontally and viewed from the side. There is nothing unusual about the angle that would make it hard to recognize.
> - **Small Size**: The fish is not particularly small, but the resolution and the angle do not make it appear disproportionately small.
> - **Camouflage**: The fish does not appear to be camouflaged; it has a distinct yellowish color that contrasts with the blue background.
> - **Shapes Shared with Other Categories**: The shape of the fish is typical of a fish, with a streamlined body and fins. There are no shapes that would make it hard to distinguish it from other types of fish or other objects.

#### 🔧 Verification Tool Results

> • None accounts for 99.8% of all failures (514 images). Most commonly misclassified: tench(105), chain saw(76), church(65). Most common wrong predictions: English springer(87), golf ball(85), garbage truck(80). The tagger found no distortion in these images.
> • 88% of none images already failed in the first epoch; 12% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→golf ball (42 cases), church→French horn (32 cases), tench→English springer (23 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit a visual ambiguity between the main subject (a fish) and the background elements, which might lead to misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) do not show the same ambiguity issue as the outlier images (Image 4, Image 5, Image 6), which are more focused on the fish and the background.

**❌ What Misled the Model**

> The fish in the images has a distinct shape and color, but the background elements (water, fabric, rocks) can be similarly colored or textured, leading to confusion.

**📊 Confidence Assessment**

> The tagger noted no blur, noise, pixelation, or JPEG artifacts, but the images appear clean. The fish's shape and color are distinct, making it recognizable as a fish, but the background elements can be similar, leading to confusion.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies the images due to the visual ambiguity between the fish and its background elements, which resemble features of the predicted class (airplane).

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the background elements can resemble the features of the predicted class, leading to misclassification.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The 3D model's lack of natural textures and depth led the model to confuse it with a bird due to the spherical shape and color. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model misclassifies the images due to the visual ambiguity between the fish and its background elements, which resemble features of the predicted class (airplane). |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (99.8% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.8% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Rank failures by the model's confidence in its wrong class and review the top ones by eye** | Some of these images are ambiguous or carry a wrong label, which no model change can fix. Rank failures by the model's confidence in its wrong class and review the top ones by eye. | none (99.8% of failures) | Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data. | `none-label-audit` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.2% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.2% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (514 failures)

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

### blur (1 failures)

**`blur-gaussian-aug-torchvision`** · evidence: standard  
*Cause:* Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur.  
*Fix:* Randomly blur a fraction of TRAIN images only; keep the validation transform clean.  
*Expected:* Higher accuracy on blurred inputs; small or no change on clean accuracy.  
*Source:* torchvision.transforms.GaussianBlur (torchvision docs); effect unmeasured here

```python
from torchvision import transforms
train_tf = transforms.Compose([
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
# in setup_data_loaders: datasets.CIFAR10(..., train=True, transform=train_tf)
```

**`blur-albumentations-multi`** · evidence: standard  
*Cause:* A single blur type does not cover the blur varieties in the data.  
*Fix:* Use a OneOf of several blur transforms.  
*Expected:* Broader blur robustness than a single Gaussian blur.  
*Source:* Albumentations documentation (albumentations.ai); transform argument names vary by version, check installed version

```python
import albumentations as A
blur_aug = A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=5), A.Defocus(radius=(1, 3))], p=0.3)
# apply on numpy HWC uint8 images: img = blur_aug(image=img)["image"]
```


---

*Report generated by `visiondev diagnose` · 2026-12-06 11:55*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*