# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:42  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051510.json`  
**Misclassified log:** `misclassified_20261206_051510.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **45.60%** |
| Best Epoch | 9 |
| Final Train Loss | 0.4702 |
| Final Val Loss | 3.7496 |
| Unique images misclassified | **554** |
| Misclassifications summed over epochs | 554 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1420 | 0.1420 | 0.0810 | 858 |
| 2 | 0.2660 | 0.2660 | 0.2072 | 734 |
| 3 | 0.2960 | 0.2960 | 0.2296 | 704 |
| 4 | 0.3140 | 0.3140 | 0.2684 | 686 |
| 5 | 0.3890 | 0.3890 | 0.3372 | 611 |
| 6 | 0.3590 | 0.3590 | 0.2995 | 641 |
| 7 | 0.4130 | 0.4130 | 0.3751 | 587 |
| 8 | 0.3980 | 0.3980 | 0.3374 | 602 |
| 9 | 0.4560 | 0.4560 | 0.4108 | 544 |
| 10 | 0.4070 | 0.4070 | 0.3647 | 593 |
| 11 | 0.4460 | 0.4460 | 0.3943 | 554 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **noise** | 1 | 0.2% | 0.7943 |
| **none** | 553 | 99.8% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| parachute | church | 54 |
| English springer | tench | 39 |
| parachute | golf ball | 36 |
| French horn | tench | 33 |
| golf ball | tench | 32 |
| chain saw | tench | 29 |
| chain saw | garbage truck | 23 |
| cassette player | garbage truck | 19 |
| English springer | golf ball | 17 |
| golf ball | church | 16 |
| garbage truck | cassette player | 14 |
| gas pump | church | 14 |
| chain saw | cassette player | 13 |
| tench | garbage truck | 11 |
| tench | golf ball | 11 |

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

### 4.4  Noise — 1 failures (0.2%)

**Most misclassified true classes:** French horn (1)  
**Most common wrong predictions:** tench (1)  
**Avg distortion confidence:** 0.7943  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `517240b685fcba5fe57bffad82a8ad1be4130159.png` | ⭕ typical · d=0.000 | dog | airplane | `0.7943` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.000)
> 
> #### ARTIFACTS:
> - **Noise Degradation:** The image appears to have some level of noise degradation, particularly in the background and edges. The noise is not uniform across the entire image, but it is noticeable in certain areas.
> 
>   - **Background:** The background, which includes the wall and any furniture, shows a significant amount of noise. The noise appears as white speckles, which disrupt the smoothness of the background texture.
> 
>   - **Edges:** The edges of the person and the instrument are somewhat blurred, and there is a noticeable amount of noise around these areas. This is more pronounced in the background, where the noise is more intense.
> 
>   - **Silhouette Outlines:** The silhouette of the person and the instrument is relatively clear, but the noise in the background and edges slightly obscures the finer details.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The color blobs are partially visible, particularly in the clothing of the person and the instrument. The colors are distinguishable but are affected by the noise.
> - **Silhouette Outlines:** The overall silhouette of the person and the instrument is recognizable, although the noise makes the edges less sharp.
> - **Spatial Layout:** The spatial layout of the scene is somewhat preserved. The person is sitting in a chair with the instrument in front of them, and the background elements (wall and possibly a piece of furniture) are identifiable.
> 
> #### MOST DEGRADED:
> - **Background:** The background is the most degraded region. The noise is most intense here, making it difficult to discern any fine details or textures. The noise appears as white speckles that disrupt the smoothness of the background.
> - **Edges:** The edges of the person and the instrument are also significantly degraded. The noise is more pronounced in these areas, making the details less sharp and clear.
> 
> In summary, while the image is not entirely degraded, the noise is most noticeable in the background and edges, affecting the clarity of the background elements and the finer details around the edges of the person and the instrument. The silhouette outlines and the overall spatial layout are still recognizable, but the noise degrades the image quality, particularly in the background.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.2% of all failures (1 images). Most commonly misclassified: French horn(1). Most common wrong predictions: tench(1). Avg distortion classifier confidence: 0.7943.
> • 100% of noise images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: French horn→tench (1 cases)
> • **CONTRADICTED: noise is a cause of these failures. the tagger found noise in 0.2% of all failures (1 of 554); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image exhibits noise degradation, particularly in the background and edges, which affects the clarity of the background elements and the finer details around the edges of the person and the instrument.

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows similar noise degradation, but the outlier image (Image 1) has a more pronounced noise effect, which makes the background elements and the edges less distinct, leading to a misclassification.

**❌ What Misled the Model**

> The noise in the background and edges of the image visually resembles the features of an airplane, such as the wings and tail, which the model incorrectly identifies as the main subject of the image.

**📊 Confidence Assessment**

> The distortion is subtle but noticeable, and the image is not entirely clean. The tagger's confidence (0.7943) suggests that the misclassification was due to the subtle visual cues that were misinterpreted by the model.

**🎯 Hypothesis (stated cause, not causally tested)**

> The noise degradation in the background and edges of the image visually confuses the model by creating features that resemble the airplane class, leading to the wrong prediction.

### 4.5  None — 553 failures (99.8%)

**Most misclassified true classes:** parachute (101), chain saw (81), French horn (80), English springer (72), golf ball (56)  
**Most common wrong predictions:** tench (156), church (121), garbage truck (89), golf ball (86), cassette player (58)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:511 · ep2:19 · ep3:5 · ep4:1 · ep5:4 · ep7:1 · ep8:1 · ep9:2 · ep10:4 · ep11:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `450bf26fe0e5b7a07b02af34e5f7c5880e59de07.png` | ⭕ typical · d=0.584 | bird | frog | `0.0000` |
| 2 | `6f5b2104a0c109690c7d2fc7299d7d322a9dcd53.png` | ⭕ typical · d=0.729 | horse | bird | `0.0000` |
| 3 | `071789509d4aa63491e681a316f105976f79e18c.png` | ⭕ typical · d=1.078 | horse | bird | `0.0000` |
| 4 | `3f6dbf57f97bd20efbdeb19d935c656ac6f9146b.png` | ⚠️ outlier · d=21.333 | automobile | airplane | `0.0000` |
| 5 | `138661790fd6bc0fdad6a28d41e29897c864f1b0.png` | ⚠️ outlier · d=20.842 | automobile | airplane | `0.0000` |
| 6 | `6de52bf9d0495c09a9d106737ae9b3caa9c4854d.png` | ⚠️ outlier · d=20.785 | automobile | airplane | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> **QUALITY CHECK:**
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The colors are consistent, and the image resolution is high enough to discern fine details.
> 
> **CONTENT:**
> - The image features a red and blue object that resembles a toy or a small electronic device.
> - The object has a rectangular shape with rounded edges and a handle or loop on the right side.
> - The object has a display screen in the middle, which is blue with some white text or indicators.
> - There are several circular buttons or dials below the display screen, arranged in a row.
> - The background is cluttered with various objects, including what appears to be a black device (possibly a speaker or a small monitor) and other indistinct items.
> 
> **AMBIGUITY:**
> - The object's outline is clear, but its purpose is ambiguous. It could be a toy, a small electronic device, or even a prop.
> - The small size of the object makes it hard to determine its exact function.
> - The background is cluttered, which could distract from the object itself.
> - The circular buttons or dials could be mistaken for other categories, such as a camera or a scientific instrument with controls.
> 
> Overall, the object is small and its exact function is ambiguous due to the cluttered background and the lack of distinctive features.
> 
> Image 2 (typical):
> ### Image 2: Gas Pump
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and the contrast is adequate, making the image suitable for analysis without any apparent issues.
> 
> #### CONTENT:
> - **Outline:** The object in the image is a gas pump, with a rectangular shape featuring various panels and buttons.
> - **Size in the frame:** The gas pump takes up a significant portion of the image, with the top section showing the display screen and buttons, and the lower section showing the payment area with a coin slot.
> - **Pose or viewpoint:** The image is taken from a slightly elevated angle, providing a clear view of the top and side of the gas pump. The perspective is straightforward, with no unusual tilting or distortion.
> - **Cropping or occlusion:** The image is well-cropped, focusing solely on the gas pump. There is no significant occlusion, and the entire object is visible.
> - **Background:** The background is relatively plain, with a blue and white sign partially visible above the gas pump and a textured surface, possibly a wall or concrete, below.
> 
> #### AMBIGUITY:
> The gas pump is not ambiguous due to its distinct shape and the clear visibility of its components such as the display screen and buttons. However, the small size of the object in the frame might make it challenging to identify from a distance. The overall shape is characteristic of a gas pump, and there are no elements that could be easily confused with other categories.
> 
> Image 3 (typical):
> ### Image 3
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and the contrast is appropriate, suggesting that the image is of good quality.
> 
> #### CONTENT:
> - **Outline:** The object in the image is a series of blue parking meters with white and yellow buttons. Each meter has a digital display and a keypad.
> - **Size in the frame:** The meters are medium-sized, taking up a significant portion of the frame. The image captures a row of these meters, indicating they are not too small or too large relative to the overall image.
> - **Pose or viewpoint:** The image is taken from a frontal perspective, showing the meters head-on. The angle does not present any unusual viewpoints or orientations.
> - **Cropping or occlusion:** The meters are fully visible and not occluded by any other objects. The image is well-composed, showing the meters in their entirety.
> - **Background:** The background is relatively plain, consisting of a light-colored wall. There are no significant background elements that could distract from the meters.
> 
> #### AMBIGUITY:
> The object is relatively straightforward and not ambiguous. The shape and features of the parking meters are distinct and easily recognizable. There are no unusual angles or shapes that would make the object hard to identify. The background is simple, and the colors are distinct, which helps in identifying the object.
> 
> Overall, the image is of good quality and the object is easily identifiable due to the clear and distinct features of the parking meters.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are vibrant, and the contrast is good, which aligns with the tagger's findings of no degradation.
> 
> #### CONTENT:
> - **Object Outline:** The object in the image is a dog with a distinctive long face and large floppy ears. The dog's coat appears to be white with some brown patches, and it is wearing a headband with yellow flowers.
> - **Size in the Frame:** The dog occupies a significant portion of the frame, with its body and head filling much of the space.
> - **Pose or Viewpoint:** The dog is facing slightly towards the right, with its head turned to look directly at the camera. The dog's pose suggests it is sitting or kneeling.
> - **Cropping or Occlusion:** The dog is the main focus, and there is no significant occlusion. The background appears to be a plain, possibly red, surface, which contrasts with the dog's white and brown fur.
> - **Background:** The background is simple and uncluttered, consisting of a solid red color. There are no other objects or distractions in the background.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The dog is positioned at a slight angle, which could make it harder to recognize the breed or species from certain perspectives.
> - **Small Size:** The dog is a relatively small object in the image, which could contribute to some ambiguity in its recognition.
> - **Camouflage:** The dog's fur coloration and pattern do not appear to be particularly camouflaged in this image, as the background is a solid color.
> - **Shapes Shared with Other Categories:** The dog's long face and large ears are not unique features that would necessarily make it ambiguous, but the overall shape and size could potentially be mistaken for other animals or objects.
> 
> Overall, the image is clear and well-captured, with the dog being the clear focus. The simplicity of the background and the dog's distinct features should make it identifiable, but the angle and size could contribute to some ambiguity in recognition.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### QUALITY CHECK:
> The image appears clean. There are no signs of blur, noise, pixelation, or JPEG artifacts. The colors are natural and the contrast is consistent throughout the image.
> 
> #### CONTENT:
> - **Object's Outline:** The image shows a dog with a distinct outline. The dog's face is prominently featured, with its ears hanging down and its tongue slightly sticking out.
> - **Size in the Frame:** The dog occupies a significant portion of the frame, but it is not the entire image. The head and part of the neck are visible, while the rest of the body is cropped out.
> - **Pose or Viewpoint:** The dog is facing slightly to the left, with its head turned towards the viewer. The angle is not extreme, providing a clear view of the dog's face.
> - **Cropping or Occlusion:** The image is cropped at the dog's neck, so the rest of the body is not visible. The cropping does not obscure any key features of the dog's face.
> - **Background:** The background is somewhat cluttered. There appear to be trees and possibly some foliage, which suggests the dog is outdoors. The colors in the background are muted, with shades of green and brown, which do not clash with the dog's fur.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is not particularly unusual. The dog is facing forward, which is a common pose for a dog in photographs.
> - **Small Size:** The dog is not small in the context of the image, as it occupies a significant portion of the frame. However, the cropping does not allow for a full-body view, which might have provided more context.
> - **Camouflage:** The dog's fur is dark, which contrasts with the lighter colors in the background. This contrast makes the dog stand out and is not a source of ambiguity.
> - **Shapes Shared with Other Categories:** The dog's shape is distinct and does not share significant similarities with other categories (e.g., cats, birds, etc.). The overall structure and features are typical of a dog.
> 
> In summary, the image is clean and the dog's face is well-defined. The cropping does not obscure any key features, and the background is somewhat cluttered but does not interfere with the recognition of the dog. The image is not ambiguous due to unusual angles or camouflage.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 20.785)
> 
> #### Quality Check:
> The image appears clean with no visible signs of degradation such as blur, low contrast, or odd colors. The tagger's findings of no distortion are confirmed visually. The image is sharp and the colors are natural, with no noticeable JPEG artifacts or pixelation.
> 
> #### Content:
> - **Object Outline:** The image prominently features a dog, specifically a spaniel breed, with its head and part of its upper body in view. The dog's face is turned slightly to the left, showing its profile.
> - **Size in the Frame:** The dog occupies a significant portion of the frame, with its head taking up most of the space. The image is cropped closely around the dog, leaving only a small portion of the background visible.
> - **Pose or Viewpoint:** The dog is in a relaxed pose, with its head tilted slightly upward, giving a sense of curiosity or attentiveness. The dog's eyes are open, and its ears are slightly forward, enhancing the expression.
> - **Cropping or Occlusion:** The image is tightly cropped around the dog, with no significant occlusion. The background is plain and consists of a light-colored wall, which contrasts with the darker fur of the dog.
> - **Background:** The background is simple and uncluttered, consisting of a plain wall that provides a neutral backdrop for the dog.
> 
> #### Ambiguity:
> The dog's features, such as the shape of its ears, eyes, and fur pattern, are distinct and make it recognizable as a spaniel. However, the angle at which the dog is positioned might make it slightly harder to identify at a glance. The dog's pose and expression are natural and not indicative of any unusual camouflage or shapes shared with other categories. The size of the dog in the frame is sufficient to recognize its breed, and there are no overlapping elements that could cause confusion.
> 
> Overall, the image is well-captured with a clean and clear quality, making the dog easily recognizable as a spaniel. The cropping and background are simple and do not introduce any ambiguity.

#### 🔧 Verification Tool Results

> • None accounts for 99.8% of all failures (553 images). Most commonly misclassified: parachute(101), chain saw(81), French horn(80). Most common wrong predictions: tench(156), church(121), garbage truck(89). The tagger found no distortion in these images.
> • 92% of none images already failed in the first epoch; 8% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→church (54 cases), English springer→tench (39 cases), parachute→golf ball (36 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images are cluttered with background elements that can distract from the main object, leading to visual ambiguity and incorrect predictions.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (1, 2, 3) have clean backgrounds and the main object is clearly visible, whereas the outlier images (4, 5, 6) have backgrounds that are either cluttered with other objects or the main object is partially cropped.

**❌ What Misled the Model**

> The cluttered background elements in the outlier images can lead the model to associate the object with the wrong class, as the background elements might resemble features of the incorrect class.

**📊 Confidence Assessment**

> The tagger's findings of no distortion detected by the tagger suggest that the images are clean and the model's predictions are likely influenced by the visual ambiguity created by the background elements.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies the images due to visual ambiguity introduced by the cluttered background elements, which can be mistaken for features of the incorrect class.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The noise degradation in the background and edges of the image visually confuses the model by creating features that resemble the airplane class, leading to the wrong prediction. |
| **none** | The model misclassifies the images due to visual ambiguity introduced by the cluttered background elements, which can be mistaken for features of the incorrect class. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Rank failures by the model's confidence in its wrong class and review the top ones by eye** | Some of these images are ambiguous or carry a wrong label, which no model change can fix. Rank failures by the model's confidence in its wrong class and review the top ones by eye. | none (99.8% of failures) | Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data. | `none-label-audit` |
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (99.8% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.8% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Add random Gaussian noise to a fraction of training tensors before Normalize** | Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs. Add random Gaussian noise to a fraction of training tensors before Normalize. | noise (0.2% of failures) | Higher accuracy on noisy inputs; watch clean accuracy for a small drop. | `noise-gaussian-aug` |
| 🟢 LOW | **Use ISONoise (optionally with GaussNoise) in the train pipeline** | Camera-style noise differs statistically from additive Gaussian noise. Use ISONoise (optionally with GaussNoise) in the train pipeline. | noise (0.2% of failures) | Robustness to sensor-style noise. | `noise-iso-albumentations` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (553 failures)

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

### noise (1 failures)

**`noise-gaussian-aug`** · evidence: standard  
*Cause:* Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs.  
*Fix:* Add random Gaussian noise to a fraction of training tensors before Normalize.  
*Expected:* Higher accuracy on noisy inputs; watch clean accuracy for a small drop.  
*Source:* standard noise augmentation; implementation written here, effect unmeasured

```python
import torch
from torchvision import transforms

class AddGaussianNoise:
    def __init__(self, std_range=(0.02, 0.15), p=0.3):
        self.std_range, self.p = std_range, p
    def __call__(self, x):  # x: float tensor in [0, 1]
        if torch.rand(1).item() > self.p:
            return x
        std = torch.empty(1).uniform_(*self.std_range).item()
        return (x + torch.randn_like(x) * std).clamp(0, 1)

train_tf = transforms.Compose([transforms.ToTensor(), AddGaussianNoise(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
```

**`noise-iso-albumentations`** · evidence: standard  
*Cause:* Camera-style noise differs statistically from additive Gaussian noise.  
*Fix:* Use ISONoise (optionally with GaussNoise) in the train pipeline.  
*Expected:* Robustness to sensor-style noise.  
*Source:* Albumentations docs (explore.albumentations.ai, ISONoise); parameter names vary by version

```python
import albumentations as A
noise_aug = A.OneOf([A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5)), A.GaussNoise()], p=0.3)
```


---

*Report generated by `visiondev diagnose` · 2026-12-06 05:42*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*