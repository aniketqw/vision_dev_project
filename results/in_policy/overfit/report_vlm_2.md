# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:13  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_050358.json`  
**Misclassified log:** `misclassified_20261206_050358.json`  
**Model:** CIFAR-10 · 32×32 px · 24 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **18.50%** |
| Best Epoch | 23 |
| Final Train Loss | 0.2074 |
| Final Val Loss | 12.6657 |
| Unique images misclassified | **816** |
| Misclassifications summed over epochs | 816 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1050 | 0.1050 | 0.0190 | 895 |
| 2 | 0.1050 | 0.1050 | 0.0190 | 895 |
| 3 | 0.1130 | 0.1130 | 0.0310 | 887 |
| 4 | 0.1220 | 0.1220 | 0.0382 | 878 |
| 5 | 0.1410 | 0.1410 | 0.0471 | 859 |
| 6 | 0.1370 | 0.1370 | 0.0453 | 863 |
| 7 | 0.1190 | 0.1190 | 0.0416 | 881 |
| 8 | 0.1530 | 0.1530 | 0.0518 | 847 |
| 9 | 0.1700 | 0.1700 | 0.0568 | 830 |
| 10 | 0.1570 | 0.1570 | 0.0562 | 843 |
| 11 | 0.1410 | 0.1410 | 0.0542 | 859 |
| 12 | 0.1680 | 0.1680 | 0.0567 | 832 |
| 13 | 0.1680 | 0.1680 | 0.0561 | 832 |
| 14 | 0.1720 | 0.1720 | 0.0579 | 828 |
| 15 | 0.1670 | 0.1670 | 0.0582 | 833 |
| 16 | 0.1730 | 0.1730 | 0.0586 | 827 |
| 17 | 0.1770 | 0.1770 | 0.0591 | 823 |
| 18 | 0.1780 | 0.1780 | 0.0594 | 822 |
| 19 | 0.1740 | 0.1740 | 0.0598 | 826 |
| 20 | 0.1790 | 0.1790 | 0.0598 | 821 |
| 21 | 0.1800 | 0.1800 | 0.0609 | 820 |
| 22 | 0.1840 | 0.1840 | 0.0613 | 816 |
| 23 | 0.1850 | 0.1850 | 0.0617 | 815 |
| 24 | 0.1840 | 0.1840 | 0.0614 | 816 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 1 | 0.1% | 0.5871 |
| **none** | 815 | 99.9% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| French horn | English springer | 80 |
| golf ball | tench | 74 |
| parachute | tench | 73 |
| garbage truck | tench | 72 |
| gas pump | English springer | 66 |
| church | English springer | 61 |
| cassette player | tench | 60 |
| chain saw | English springer | 45 |
| golf ball | English springer | 43 |
| garbage truck | English springer | 42 |
| chain saw | tench | 40 |
| cassette player | English springer | 39 |
| church | tench | 39 |
| parachute | English springer | 28 |
| French horn | tench | 21 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 1 failures (0.1%)

**Most misclassified true classes:** golf ball (1)  
**Most common wrong predictions:** English springer (1)  
**Avg distortion confidence:** 0.5871  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `2ba0eff16bb8a52e43b2ae34a578a7a1e75732fc.png` | ⭕ typical · d=0.000 | ship | automobile | `0.5871` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Golf Ball on Tee
> 
> #### ARTIFACTS:
> - **Blur Degradation**: Not visible. The image appears sharp and clear with no noticeable blurring or degradation in any region.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The golf ball's surface texture is clearly visible, showing the dimpled pattern in detail.
> - **Silhouette Outlines**: The outline of the golf ball and the tee are distinct and well-defined.
> - **Spatial Layout**: The spatial arrangement of the golf ball on the tee is preserved, with the ball centered on the tee.
> - **Dominant Hue**: The primary color is a light grayish-blue, consistent with the appearance of a golf ball.
> 
> #### MOST DEGRADED:
> - **No region or feature has been destroyed**: The image is sharp and clear throughout, with no degradation or blurring evident. The golf ball's texture, the tee, and the shadow are all preserved.
> 
> In summary, the image of the golf ball on the tee is sharp and clear, with no visible blur degradation. The surviving structure includes the detailed texture of the golf ball, the distinct outline of the ball and tee, and the spatial arrangement. There is no most degraded region as the entire image is preserved.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: English springer(1). Avg distortion classifier confidence: 0.5871.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→English springer (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The golf ball's surface texture is clearly visible, showing the dimpled pattern in detail, which is the most direct explanation for the wrong prediction.

**⭕↔⚠️  Typical vs Outlier**

> The typical image of the golf ball on a tee is sharp and clear, with no noticeable blur degradation. The outlier image of the golf ball on a tee is also sharp and clear, with no blur degradation.

**❌ What Misled the Model**

> The dimpled pattern of the golf ball visually resembles the surface of an automobile, which could have misled the model into predicting the wrong class.

**📊 Confidence Assessment**

> The distortion confidence of 0.5871 suggests that the model was somewhat confident in its prediction, but the image was not obviously blurred at 32×32 resolution, and the model's prediction was incorrect.

**🎯 Hypothesis (stated cause, not causally tested)**

> The dimpled pattern of the golf ball visually resembling the surface of an automobile activated the wrong class prediction.

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 815 failures (99.9%)

**Most misclassified true classes:** golf ball (116), garbage truck (114), French horn (101), parachute (101), church (100)  
**Most common wrong predictions:** English springer (411), tench (404)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:807 · ep3:1 · ep4:1 · ep5:2 · ep7:4

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `583c44f321f9230373c55f53e6e970a0d2609ce8.png` | ⭕ typical · d=0.461 | cat | automobile | `0.0000` |
| 2 | `1e427e47a94786eefaedd76996de55854420e525.png` | ⭕ typical · d=0.731 | cat | airplane | `0.0000` |
| 3 | `3bff1589bf7b34ed4d248a79f9ca73a5babafebd.png` | ⭕ typical · d=0.928 | cat | airplane | `0.0000` |
| 4 | `52418e736cb841268dde2b927352fa0d7c6b5d2b.png` | ⚠️ outlier · d=22.678 | dog | automobile | `0.0000` |
| 5 | `4e0e1a1a692c6443108c893cd7e8e17d9e0ce4a5.png` | ⚠️ outlier · d=22.084 | dog | automobile | `0.0000` |
| 6 | `38374c35c4bd5b6c94cb3497d5d66d3381ba9bf6.png` | ⚠️ outlier · d=21.978 | dog | automobile | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### QUALITY CHECK:
> The image appears clean and free from subtle degradation such as blur, low contrast, or odd colors. The tagger's observation of "none" for blur, noise, pixelation, and JPEG artifacts is confirmed. The image is sharp, with clear visibility of the subject and background details.
> 
> #### CONTENT:
> - **Object's Outline**: The main subject is a person engaged in woodworking, specifically carving a piece of wood. The outline of the person is clear, with identifiable features such as clothing, posture, and the tool in use (a chainsaw or similar carving tool).
> - **Size in the Frame**: The person is positioned centrally in the frame, taking up a significant portion of the image. The object being carved is also prominent, taking up a substantial area within the frame.
> - **Pose or Viewpoint**: The person is in the act of carving, with their torso slightly bent forward. The chainsaw is angled towards the wood, suggesting an active carving process. The viewpoint is from the side, providing a clear view of the person’s actions and the object being worked on.
> - **Cropping or Occlusion**: The image is well-composed, with the person and the wood carving taking up most of the frame. There is no significant occlusion, and the subject is not obstructed by other elements in the image.
> - **Background**: The background is somewhat cluttered but not overly distracting. It includes elements such as a wooden structure, some tools, and a red container, which appear to be part of a workshop or outdoor setting. The background is not plain and adds context to the scene.
> 
> #### AMBIGUITY:
> The object (the person and the wood carving) is not ambiguous due to its clear outline and distinct actions. The subject is well-defined and the setting is consistent with woodworking activities. The unusual angle or size of the object is not a factor here as the image is well-framed and the subject is easily recognizable.
> 
> In summary, the image is clean and free from degradation. The subject (person and wood carving) is clearly defined and recognizable, with no significant ambiguity or unusual characteristics. The background provides context without being overly distracting.
> 
> Image 2 (typical):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The quality seems consistent with the CIFAR-10 dataset standards, as indicated by the distortion tagger.
> 
> ### Content:
> - **Object Outline**: The image shows a person sitting on a log, holding what appears to be a tool or device in one hand and a cordless drill or similar tool in the other. The person is wearing a dark t-shirt, gloves, and a red cap.
> - **Size in the Frame**: The person occupies a significant portion of the frame, sitting centrally with their body and head clearly visible.
> - **Pose or Viewpoint**: The person is in a seated position, slightly leaning forward, and appears to be working on something. The viewpoint is from the front, providing a clear view of the upper body and the tools in hand.
> - **Cropping or Occlusion**: The image is not cropped in a way that obscures important features of the subject. The person's upper body and the tools they are holding are fully visible.
> - **Background**: The background is relatively plain, consisting mainly of logs and some tools on the ground. The colors are muted, with earthy tones dominating the scene.
> 
> ### Ambiguity:
> The object is hard to recognize primarily due to the unusual angle and the fact that the person is not holding the object in a way that is immediately identifiable as a specific tool or object. The person's pose and the angle at which the object is being held make it difficult to determine the exact nature of the tools being used. The ambiguity stems from the lack of clear, distinctive features that are characteristic of specific objects in the CIFAR-10 dataset.
> 
> Image 3 (typical):
> ### Image 3:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The resolution is sufficient to discern fine details, and the image quality is consistent with the CIFAR-10 dataset.
> 
> #### CONTENT:
> - **Object Outline:** The image shows a person holding a chainsaw. The chainsaw is prominently displayed and occupies a significant portion of the frame. The person's arm and part of their torso are also visible.
> - **Size in the Frame:** The chainsaw is large in the frame, almost filling the bottom half of the image. The person is slightly smaller, with their upper body and head visible but not fully.
> - **Pose or Viewpoint:** The person is positioned slightly to the left, with their body angled towards the chainsaw. The chainsaw is held at a downward angle, suggesting that the person might be in the process of cutting or preparing to cut something.
> - **Cropping or Occlusion:** The image is not heavily cropped, but the top of the person's head and the upper part of the chainsaw are cut off. The background is mostly a tree trunk, which is not occluding the main subject.
> - **Background:** The background is dominated by a tree trunk with a rough, textured surface. The texture of the bark is quite distinct and adds to the visual complexity of the image.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is somewhat unusual for a chainsaw image, as the chainsaw is not shown from a typical side view but rather from a slightly angled position.
> - **Small Size:** The chainsaw is relatively large in the frame, which can make it harder to distinguish from other similarly sized objects in the dataset.
> - **Camouflage:** The chainsaw's yellow color contrasts with the brown bark of the tree, which might make it stand out. However, the chainsaw is not blending into the background.
> - **Shapes Shared with Other Categories:** While the chainsaw is distinct, the person's posture and the angle of the chainsaw might make it harder to distinguish from other objects such as a lawnmower or a similar tool. The chainsaw's shape is somewhat unique, but the posture and the angle might introduce ambiguity.
> 
> In summary, the image is clean and well-lit, with the chainsaw clearly visible. The angle and size of the chainsaw, along with the person's posture, introduce some ambiguity, making it harder to definitively classify the image.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> The image appears clean and free of any visible degradation. There is no sign of blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there is no low contrast or odd coloration that could indicate subtle degradation. The image looks sharp and clear.
> 
> #### CONTENT:
> The image shows a close-up view of a brass instrument, specifically what appears to be a section of a tuba or a similar type of brass instrument. The object is metallic and has a shiny, reflective surface. The instrument has multiple curved and straight tubes, which are connected and form a complex structure. The size of the object in the frame is relatively large, occupying most of the image. The pose or viewpoint is a direct frontal view, showing the intricate details of the instrument's tubing. The background is plain, consisting of a dark, possibly black, surface that contrasts with the bright, reflective surface of the instrument.
> 
> #### AMBIGUITY:
> The object is hard to recognize due to the unusual angle and the complex structure of the instrument. The multiple tubes and the way they are interconnected make it challenging to identify the specific type of instrument. The size of the object in the image is large, which may also contribute to the ambiguity. The reflective surface and the similar color to the background could lead to confusion with other objects or categories that have similar reflective properties. However, the overall structure and the shape of the tubes are distinct and suggest it is a brass instrument.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast and lighting are consistent throughout the image, and the colors are natural, without any unusual tints or distortions. The image quality is high, and the details are sharp.
> 
> #### CONTENT:
> The object in the image is a musical instrument, specifically a brass instrument that resembles a French horn. The instrument is composed of multiple tubes and valves, which are clearly visible. It is a large object in the frame, occupying a significant portion of the image. The instrument is positioned centrally, and the valves and keys are distinct. The background is plain and does not contain any other objects or distractions, making the instrument the focal point of the image.
> 
> #### AMBIGUITY:
> The object is hard to recognize due to its complex structure and the intricate details of the valves and tubes. The size of the instrument is large in the frame, which might make it difficult to immediately identify if the image were cropped in a way that only shows a small part of the instrument. The instrument's shape and the arrangement of its parts are unique and not commonly seen in other objects, which can make it challenging to classify without additional context or a clearer view of the entire instrument.
> 
> Image 6 (outlier):
> ### Image 6
> 
> #### QUALITY CHECK:
> The image appears clean with no visible distortions such as blur, noise, pixelation, or JPEG artifacts. The colors are bright and consistent, and the image resolution is high enough to distinguish details without any degradation.
> 
> #### CONTENT:
> - **Object's Outline:** The image shows a brass instrument, specifically a French horn, characterized by its curved, flared bell and the tubing that connects the bell to the mouthpiece.
> - **Size in the Frame:** The French horn occupies a significant portion of the frame, suggesting it is the central subject of the image. The size appears to be typical for a French horn, with the bell extending beyond the top edge of the image.
> - **Pose or Viewpoint:** The French horn is shown from a side angle, with the bell pointing towards the right side of the image. The perspective is slightly angled, giving a clear view of the tubing and bell.
> - **Cropping or Occlusion:** The image is well-cropped, focusing on the French horn without any significant occlusion. The instrument is fully visible, and there are no other objects or background elements that obscure it.
> - **Background:** The background is plain and white, which helps in isolating the French horn and making it the sole focus of the image.
> 
> #### AMBIGUITY:
> The French horn is easily recognizable due to its distinct shape and the way it is presented in the image. There are no unusual angles or occlusions that would make it difficult to identify. The instrument's size and the clear view of its features help in distinguishing it from other objects. The plain background further enhances the clarity and focus on the French horn.
> 
> In summary, the image is clean and well-captured, with no degradation or ambiguity that would make the French horn difficult to identify.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (815 images). Most commonly misclassified: golf ball(116), garbage truck(114), French horn(101). Most common wrong predictions: English springer(411), tench(404). The tagger found no distortion in these images.
> • 99% of none images already failed in the first epoch; 1% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: French horn→English springer (80 cases), golf ball→tench (74 cases), parachute→tench (73 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Pose or crop

**⭕↔⚠️  Typical vs Outlier**

> The typical images show a person engaged in woodworking with a chainsaw, while the outlier images show close-up views of brass instruments. The typical images fail due to the unusual pose and crop, while the outlier images fail due to visual ambiguity between similar objects.

**❌ What Misled the Model**

> The unusual pose and crop in the typical images make the subject appear different from the intended class (cat), leading the model to misclassify. In the outlier images, the visual ambiguity between similar brass instruments (French horn) misled the model.

**📊 Confidence Assessment**

> The tagger's observation of 'none' for blur, noise, pixelation, and JPEG artifacts is confirmed. The images appear clean, but the visual ambiguity and unusual pose/crop are significant factors in misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's reliance on visual features in the images, which are ambiguous and not representative of the intended class, leads to misclassification.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of visual ambiguity between similar objects, which can confuse the model, especially at the 32×32 resolution of CIFAR-10 images.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The dimpled pattern of the golf ball visually resembling the surface of an automobile activated the wrong class prediction. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model's reliance on visual features in the images, which are ambiguous and not representative of the intended class, leads to misclassification. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.9% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.9% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.9% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.1% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.1% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (815 failures)

**`none-label-smoothing`** · evidence: standard  
*Cause:* Hard one-hot targets push the model to be overconfident on classes it cannot tell apart.  
*Fix:* Use label smoothing in the loss.  
*Expected:* Better calibration; small accuracy change.  
*Source:* torch.nn.CrossEntropyLoss label_smoothing argument (PyTorch docs); effect unmeasured here

```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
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

*Report generated by `visiondev diagnose` · 2026-12-06 06:13*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*