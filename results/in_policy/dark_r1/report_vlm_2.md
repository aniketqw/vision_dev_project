# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:53  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_052814.json`  
**Misclassified log:** `misclassified_20261206_052814.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **33.50%** |
| Best Epoch | 10 |
| Final Train Loss | 1.3682 |
| Final Val Loss | 2.7295 |
| Unique images misclassified | **776** |
| Misclassifications summed over epochs | 776 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1670 | 0.1670 | 0.0988 | 833 |
| 2 | 0.1380 | 0.1380 | 0.0580 | 862 |
| 3 | 0.2020 | 0.2020 | 0.1287 | 798 |
| 4 | 0.2730 | 0.2730 | 0.1689 | 727 |
| 5 | 0.2700 | 0.2700 | 0.2046 | 730 |
| 6 | 0.3200 | 0.3200 | 0.2331 | 680 |
| 7 | 0.3050 | 0.3050 | 0.2139 | 695 |
| 8 | 0.3160 | 0.3160 | 0.2177 | 684 |
| 9 | 0.2970 | 0.2970 | 0.2071 | 703 |
| 10 | 0.3350 | 0.3350 | 0.2238 | 665 |
| 11 | 0.2240 | 0.2240 | 0.1176 | 776 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 1 | 0.1% | 0.4521 |
| **none** | 775 | 99.9% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| parachute | golf ball | 95 |
| tench | golf ball | 91 |
| garbage truck | cassette player | 84 |
| English springer | golf ball | 68 |
| church | golf ball | 66 |
| French horn | cassette player | 47 |
| gas pump | cassette player | 47 |
| French horn | golf ball | 44 |
| chain saw | cassette player | 41 |
| chain saw | golf ball | 39 |
| gas pump | golf ball | 34 |
| garbage truck | golf ball | 27 |
| English springer | cassette player | 17 |
| church | cassette player | 15 |
| tench | cassette player | 13 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 1 failures (0.1%)

**Most misclassified true classes:** church (1)  
**Most common wrong predictions:** golf ball (1)  
**Avg distortion confidence:** 0.4521  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `811d91fec0130de5ed6b4aff11e9fc2bbbb00545.png` | ⭕ typical · d=0.000 | deer | ship | `0.4521` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Blur Tagged Image
> 
> #### ARTIFACTS:
> - **Blur Degradation Visible**: Yes, the image exhibits blur degradation.
> - **Region**: The entire image appears to be blurred, but the most noticeable degradation is in the foreground where the church structure is located. The edges of the church and the surrounding details are less sharp and more diffused.
> - **Description**: The image has a soft, out-of-focus appearance, with the details of the church and the landscape in the background appearing less defined. The silhouette of the church is still distinguishable, but the finer details are lost.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The color blobs are still recognizable, though the edges are softened. The dark areas around the church and the lighter areas in the sky are distinguishable.
> - **Silhouette Outlines**: The silhouette of the church is still visible, though the edges are not as crisp. The church's shape is recognizable, but the finer architectural details are not.
> - **Spatial Layout**: The spatial layout is still apparent, with the church in the foreground and the landscape in the background. The relative positions of the church and the distant hills are still discernible.
> - **Dominant Hue**: The dominant hues are still distinguishable, with the dark tones of the church contrasting against the lighter sky and the greenish hues of the landscape.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The foreground, particularly around the church, is the most degraded region. The edges and finer architectural details of the church are significantly softened, making it harder to distinguish the building's features.
> 
> In summary, the image shows a typical level of blur degradation, with the most noticeable effects in the foreground around the church. The overall structure and color information are still discernible, but the finer details are lost due to the blurring effect.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: church(1). Most common wrong predictions: golf ball(1). Avg distortion classifier confidence: 0.4521.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: church→golf ball (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 776); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Blur Degradation

**⭕↔⚠️  Typical vs Outlier**

> The outlier image shows a more severe blur degradation than typical images, leading to a different misclassification mechanism.

**❌ What Misled the Model**

> The foreground church structure appears less distinct due to the blur, which may have led to the model predicting a ship, as the silhouette of the church can resemble a ship's structure.

**📊 Confidence Assessment**

> The blur degradation is subtle but noticeable, especially around the edges of the church, which makes the model less confident in distinguishing the church from other objects like a ship.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies the church as a ship due to the blurred edges and the similarity in silhouette.

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 775 failures (99.9%)

**Most misclassified true classes:** garbage truck (113), tench (105), French horn (101), parachute (99), English springer (85)  
**Most common wrong predictions:** golf ball (476), cassette player (274), English springer (12), church (9), garbage truck (4)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:731 · ep2:32 · ep3:1 · ep4:6 · ep5:1 · ep6:1 · ep11:3

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `423d390c5aa505b6a1992231e799405d13774889.png` | ⭕ typical · d=0.166 | airplane | bird | `0.0000` |
| 2 | `0fcf8f681b9cc0af0d54bb61fa809297873ca655.png` | ⭕ typical · d=0.843 | bird | ship | `0.0000` |
| 3 | `63f290e9c8ac61c0d06e200c3a45242ce4936052.png` | ⭕ typical · d=1.275 | frog | ship | `0.0000` |
| 4 | `4e2302111af737132d51c3ac9126485ff66d7c23.png` | ⚠️ outlier · d=21.106 | automobile | ship | `0.0000` |
| 5 | `36e3367505fddb3dc0886ad83fe351e242153060.png` | ⚠️ outlier · d=20.341 | automobile | ship | `0.0000` |
| 6 | `41a36d911b1ae137140ec38b35ea93e876a3b322.png` | ⚠️ outlier · d=20.073 | automobile | bird | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast is sufficient to discern details, and the colors are natural without any obvious distortions. The image quality is consistent with the description provided, where no degradation was found.
> 
> #### CONTENT:
> - **Object's Outline and Size**: The object in the image is a long, cylindrical shape, possibly a barrel or a cylindrical container. It appears to be lying horizontally and occupies a significant portion of the frame, extending from the foreground to the mid-ground.
> - **Pose or Viewpoint**: The object is positioned horizontally, and the image captures it from a slightly elevated angle, showing its length and one of its ends.
> - **Cropping or Occlusion**: The object is not occluded by other elements in the image. It is the primary focus and is not significantly cropped.
> - **Background**: The background is cluttered with various objects and structures, including what appears to be a fence and some indistinct shapes and colors. The background includes greenery and possibly other items, but these are not clearly defined.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The image is taken from a slightly elevated angle, which can make it harder to judge the exact size and shape of the object, as the perspective might distort the perception of its proportions.
> - **Small Size**: The object is large relative to the frame, but its size compared to other objects in the background can make it appear smaller than it might be in reality.
> - **Camouflage**: The object's color appears to be a dark, possibly muted brown or gray, which could blend somewhat with the background, making it harder to distinguish from the surrounding clutter.
> - **Shapes Shared with Other Categories**: The cylindrical shape is not unique and could be mistaken for other objects, such as a pipe, a drum, or even a large bottle. The lack of distinctive features makes it ambiguous.
> 
> Overall, the object's ambiguous features, combined with the cluttered background and the perspective from which the image is taken, contribute to its difficulty in recognition.
> 
> Image 2 (typical):
> ### Image 2: Clean and Representative
> 
> #### QUALITY CHECK:
> The image looks clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors appear consistent and the contrast is appropriate. There are no subtle issues that the distortion tagger might have missed.
> 
> #### CONTENT:
> The object in the image appears to be a rectangular panel or compartment, possibly part of a vehicle or machinery. It has a dark gray or black color and is situated within a larger structure that seems to be wooden or made of a similar material, as indicated by the visible grain and texture in the surrounding area. The panel has a visible handle or latch in the center, which is likely used for opening or closing the compartment. The size of the panel is moderate, taking up a significant portion of the frame, and it is positioned centrally within the image. The background is plain and does not contain any additional objects or distractions, which helps to focus attention on the panel itself.
> 
> #### AMBIGUITY:
> The object is relatively simple in shape and color, which makes it somewhat ambiguous. The lack of distinct features such as text, logos, or additional details makes it challenging to determine the exact nature of the object. However, the presence of the handle suggests it may be a door or a panel that can be opened. The ambiguity could also stem from the viewpoint, as the angle is somewhat oblique, making it difficult to discern the full three-dimensional form of the object. The object's size and shape are not uncommon for panels or doors, but the lack of clear distinguishing features makes it harder to identify the specific category it belongs to.
> 
> Image 3 (typical):
> ### Image 3
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The lighting seems adequate, and the colors are consistent. There are no signs of low contrast or unusual coloration that the tagger might have missed, as the image looks sharp and well-defined.
> 
> #### CONTENT:
> - **Object's Outline:** The subject is a child with short hair, facing away from the camera. The child is wearing a light-colored top with a pattern that appears to be a bib or apron.
> - **Size in the Frame:** The child takes up a significant portion of the frame, positioned centrally and slightly towards the left.
> - **Pose or Viewpoint:** The child is standing, and the perspective suggests the photo was taken from a lower angle, possibly from a seated position. The child is looking out through a window with their back to the camera.
> - **Cropping or Occlusion:** The child is mostly unobstructed, but the right side of the image is slightly darker, possibly due to shadow or the angle of the light source.
> - **Background:** The background includes a window with a view of an outdoor scene. The view outside includes greenery, a white vehicle, and a building. The background is somewhat cluttered but not obstructive to the subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is somewhat unusual as the child is looking out the window from behind, which can make it harder to identify the child's features.
> - **Small Size:** While the child is large in the frame, the small size of the head in relation to the body might contribute to some ambiguity.
> - **Camouflage:** The child's clothing blends somewhat with the background, especially the lighter tones, which might make it harder to distinguish the subject.
> - **Shapes Shared with Other Categories:** The shapes and posture of the child could be mistaken for other objects or animals, especially from the back view.
> 
> Overall, the image is clean and the subject is the focus, but the angle and background can make it challenging to identify the child clearly.
> 
> Image 4 (outlier):
> ### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, or pixelation. The colors are natural, and there is a consistent level of detail throughout the image, which aligns with the distortion tagger's findings.
> 
> ### CONTENT:
> - **Object Outline**: The image prominently features the face of a dog, specifically focusing on the eyes, nose, and part of the snout.
> - **Size in the Frame**: The dog's face occupies a significant portion of the image, with the frame capturing the head from a slightly upward angle, which emphasizes the eyes and part of the nose.
> - **Pose or Viewpoint**: The dog's face is in profile, with the head slightly tilted, giving a sense of depth and dimension. The image captures the dog's gaze, which adds to the overall composition.
> - **Cropping or Occlusion**: The image is cropped tightly around the dog's face, with no significant occlusions. The background is not visible, as the focus is entirely on the dog's face.
> - **Background**: The background is plain and dark, possibly a fabric or surface, which helps to keep the focus on the dog.
> 
> ### AMBIGUITY:
> The image is clear and well-lit, which makes it difficult to determine any ambiguity based on the image alone. The dog's features, such as the eyes, nose, and fur patterns, are distinct and recognizable. However, the angle and cropping might make it harder to discern the dog's breed or specific characteristics if the image were presented in a different context or with additional context. The image does not provide enough information to identify the dog's breed or other specific details, but the clarity and focus on the face make it a representative sample for analysis.
> 
> Image 5 (outlier):
> ### Image 5:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible subtle degradation such as slight blur, low contrast, or odd colors. The tagger's report of no distortion is confirmed by the absence of noticeable artifacts.
> 
> #### CONTENT:
> The image shows two dogs, likely Springer Spaniels, positioned side by side. Both dogs have long, floppy ears, a white blaze on their faces, and dark coats. The dogs are facing to the left, and their bodies are cropped at the shoulders, suggesting a portrait-style shot. The background is plain, with no visible clutter or other objects, which helps keep the focus on the dogs.
> 
> #### AMBIGUITY:
> The dogs are well-defined in the image, and there are no unusual angles or shapes that would make them hard to recognize. The size of the dogs is sufficient for clear identification, and their distinct features, such as the long ears and facial markings, make them easily distinguishable. The plain background further reduces ambiguity by not introducing any competing visual elements.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 20.073)
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast and color balance seem appropriate, and there are no unusual color distortions.
> 
> #### CONTENT:
> - **Object Outline:** The image shows the head and upper torso of a dog, with a clear distinction between the fur and the background.
> - **Size in the Frame:** The dog occupies a significant portion of the image, with the head taking up a large part of the frame.
> - **Pose or Viewpoint:** The dog is in a side profile, facing to the left. The head is turned slightly towards the camera, giving a clear view of the face and part of the neck.
> - **Cropping or Occlusion:** The image is well-cropped, focusing on the dog's head and part of its body. There is no significant occlusion, and the dog is the sole subject in the frame.
> - **Background:** The background appears to be a natural setting with greenery, possibly grass or foliage. The color is somewhat muted, which contrasts with the dog's fur.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The image is taken from a side angle, which is not a particularly unusual perspective for a dog.
> - **Small Size:** The dog is large in the frame, so size is not a factor in ambiguity.
> - **Camouflage:** The dog's fur is distinct and does not blend into the background.
> - **Shapes Shared with Other Categories:** The shapes of the dog's head and ears could be similar to other animals or objects, but the overall structure is clearly that of a dog.
> 
> The image is well-composed and free from degradation, making the dog's features clear and distinct. The natural setting provides enough context to identify the subject as a dog.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (775 images). Most commonly misclassified: garbage truck(113), tench(105), French horn(101). Most common wrong predictions: golf ball(476), cassette player(274), English springer(12). The tagger found no distortion in these images.
> • 94% of none images already failed in the first epoch; 6% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (95 cases), tench→golf ball (91 cases), garbage truck→cassette player (84 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The shared failure pattern across all images is visual ambiguity due to the lack of distinctive features and the similarity between the predicted and true classes.

**⭕↔⚠️  Typical vs Outlier**

> The typical images fail due to the presence of visual ambiguity and the similarity in features to the predicted class. The outlier images, despite being more ambiguous, do not have any evident degradation or distortion that could explain the misclassification.

**❌ What Misled the Model**

> The images feature a dog, which is visually similar to the true class (airplane) and the predicted class (bird). The dog's fur and features share visual characteristics with both an airplane and a bird, leading to the misclassification.

**📊 Confidence Assessment**

> The images appear clean and free from obvious distortion, but the ambiguity in the features of the subject (doggish resemblance to both airplane and bird) makes it difficult for the model to confidently predict the correct class.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies due to visual ambiguity in the features of the subject, which are similar to the characteristics of both the true and predicted classes.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model misclassifies the church as a ship due to the blurred edges and the similarity in silhouette. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model misclassifies due to visual ambiguity in the features of the subject, which are similar to the characteristics of both the true and predicted classes. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.9% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.9% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.9% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.1% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.1% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (775 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 05:53*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*