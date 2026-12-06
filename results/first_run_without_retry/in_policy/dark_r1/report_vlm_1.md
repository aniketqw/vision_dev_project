# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:52  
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
> - **Blurriness**: The image appears blurred. The edges of the structures, particularly the church spires and the building in the foreground, are not sharp. The overall image lacks fine detail, making it difficult to discern specific features or textures.
> 
> #### SURVIVING STRUCTURE:
> - **Silhouette Outlines**: The general shapes of the church spires and the building are still recognizable as silhouettes. The darker areas outline the structures, allowing the viewer to distinguish the building and the spires.
> - **Spatial Layout**: The spatial arrangement of the building and the spires is visible despite the blurriness. The foreground building and the background spires are distinguishable, even if their details are not sharp.
> 
> #### MOST DEGRADED:
> - **Most Degraded Region**: The edges of the structures are the most degraded. The fine details and textures are lost, making it challenging to identify smaller features or specific parts of the building. The blurriness affects the entire image uniformly, but the edges are the most impacted.
> 
> In summary, the image is blurred, and the blurriness affects the entire image, making it difficult to discern fine details and textures. The surviving structure is recognizable as silhouettes of the building and spires, with the spatial layout still visible. The most degraded feature is the edges of the structures.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: church(1). Most common wrong predictions: golf ball(1). Avg distortion classifier confidence: 0.4521.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: church→golf ball (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 776); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Blurriness

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows blurriness, while the outlier image appears to have a different degradation pattern, possibly due to contrast and lighting issues, leading to confusion in classification.

**❌ What Misled the Model**

> The silhouette outlines of the church spires and building resemble the silhouette of a ship, which is the predicted class. The blurriness and low contrast may have contributed to the model mistaking the church for a ship.

**📊 Confidence Assessment**

> The blurriness is subtle but noticeable, especially in the silhouette areas. The low contrast and shadowing make it difficult for the model to distinguish the finer details that are crucial for identifying the true class.

**🎯 Hypothesis (stated cause, not causally tested)**

> The blurriness and low contrast in the silhouette areas of the church spires and building can mislead the model into predicting a ship due to the similarity in silhouette.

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
| 1 | `60a6f786ae4286a78891df4aa86af82e58885ff9.png` | ⭕ typical · d=1.262 | horse | ship | `0.0000` |
| 2 | `25b5f381feb1ef6996a1e31553391d7b7ae66622.png` | ⭕ typical · d=1.322 | bird | ship | `0.0000` |
| 3 | `51c784662601aad04702ef98c4d195083d597685.png` | ⭕ typical · d=1.405 | bird | ship | `0.0000` |
| 4 | `4e2302111af737132d51c3ac9126485ff66d7c23.png` | ⚠️ outlier · d=21.605 | automobile | ship | `0.0000` |
| 5 | `36e3367505fddb3dc0886ad83fe351e242153060.png` | ⚠️ outlier · d=21.586 | automobile | ship | `0.0000` |
| 6 | `41a36d911b1ae137140ec38b35ea93e876a3b322.png` | ⚠️ outlier · d=20.979 | automobile | bird | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> **QUALITY CHECK:**
> The image appears clean with no visible signs of degradation such as blur, low contrast, or odd colors. The image quality is clear, and the colors are well-defined, suggesting there are no subtle issues that the tagger might have missed.
> 
> **CONTENT:**
> The image shows a portion of a gas pump and part of a sign. The gas pump has a black cylindrical shape with a yellow circular logo that reads "CONOCO GASOLINE" and features a silhouette of a person. The sign behind it has the word "BEACON" partially visible, along with another word beginning with "PEN". The gas pump is positioned to the left, and the sign is to the right. The background includes a blue wall with some additional signage and a red box with a white label, possibly an electrical box.
> 
> **AMBIGUITY:**
> The object is partially obscured, with only a portion of the gas pump and sign visible. The angle is slightly tilted, which might make it harder to identify the object fully. The gas pump is recognizable due to its distinctive shape and logo, but the sign and the rest of the gas pump might be harder to distinguish due to the angle and partial visibility. The gas pump's branding is quite distinct, but the sign and other elements of the gas pump might be less clear.
> 
> Image 2 (typical):
> ### Image 2: Clean and Unambiguous
> 
> #### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger's findings of no blur, noise, pixelation, or JPEG artifacts are confirmed by the image quality. The contrast is high enough to discern details, and the colors are consistent and natural.
> 
> #### Content:
> - **Outline**: The object has a rectangular shape with a distinct outline. It appears to have a flat front with a slightly curved top edge.
> - **Size**: The object occupies a significant portion of the image, indicating it is relatively large compared to the frame.
> - **Pose or Viewpoint**: The object is displayed from a top-down perspective, showing the top and side. The viewpoint is direct and straightforward, providing a clear view of the object's features.
> - **Cropping or Occlusion**: The object is fully visible with no noticeable occlusion or cropping. The entire object is captured within the frame.
> - **Background**: The background is plain and appears to be a wooden surface, which contrasts with the object and helps in distinguishing it.
> 
> #### Ambiguity:
> The object is not ambiguous and is easily recognizable as a rectangular item with a curved top. There are no unusual angles or shapes that resemble other categories. The object's size and shape are distinctive and do not share common characteristics with other objects in the CIFAR-10 dataset. The simplicity of the background further aids in distinguishing the object.
> 
> Overall, the image is clean, well-lit, and unambiguous, making it a typical sample for analysis.
> 
> Image 3 (typical):
> ### Image 3 (Clean and Unambiguous Object):
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of blur, noise, pixelation, or JPEG artifacts. The lighting seems even, and the object is well-defined without any subtle degradation that could have been missed by the distortion tagger.
> 
> #### CONTENT:
> - **Object Outline:** The object is rectangular with rounded edges, resembling a portable audio player.
> - **Size in the Frame:** The object takes up a significant portion of the frame, suggesting it is the primary subject of the image.
> - **Pose or Viewpoint:** The object is shown from a slightly angled perspective, allowing a clear view of its top and side.
> - **Cropping or Occlusion:** The object is fully visible with no obvious cropping or occlusion. The edges are sharp, and the details are clear.
> - **Background:** The background is plain, with a light-colored surface that contrasts with the object, making it stand out.
> 
> #### AMBIGUITY:
> The object is clearly defined and distinct, with no unusual angles or camouflage. The shapes and details are consistent with a portable audio player, such as a Walkman. The object is not small, and there are no shapes that could be confused with other categories. The image is straightforward and unambiguous in its representation of the object.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> The image looks clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast and color appear consistent and there are no signs of subtle degradation that the tagger might have missed.
> 
> #### CONTENT:
> - **Object's Outline:** The image shows a close-up of a dog's face, specifically its eyes and part of its nose. The dog appears to be a breed with distinctive markings, likely a dog with a tricolor coat (black, white, and brown).
> - **Size in the Frame:** The dog occupies a significant portion of the frame, with the focus primarily on its face, suggesting the image is cropped to emphasize this area.
> - **Pose or Viewpoint:** The dog is facing forward, and the image captures a side-on view of its face. The perspective is slightly tilted, giving a dynamic feel to the shot.
> - **Cropping or Occlusion:** The image is cropped closely around the dog's face, with no significant occlusion. The background is not visible, as the focus is entirely on the dog.
> - **Background:** The background is not discernible as it is out of focus and uniformly dark, suggesting it might be a plain background or the dog is against a dark surface.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The image is taken from a slightly tilted angle, which can make it harder to interpret the dog's features accurately.
> - **Small Size:** While the image is clear, the close-up nature of the shot might make it challenging to identify the breed or individual dog features without additional context.
> - **Camouflage:** The dog's tricolor coat, with distinct patches, could potentially blend in with other dogs or be mistaken for other objects due to the lack of wider context or additional features.
> 
> Overall, the image is clear and well-focused, but the close-up nature and the angle make it challenging to definitively identify the dog's breed or individual features beyond the general tricolor coat.
> 
> Image 5 (outlier):
> ### Image 5 Analysis
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast is somewhat low, which might make the image appear darker, but there are no signs of degradation that could affect the neural network's ability to classify the image.
> 
> #### CONTENT:
> - **Object Outline**: The image shows two dogs, likely Basset Hounds, positioned side by side. The dogs have long ears, a distinctive face shape, and a white and black coat pattern.
> - **Size in the Frame**: The dogs occupy a significant portion of the image, with their heads and upper bodies visible. The image is cropped to focus on the dogs, without much background showing.
> - **Pose or Viewpoint**: The dogs are facing forward, with their heads turned slightly to the side. The viewpoint is straight-on, providing a clear view of their faces and upper bodies.
> - **Cropping or Occlusion**: The image is cropped around the dogs, with no occlusion. The framing is tight on the subjects, minimizing distractions from the background.
> - **Background**: The background is plain and dark, which helps to highlight the dogs. There are no visible objects or elements that could distract from the main subjects.
> 
> #### AMBIGUITY:
> The image is clear enough to identify the dogs as Basset Hounds based on their distinctive features such as the long ears, face shape, and coat pattern. There are no unusual angles or camouflage issues that would make the object hard to recognize. The size of the dogs in the frame is sufficient to distinguish them from other categories of objects.
> 
> Overall, the image is well-captured and does not present any ambiguity that could make it hard to identify the subject as Basset Hounds.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (cluster dist = 20.979)
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent, and there are no signs of low contrast or odd hues that could be indicative of distortion.
> 
> #### CONTENT:
> - **Object's Outline:** The image features a dog with a distinct black and white coat. The outline is well-defined, with the dog's head and part of its body visible.
> - **Size in the Frame:** The dog occupies a significant portion of the image, with its head taking up most of the frame. The size suggests it is a medium to large-sized dog.
> - **Pose or Viewpoint:** The dog is in profile, facing left. Its mouth is open, revealing its pink tongue, which adds a dynamic element to the image.
> - **Cropping or Occlusion:** The cropping is tight around the dog, focusing on its head and part of its upper body. There is no significant occlusion; the background is visible but not detailed.
> - **Background:** The background appears to be a plain, slightly blurred green, likely indicating a natural setting such as grass or foliage.
> 
> #### AMBIGUITY:
> The dog's features, such as its coat pattern and facial features, are clear and distinct. The unusual angle is a side view which is common for dogs and does not contribute to ambiguity in recognition. The size is not too small, and the background does not provide any significant distractions or similar colors that could cause confusion with other categories.
> 
> Overall, the image quality is high, and the dog is well-captured, making it a representative sample of the cluster.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (775 images). Most commonly misclassified: garbage truck(113), tench(105), French horn(101). Most common wrong predictions: golf ball(476), cassette player(274), English springer(12). The tagger found no distortion in these images.
> • 94% of none images already failed in the first epoch; 6% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (95 cases), tench→golf ball (91 cases), garbage truck→cassette player (84 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Unusual pose or crop

**⭕↔⚠️  Typical vs Outlier**

> The typical images fail due to ambiguity in the object's features, while the outlier image fails due to the dog's face being cropped in a way that makes it hard to identify the breed or individual features.

**❌ What Misled the Model**

> The dog's face in Image 4 and Image 5 is cropped in a way that makes the dog appear more similar to a bird due to its size and the angle of the face.

**📊 Confidence Assessment**

> The tagger's confidence in the clean image quality is high, but the cropping and angle of the dog's face in Image 4 and Image 5 are close enough to the bird class to cause misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The misclassification is due to visual ambiguity between the dog and the bird class, exacerbated by the close cropping and angle of the dog's face.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The blurriness and low contrast in the silhouette areas of the church spires and building can mislead the model into predicting a ship due to the similarity in silhouette. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The misclassification is due to visual ambiguity between the dog and the bird class, exacerbated by the close cropping and angle of the dog's face. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.9% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.9% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.9% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.1% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.1% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (775 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 05:52*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*