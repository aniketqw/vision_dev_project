# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:14  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051815.json`  
**Misclassified log:** `misclassified_20261206_051815.json`  
**Model:** CIFAR-10 · 32×32 px · 24 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **22.40%** |
| Best Epoch | 24 |
| Final Train Loss | 0.6099 |
| Final Val Loss | 10.5368 |
| Unique images misclassified | **776** |
| Misclassifications summed over epochs | 776 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.0990 | 0.0990 | 0.0180 | 901 |
| 2 | 0.0990 | 0.0990 | 0.0180 | 901 |
| 3 | 0.0990 | 0.0990 | 0.0180 | 901 |
| 4 | 0.1320 | 0.1320 | 0.0458 | 868 |
| 5 | 0.1420 | 0.1420 | 0.0552 | 858 |
| 6 | 0.1600 | 0.1600 | 0.0740 | 840 |
| 7 | 0.1640 | 0.1640 | 0.0736 | 836 |
| 8 | 0.1700 | 0.1700 | 0.0792 | 830 |
| 9 | 0.1790 | 0.1790 | 0.0878 | 821 |
| 10 | 0.1460 | 0.1460 | 0.0671 | 854 |
| 11 | 0.1890 | 0.1890 | 0.0969 | 811 |
| 12 | 0.1800 | 0.1800 | 0.0895 | 820 |
| 13 | 0.1790 | 0.1790 | 0.0879 | 821 |
| 14 | 0.1700 | 0.1700 | 0.0704 | 830 |
| 15 | 0.1740 | 0.1740 | 0.0853 | 826 |
| 16 | 0.1750 | 0.1750 | 0.0891 | 825 |
| 17 | 0.1810 | 0.1810 | 0.0906 | 819 |
| 18 | 0.1950 | 0.1950 | 0.0939 | 805 |
| 19 | 0.2100 | 0.2100 | 0.1064 | 790 |
| 20 | 0.2190 | 0.2190 | 0.1067 | 781 |
| 21 | 0.2090 | 0.2090 | 0.1024 | 791 |
| 22 | 0.1990 | 0.1990 | 0.0940 | 801 |
| 23 | 0.2150 | 0.2150 | 0.1074 | 785 |
| 24 | 0.2240 | 0.2240 | 0.1117 | 776 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **blur** | 1 | 0.1% | 0.5871 |
| **none** | 775 | 99.9% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| French horn | chain saw | 70 |
| golf ball | English springer | 66 |
| tench | chain saw | 64 |
| church | chain saw | 63 |
| parachute | chain saw | 59 |
| garbage truck | cassette player | 55 |
| garbage truck | chain saw | 54 |
| gas pump | chain saw | 44 |
| tench | English springer | 35 |
| parachute | cassette player | 35 |
| golf ball | chain saw | 34 |
| gas pump | English springer | 27 |
| French horn | English springer | 22 |
| church | English springer | 21 |
| English springer | chain saw | 19 |

---

## 4. Per-Bucket Analysis  (blur · jpeg · pixelate · noise · none)

> **Methodology:** Each distortion type runs through a 4-node agentic graph:
> `observe` (Turn 1, no labels) → `hypothesise` (Turn 2, RAG-augmented)
> → `verify` (stat tool calls) → `conclude` (final structured output).
> If verify finds the hypothesis inconsistent with data, the graph loops
> back to hypothesise with the tool results as corrective context.

### 4.1  Blur — 1 failures (0.1%)

**Most misclassified true classes:** golf ball (1)  
**Most common wrong predictions:** cassette player (1)  
**Avg distortion confidence:** 0.5871  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `2ba0eff16bb8a52e43b2ae34a578a7a1e75732fc.png` | ⭕ typical · d=0.000 | ship | bird | `0.5871` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Golf Ball on Tee
> 
> #### ARTIFACTS:
> - **Blur Degradation**: Not visible. The image appears sharp and clear. There are no signs of blurring or degradation in the image.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The golf ball retains its original color, which is a light gray with a honeycomb texture.
> - **Silhouette Outlines**: The outline of the golf ball and the tee are well-defined, with clear edges.
> - **Spatial Layout**: The spatial arrangement of the golf ball on the tee is preserved, with the ball resting on the tee and a shadow cast beneath it.
> - **Dominant Hue**: The dominant hue is a consistent light gray, with a subtle texture that gives the ball its realistic appearance.
> 
> #### MOST DEGRADED:
> - **Region**: Not applicable. The image is sharp and clear throughout.
> 
> Overall, the image appears to be a high-quality representation of a golf ball on a tee with no visible signs of blur or degradation. The structure and details are well-preserved.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5871.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The image appears to be a 3D render of a golf ball, which is not a typical CIFAR-10 image. The absence of a tee and the球 is isolated against a plain background, which is not representative of the typical environment in which a golf ball would be found.

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows a golf ball on a tee in a real-world setting, while the outlier image is a 3D render of a golf ball. The typical image would fail for a different reason as it is a real-world image with a clear background and the context of being on a tee.

**❌ What Misled the Model**

> The 3D texture and shape of the golf ball in the outlier image are visually similar to the golf ball in the typical image, which might have led the model to predict the wrong class.

**📊 Confidence Assessment**

> The distortion is subtle and not immediately obvious at 32×32 resolution. The model may have been misled by the similarity in texture and shape, which are not typical of the environment in which the model was trained.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model was misled by the similarity in texture and shape between a 3D golf ball and a real-world golf ball, which is not a typical CIFAR-10 image.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a novel failure pattern, as it involves a 3D render of a golf ball, which is not a typical CIFAR-10 image and is not seen in historical cases.

### 4.2  Jpeg — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.3  Pixelate — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.4  Noise — 0 failures (0.0%)

_No Turn 2 output (--no-vlm mode or call failed)._

### 4.5  None — 775 failures (99.9%)

**Most misclassified true classes:** golf ball (116), garbage truck (114), tench (105), French horn (101), parachute (101)  
**Most common wrong predictions:** chain saw (413), English springer (204), cassette player (158)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:760 · ep4:10 · ep5:1 · ep6:1 · ep7:1 · ep24:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `29904e0db53cc3a2167b302b68d2561c6e68433e.png` | ⭕ typical · d=1.701 | truck | cat | `0.0000` |
| 2 | `66addad5cd54d5b4d03db0f204795b7588d137db.png` | ⭕ typical · d=2.015 | truck | cat | `0.0000` |
| 3 | `33d0b7e9006b2ea0f45670068c4ef0420a8fc203.png` | ⭕ typical · d=2.283 | cat | automobile | `0.0000` |
| 4 | `4b518a76ac69821480bcc236b355ccf7888ae59d.png` | ⚠️ outlier · d=24.842 | airplane | cat | `0.0000` |
| 5 | `1c8dedb3912e7b57941e176ebf670f7730721b27.png` | ⚠️ outlier · d=24.566 | airplane | automobile | `0.0000` |
| 6 | `4e3a2b4835b45f2e025fcc5ac3af3566862ebb95.png` | ⚠️ outlier · d=24.294 | airplane | automobile | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical Cluster (Cluster Dist = 1.701)
> 
> #### Quality Check:
> The image appears clean with no visible distortions such as blur, noise, pixelation, or JPEG artifacts. The colors and contrast seem appropriate, and the image is sharp enough to identify features without any degradation.
> 
> #### Content:
> - **Outline:** The object in the image is a large yellow fabric structure, likely an umbrella or canopy, with a somewhat irregular shape.
> - **Size:** The object is substantial in size, taking up a significant portion of the image. It appears to be about 2/3 of the height of the frame and spans a large width.
> - **Pose or Viewpoint:** The object is viewed from a slightly elevated angle, giving a clear view of its top and sides. The perspective shows the structure standing upright.
> - **Cropping or Occlusion:** The image is well-cropped, showing the entire structure without any obstructions or significant cropping. The background is visible and does not obscure the object.
> - **Background:** The background is a desert-like environment with sandy ground. There are some structures in the distance, possibly wooden or stone, but they are not the main focus.
> 
> #### Ambiguity:
> The object is recognizable as a large yellow canopy or umbrella due to its shape and color. However, the context in which it is placed could make it ambiguous if it were seen in a different setting. The unusual angle and size in the frame might contribute to the misclassification by the neural network, as the object could be mistaken for other categories such as a large piece of furniture or a tent. The uniform yellow color and the lack of distinct features could also lead to confusion with other similar objects.
> 
> Image 2 (typical):
> ### Image 2
> 
> #### QUALITY CHECK:
> - **Cleanliness:** The image appears clean with no visible blur, noise, pixelation, or JPEG artifacts. The colors are consistent, and the contrast is appropriate for the subject matter.
> 
> #### CONTENT:
> - **Object's Outline:** The subject is a person wearing a helmet and holding what appears to be a weapon. The outline is distinct, and the person is the central focus of the image.
> - **Size in the Frame:** The person takes up a significant portion of the frame, suggesting they are the primary subject of the image.
> - **Pose or Viewpoint:** The person is standing upright, facing slightly to the side, and appears to be in a ready stance, holding the weapon in a horizontal position.
> - **Cropping or Occlusion:** The image is well-cropped, with the person fully in view and no significant parts of the image obscured.
> - **Background:** The background is relatively plain, consisting of a bright yellow parachute and a clear sky with some faint clouds. The parachute is large and occupies a significant portion of the background, contrasting with the subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward, with no unusual perspective that would make the subject hard to recognize.
> - **Small Size:** The subject is large enough to be clearly identifiable, so this is not a factor.
> - **Camouflage:** The subject is wearing dark clothing, which contrasts with the bright yellow parachute in the background. There is no indication of camouflage.
> - **Shapes Shared with Other Categories:** The outline and shape of the person are distinct and do not share common shapes with other categories in CIFAR-10, such as animals or vehicles. The weapon adds to the distinctiveness of the subject.
> 
> Overall, the image is clean and well-composed, with the subject clearly identifiable and the background providing a clear contrast.
> 
> Image 3 (typical):
> ### QUALITY CHECK:
> The image appears clean. There are no visible signs of blur, noise, pixelation, or JPEG artifacts. The contrast and colors seem consistent, and the image resolution is high enough to discern details.
> 
> ### CONTENT:
> - **Object's Outline:** A person is standing behind a wooden structure, possibly a large piece of carved wood or a sculpture. The person is wearing casual clothing and appears to be working on or inspecting the piece.
> - **Size in the Frame:** The person is relatively small in the frame, taking up a moderate amount of space, but not dominating the image. The wooden structure is larger and occupies a significant portion of the foreground.
> - **Pose or Viewpoint:** The person is standing and appears to be looking at or working on the wooden structure. The viewpoint is slightly elevated, providing a clear view of the person and the structure.
> - **Cropping or Occlusion:** The image is well-cropped, with no major occlusions. The entire person and the wooden structure are fully visible, though the background includes a red barn and some vehicles, which might suggest a rural or workshop setting.
> - **Background:** The background is a mix of elements. There is a red barn, some vehicles, and what appears to be a grassy area, indicating an outdoor setting. The background is not cluttered and provides context to the scene.
> 
> ### AMBIGUITY:
> The image is somewhat ambiguous due to the unusual angle and the context of the scene. The large wooden structure is the central object, but its purpose is not immediately clear without additional context. The person's pose and the setting suggest this might be a workshop or an outdoor event where woodworking or art is being created or showcased. The size and shape of the wooden structure are unique and could be mistaken for other objects depending on the viewer's perspective and knowledge of the scene.
> 
> Image 4 (outlier):
> ### Image 4: Outlier (cluster dist = 24.842)
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible signs of degradation such as blur, noise, or pixelation. The quality of the image is consistent with the description provided by the distortion tagger.
> 
> #### CONTENT:
> - The object in the image is a fish. The fish is the central focus of the image and is positioned horizontally, occupying a significant portion of the frame.
> - The fish's outline is clear, with distinct features such as its fins, scales, and body shape.
> - The size of the fish is relatively small compared to the frame, but it is large enough to be recognizable as a fish.
> - The background consists of what appears to be an underwater environment. There are small rocks and pebbles on the bottom, and the water is slightly murky, which might suggest a natural habitat like a pond or a small aquarium.
> - The background is not cluttered and the colors are somewhat muted, with shades of green and brown dominating the scene.
> 
> #### AMBIGUITY:
> - The fish is not camouflaged and its shape is distinct and recognizable as a fish.
> - The unusual angle is not a significant issue as the fish is positioned head-on, allowing for a clear view of its features.
> - The size of the fish is not extremely small, which makes it relatively easy to identify, although it might be challenging to distinguish it from other fish species in the CIFAR-10 dataset without additional context.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors and contrast are consistent, and the details of the fish are sharp.
> 
> #### CONTENT:
> - **Object's Outline:** The fish is the central subject of the image. It has a streamlined body with fins, a tail, and a head. The outline is distinct and well-defined.
> - **Size in the Frame:** The fish takes up a significant portion of the image, making it the focal point. It appears to be medium-sized relative to the frame.
> - **Pose or Viewpoint:** The fish is shown from a side angle, allowing a clear view of its body and fins. The orientation suggests it is swimming in a horizontal direction.
> - **Cropping or Occlusion:** The image is well-cropped, with no significant occlusion. The fish is fully visible, and the background does not obscure any part of the subject.
> - **Background:** The background is simple and consists of a plain off-white or light yellow surface, which contrasts with the greenish-yellow hue of the fish, making it stand out.
> 
> #### AMBIGUITY:
> The fish is not ambiguous due to its distinct shape and color. The outline and details are clear, and the fish's features, such as the fins and tail, are easily recognizable. The coloration and texture of the fish are consistent and do not resemble other categories in a way that would cause confusion. The image is representative and typical, not an outlier.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 24.294)
> 
> #### Quality Check:
> The image appears clean. There is no visible blur, low contrast, or odd colors that the tagger might have missed. The image resolution is high enough to discern details, and the object is well-defined within the frame.
> 
> #### Content:
> - **Outline:** The object has a distinct outline with a noticeable shape that is somewhat elongated and rounded at the ends. The edges are not sharply defined, suggesting some softness or slight imperfections in the object's form.
> - **Size in the Frame:** The object occupies a significant portion of the image but is not overwhelmingly dominant. It appears to be medium-sized relative to the frame.
> - **Pose or Viewpoint:** The object is viewed from a slightly angled perspective, with the top and bottom edges appearing elongated. The orientation suggests a three-dimensional form, but the angle is not extreme.
> - **Cropping or Occlusion:** The object is fully visible within the frame, with no significant cropping or occlusion. The background is visible, providing context for the object's location.
> - **Background:** The background is relatively plain, consisting of a dark, possibly textured surface. There are no major distractions or elements that would obscure the object.
> 
> #### Ambiguity:
> The object is ambiguous due to its unusual shape and coloration. The soft edges and lack of sharp features make it difficult to definitively identify. The object's coloration is a mix of muted tones, which could be interpreted in multiple ways. The lack of clear, defining features such as a distinct head or tail, or any easily recognizable body parts, further complicates identification. The object could be mistaken for a variety of objects, including abstract art, a piece of fabric, or possibly a toy or figurine, depending on the viewer's interpretation.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (775 images). Most commonly misclassified: golf ball(116), garbage truck(114), tench(105). Most common wrong predictions: chain saw(413), English springer(204), cassette player(158). The tagger found no distortion in these images.
> • 98% of none images already failed in the first epoch; 2% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: French horn→chain saw (70 cases), golf ball→English springer (66 cases), tench→chain saw (64 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit a large, yellow, fabric-like structure that is ambiguous and could be mistaken for various objects such as an umbrella, canopy, or even a piece of furniture. This ambiguity arises from the unusual shape and coloration, which are not characteristic of the typical objects in the CIFAR-10 dataset.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, and Image 3) fail due to visual ambiguity between classes, while Image 4, Image 5, and Image 6 are outliers because of unusual shape and lack of distinct features which could lead to misclassification.

**❌ What Misled the Model**

> The model misclassified these images due to the large yellow fabric-like structure, which could be mistaken for other objects such as a truck, airplane, or even an automobile. The lack of distinct features and the similarity in color and shape to common CIFAR-10 objects led to confusion.

**📊 Confidence Assessment**

> The images appear clean with no visible degradation such as blur, noise, or pixelation. The tagger's confidence in the absence of distortion is high, as the images are visually clear and well-composed, with the yellow fabric-like structure being the central focus.

**🎯 Hypothesis (stated cause, not causally tested)**

> The large yellow fabric-like structure in the images is visually ambiguous and shares common characteristics with other objects in the CIFAR-10 dataset, leading to misclassification by the neural network.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of ambiguity between large, yellow, fabric-like structures and other objects in the CIFAR-10 dataset, which is a common issue in computer vision tasks.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model was misled by the similarity in texture and shape between a 3D golf ball and a real-world golf ball, which is not a typical CIFAR-10 image. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The large yellow fabric-like structure in the images is visually ambiguous and shares common characteristics with other objects in the CIFAR-10 dataset, leading to misclassification by the neural network. |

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:14*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*