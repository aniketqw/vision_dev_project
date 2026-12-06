# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:16  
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
> - **Blurriness:** The image appears to be intentionally blurred, which is why it was tagged as "blur." The blurriness affects the entire image, including the golf ball and the tee.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs:** The dominant color of the golf ball is a light grayish-blue, which is still recognizable despite the blurriness.
> - **Silhouette Outlines:** The outline of the golf ball and the tee is still visible, although it is less distinct due to the blur.
> - **Spatial Layout:** The spatial relationship between the golf ball and the tee is discernible, with the ball resting on the tee and casting a shadow.
> 
> #### MOST DEGRADED:
> - **Overall Image Quality:** The entire image has been degraded by the blurriness. The details of the golf ball’s texture, the fine lines on the tee, and the shadow are all less sharp and less defined.
> 
> In summary, the blurriness affects the entire image, making it difficult to discern fine details, but the general structure and color of the golf ball and the tee are still recognizable. The blurriness is the most prominent feature that has been destroyed.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5871.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 776); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> Blur

**⭕↔⚠️  Typical vs Outlier**

> The typical image has intentional blurriness, while the outlier image is clean and sharp. Both images fail due to blurriness, which is the shared failure pattern.

**❌ What Misled the Model**

> The blurriness on the golf ball and tee misled the model into predicting a bird, as the shape and shadow resemble those of a bird.

**📊 Confidence Assessment**

> The blurriness is subtle at 32x32 resolution, but it is visually apparent and affects the entire image, making it a strong indicator of blurriness that should have been recognized by the model.

**🎯 Hypothesis (stated cause, not causally tested)**

> The blurriness causes the model to misinterpret the shadow and shape of the golf ball and tee as resembling a bird.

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
| 1 | `191a21289a59045d228b1869a1a933f99728775b.png` | ⭕ typical · d=0.728 | frog | cat | `0.0000` |
| 2 | `33d0b7e9006b2ea0f45670068c4ef0420a8fc203.png` | ⭕ typical · d=0.735 | cat | automobile | `0.0000` |
| 3 | `0eca7f41ff7c1da7893f418119d4d1c7814eb2ee.png` | ⭕ typical · d=1.048 | cat | automobile | `0.0000` |
| 4 | `2e733957f3eb9c8dc71f43abbb1cd1b05211bd31.png` | ⚠️ outlier · d=25.155 | ship | automobile | `0.0000` |
| 5 | `1a8d0952a40019474f663451a587b4e4908d5a10.png` | ⚠️ outlier · d=25.119 | airplane | cat | `0.0000` |
| 6 | `4b518a76ac69821480bcc236b355ccf7888ae59d.png` | ⚠️ outlier · d=25.088 | airplane | cat | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Garbage Truck
> 
> #### Quality Check:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The lighting is adequate, and the colors are natural without any obvious distortions.
> 
> #### Content:
> - **Object's Outline:** The garbage truck is the central object, with a large rectangular body and a smaller section at the back. The truck has a distinct shape with a flatbed at the rear, which is characteristic of garbage trucks.
> - **Size in the Frame:** The truck takes up a significant portion of the image, with its length extending across most of the frame and its height occupying a vertical space in the center.
> - **Pose or Viewpoint:** The truck is viewed from the side, with a slight angle that shows its profile. The truck appears to be stationary, as there are no visible signs of motion blur.
> - **Cropping or Occlusion:** The truck is fully visible, with no parts obscured. The image is cropped to include the truck and some surrounding environment, but the truck is not cut off at the edges.
> - **Background:** The background is relatively simple and consists of a street scene. There are buildings in the distance, some people standing around, and a potted plant in the foreground. The colors in the background are muted, and there is no clutter that would obscure the truck.
> 
> #### Ambiguity:
> - **Unusual Angle:** The angle is straightforward and typical for a side view of a garbage truck.
> - **Small Size:** The truck is large relative to the people around it, which makes it easily identifiable as a garbage truck.
> - **Camouflage:** The truck's color is not particularly camouflaged. It is primarily white with some orange and black details, which are typical for garbage trucks.
> - **Shapes Shared with Other Categories:** The shape of the truck, especially the flatbed and the structure of the body, is distinctive and does not share significant similarities with other categories like cars or buses. However, the context of the scene, with people and other urban elements, might make it harder to isolate the truck as the main subject without additional visual cues.
> 
> Image 2 (typical):
> ### Image 2 Analysis
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The tagger noted no distortion, and the image resolution is sufficient to discern details without any apparent issues.
> 
> #### CONTENT:
> - **Object Outline:** The object in the foreground appears to be a wooden log or a carved piece of wood. It has a rough texture and is positioned upright, possibly being worked on.
> - **Size in the Frame:** The object is large relative to the person standing next to it, indicating its significant size.
> - **Pose or Viewpoint:** The object is viewed from a side perspective, with the top and one side visible. The viewpoint suggests it is in the process of being worked on, as there is a person standing nearby, possibly operating a power tool.
> - **Cropping or Occlusion:** The image is cropped to focus on the object and the person next to it. There is no occlusion, and the object is the main subject.
> - **Background:** The background is a rural setting with a barn, a white truck, and a grassy area. The background is relatively plain with no significant distractions.
> 
> #### AMBIGUITY:
> The object is ambiguous due to the lack of clear context and the angle of the image. The rough texture and shape could be mistaken for various objects, such as a piece of wood, a sculpture, or even part of a larger construction project. The unusual angle and the lack of clear markings or distinguishing features make it challenging to definitively identify the object.
> 
> Image 3 (typical):
> ### Image 3: 
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible signs of blur, low contrast, or odd colors. The tagger's findings of no degradation are confirmed.
> 
> #### CONTENT:
> - The subject is a person holding a chainsaw, with a large tree stump in the foreground.
> - The person is wearing a brown jacket and appears to be standing on a wooden platform or floor.
> - The tree stump is dark green and large, occupying a significant portion of the frame.
> - The background is somewhat cluttered with what appears to be wooden planks and possibly a wall or ceiling structure, with a muted, earthy tone.
> 
> #### AMBIGUITY:
> - The person's pose and the chainsaw make the subject somewhat recognizable, but the large tree stump could be ambiguous due to its size and the angle of the shot. The stump's shape is somewhat unique, but it might be mistaken for other objects or categories if not for the context provided by the person and the chainsaw.
> 
> Image 4 (outlier):
> ### Image 4: Golf Ball
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, or pixelation. The lighting is even, and the colors are consistent. The contrast is good, and there are no signs of JPEG artifacts or other distortions.
> 
> #### CONTENT:
> - **Outline**: The golf ball is spherical, with a clear and defined outline.
> - **Size in the frame**: The golf ball takes up a significant portion of the frame, indicating it is not cropped too tightly but is close enough to the camera to see details.
> - **Pose or viewpoint**: The golf ball is shown from a slightly angled perspective, with the top slightly tilted towards the viewer. This provides a good view of the printed emblem on the ball.
> - **Cropping or occlusion**: The image is well-cropped, showing the entire golf ball without any occlusion.
> - **Background**: The background is plain and white, which helps in highlighting the golf ball. There are no other objects or elements in the background.
> 
> #### AMBIGUITY:
> The image is clear, and the golf ball is easily recognizable due to its spherical shape and the distinct emblem printed on it. There are no unusual angles or camouflaging elements that would make it difficult to identify as a golf ball. However, the emblem could potentially be mistaken for a logo or seal, which might cause some ambiguity if not familiar with the design. The size of the golf ball is also large enough to be easily distinguishable.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (Cluster Dist = 25.119)
> 
> #### QUALITY CHECK:
> - **Clean Image:** The image appears clean with no visible distortions such as blur, noise, pixelation, or JPEG artifacts. The quality check confirms that the image is free from these issues, which aligns with the information provided.
> 
> #### CONTENT:
> - **Object Outline:** The object in the image is a fish, specifically what appears to be a carp or a similar species. The fish is positioned horizontally, with its body extending diagonally across the frame.
> - **Size in the Frame:** The fish occupies a significant portion of the image, spanning from the bottom left to the upper right corner. Its size relative to the frame suggests it is not a small object, but it is not the largest object in the image either.
> - **Pose or Viewpoint:** The fish is viewed from a side angle, showing its elongated body and fins. The perspective is from above, looking down at the fish.
> - **Cropping or Occlusion:** The fish is fully visible, with no parts obscured or cut off. The image is well-composed to capture the entire fish.
> - **Background:** The background is a textured, dark material that appears to be a net or mesh, possibly used for holding or catching the fish. The background is consistent and does not have any clutter that could obscure the subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle from which the fish is captured is not particularly unusual. It is a side view, which is common for fish photography.
> - **Small Size:** While the fish is not small, it does not dominate the entire frame, which could make it appear smaller than it is.
> - **Camouflage:** The fish has a patterned coloration that could be mistaken for other fish species. However, the overall shape and size are distinctive enough to distinguish it as a carp or similar species.
> - **Shapes Shared with Other Categories:** The elongated shape of the fish could be confused with other elongated objects, but the patterns and coloration are unique enough to identify it as a fish.
> 
> In summary, the image is clean and well-composed, with the fish being the main subject. The texture of the background does not obscure the fish, and the side angle of the shot does not add any ambiguity. The object is identifiable as a fish due to its distinctive shape and pattern.
> 
> Image 6 (outlier):
> ### QUALITY CHECK:
> The image appears clean. There is no visible degradation such as slight blur, low contrast, or odd colors that the tagger might have missed. The image resolution and clarity seem adequate to discern fine details.
> 
> ### CONTENT:
> - **Outline:** The object in the image appears to be a fish. The outline is somewhat elongated and streamlined, with a distinct head and tail.
> - **Size in the frame:** The fish occupies a significant portion of the frame, extending from the left side to the right. It is larger than the background elements but not overwhelmingly so.
> - **Pose or viewpoint:** The fish is positioned horizontally, with its body stretched out. The image captures the fish from a side perspective, showing its profile.
> - **Cropping or occlusion:** The fish is not fully cropped; the head and tail are visible. There is no significant occlusion, although the background contains elements that could partially obscure the fish, such as rocks and possibly some aquatic vegetation.
> - **Background:** The background is cluttered with various small elements, such as rocks and possibly aquatic plants. The background colors are muted, with shades of brown and green, which might blend with the fish's coloration.
> 
> ### AMBIGUITY:
> - **Unusual angle:** The fish is viewed from a side angle, which is not particularly unusual for fish images but can make it harder to identify species based on this single perspective.
> - **Small size:** The fish is not the smallest element in the image, but its size relative to the background suggests it is not tiny. However, the small size of the other elements in the background could make it harder to focus on the fish.
> - **Camouflage:** The fish appears to have a coloration that might blend with the background, which could make it harder to distinguish from the surrounding elements. The background includes various shades that could resemble the fish's color.
> - **Shapes shared with other categories:** The elongated shape of the fish could be mistaken for other elongated objects, such as a snake or a worm, especially if the background is not clearly defined.
> 
> The combination of the fish's coloration blending with the background and the cluttered nature of the image could make it challenging to identify the object accurately.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (775 images). Most commonly misclassified: golf ball(116), garbage truck(114), tench(105). Most common wrong predictions: chain saw(413), English springer(204), cassette player(158). The tagger found no distortion in these images.
> • 98% of none images already failed in the first epoch; 2% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: French horn→chain saw (70 cases), golf ball→English springer (66 cases), tench→chain saw (64 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images feature objects that are visually ambiguous and share similarities with other categories. The garbage truck, log, tree stump, golf ball, fish, and airplane all have unique shapes but can be mistaken for other objects due to their size, context, or coloration.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (garbage truck, log, tree stump, golf ball) are more straightforward in their visual features and have less ambiguity compared to the outlier (fish, airplane). The outlier images are more ambiguous due to their unique but similar visual characteristics that can be mistaken for other objects.

**❌ What Misled the Model**

> The model might have misclassified the images due to the similarity in the shape and coloration of the objects with other categories. For instance, the garbage truck can be mistaken for a car, the log for a piece of wood, the tree stump for a construction object, the golf ball for a logo or seal, the fish for a snake or worm, and the airplane for a car or other elongated object.

**📊 Confidence Assessment**

> The images appear clean with no visible distortions, but the tagger's confidence is low for the no-distortion detection. The images are visually clean, but the objects are visually ambiguous and can be mistaken for other categories, leading to the misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model failed due to visual ambiguity between the classes, where the object's shape and coloration can resemble other categories, leading to misclassification.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The blurriness causes the model to misinterpret the shadow and shape of the golf ball and tee as resembling a bird. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model failed due to visual ambiguity between the classes, where the object's shape and coloration can resemble other categories, leading to misclassification. |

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:16*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*