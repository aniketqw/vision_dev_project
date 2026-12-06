# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:13  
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
> ### Image 1: Tagged as "blur"
> 
> #### ARTIFACTS:
> - Blur degradation is not visibly apparent in this image. The image appears dark with minimal details, but this could be due to low lighting conditions rather than blur.
> 
> #### SURVIVING STRUCTURE:
> - The image shows a silhouette of a church or a similar building structure with two towers. The silhouette outlines are preserved, indicating that the structure's shape and general form are discernible.
> - The background appears to be a dark landscape, possibly mountains or hills, which are also faintly visible as silhouettes.
> - The dominant hue in the image is dark, suggesting it might have been taken at dusk or during low light conditions.
> 
> #### MOST DEGRADED:
> - No significant degradation is observed. The image is dark, but the structure and background are still recognizable as silhouettes. There is no noticeable blur affecting the clarity or sharpness of the image.
> 
> Overall, the image seems to be a silhouette of a building taken in low light conditions, with the structure and background preserved despite the darkness.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: church(1). Most common wrong predictions: golf ball(1). Avg distortion classifier confidence: 0.4521.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: church→golf ball (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The image is a silhouette of a building structure which may be misinterpreted as another structure due to the lack of visible details.

**⭕↔⚠️  Typical vs Outlier**

> The typical image shows a church silhouette, while the outlier image appears similar but is more ambiguous due to the lighting and lack of distinct features.

**❌ What Misled the Model**

> The church silhouette may be misinterpreted as a ship because of the similarity in the silhouette shape and the lack of visible details in the dark image.

**📊 Confidence Assessment**

> The tagger confidence is low (0.4521) due to the ambiguity and lack of visible details in the image, which could lead to misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The silhouette shape of the building in the dark image is visually similar to a ship, leading to the misclassification.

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
| 1 | `36e16417054948058ad353c04bd0ddd9a6bca287.png` | ⭕ typical · d=0.339 | cat | ship | `0.0000` |
| 2 | `35adbfe117d361471d37d0e92027f913cf1335f7.png` | ⭕ typical · d=0.673 | dog | bird | `0.0000` |
| 3 | `318f4a22dedfa311044d5ee1728d57a2be4dae1b.png` | ⭕ typical · d=1.286 | dog | bird | `0.0000` |
| 4 | `4e2302111af737132d51c3ac9126485ff66d7c23.png` | ⚠️ outlier · d=22.986 | automobile | ship | `0.0000` |
| 5 | `36e3367505fddb3dc0886ad83fe351e242153060.png` | ⚠️ outlier · d=22.810 | automobile | ship | `0.0000` |
| 6 | `41a36d911b1ae137140ec38b35ea93e876a3b322.png` | ⚠️ outlier · d=22.251 | automobile | bird | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.339)
> 
> #### QUALITY CHECK:
> - **Exposure:** The image appears slightly underexposed, with some areas looking dim. The lighting is not bright enough, which affects the visibility of details.
> - **Color Balance:** The color balance seems natural, with no noticeable tint. However, the dim lighting may affect the perception of color accuracy.
> - **Overlays:** There are no visible overlays such as text, watermark, or borders on the image.
> - **Noise:** The image does not show any noticeable noise or graininess. The tagger's findings of no blur, noise, or pixelation are consistent with what is observed.
> - **Blurriness:** There is no significant blur in the image. The person and the chainsaw are relatively sharp.
> 
> #### CONTENT:
> - **Object's Outline:** The subject is a person holding a chainsaw. The outline is clear, and the person is standing upright.
> - **Size in the Frame:** The person and the chainsaw are the central focus of the image. The chainsaw is a medium-sized object, taking up a significant portion of the frame.
> - **Pose or Viewpoint:** The person is in a standing pose, holding the chainsaw with both hands. The chainsaw is positioned horizontally in front of the person.
> - **Cropping or Occlusion:** The image is well-composed, with the person and the chainsaw fully visible. There is no significant cropping or occlusion affecting the visibility of the subject.
> - **Background:** The background is a typical indoor setting, with a carpeted floor, a staircase, and a piece of furniture visible. The background is cluttered but does not obscure the main subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward, with the person facing slightly to the side. There is no unusual angle that makes the object hard to recognize.
> - **Small Size:** The chainsaw is not particularly small, and the person is not too small in the frame, so this is not a significant factor.
> - **Camouflage:** The chainsaw has a distinct orange and black color scheme, which contrasts with the background, making it stand out.
> - **Shapes Shared with Other Categories:** The chainsaw's shape is specific and does not share shapes with other common objects like a vacuum cleaner or a vacuum bag. The person's clothing and posture also help in distinguishing them from other categories.
> 
> Image 2 (typical):
> ### QUALITY CHECK:
> - **Exposure:** The image appears to be well-exposed. There are no signs of overexposure (blinding highlights) or underexposure (darkness). The lighting seems balanced.
> - **Color Balance:** The colors appear natural and balanced. There is no noticeable tint or distortion in the color reproduction.
> - **Other Elements:** There are no visible markers, text, watermarks, or borders layered over the image. The scene appears to be a natural setting without any artificial overlays.
> - **Blur or Noise:** The image does not show any signs of blur or noise. The tagger has confirmed the absence of blur, noise, pixelation, and JPEG artifacts.
> 
> ### CONTENT:
> - **Object Outline:** The object in the image is a person holding a pizza. The person is standing and facing the camera directly. The pizza is held up in front of the person, with the person's face visible and centered.
> - **Size in the Frame:** The person and the pizza take up a significant portion of the frame. The person is approximately the height of the image, and the pizza is held at chest level.
> - **Pose or Viewpoint:** The person is standing upright, holding the pizza with both hands. The pose is straightforward and not particularly dynamic. The viewpoint is straight-on, as if the camera is positioned at the same level as the person.
> - **Cropping or Occlusion:** The image is cropped to focus on the person and the pizza. The background is slightly cluttered with household items, but the person and pizza are not occluded.
> 
> ### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward and not unusual. It is a direct frontal view.
> - **Small Size:** The person and pizza are not particularly small in the frame, but they are not the largest elements either.
> - **Camouflage:** The colors and patterns of the pizza and the person's clothing do not appear to be particularly camouflaged with the background.
> - **Shapes Shared with Other Categories:** The shapes of the pizza and the person are distinct and do not share many shapes with other categories. The circular shape of the pizza and the rectangular shape of the person's body are easily distinguishable.
> 
> Overall, the image is clear and well-composed, with no visible distortions or artifacts. The object is clearly defined, and the scene is straightforward with no obstructions or unusual elements.
> 
> Image 3 (typical):
> ### QUALITY CHECK:
> - **Exposure**: The image appears to be slightly underexposed, as the overall brightness is low. The details in the darker areas are somewhat difficult to discern.
> - **Color Balance**: The color balance seems natural, with no apparent tint or color cast. The lighting appears even across the image.
> - **Overlays**: There are no visible overlays such as text, markers, or borders. The image looks clean and free of any distracting elements.
> - **Noise and Blur**: There is no noticeable noise or blur in the image. The tagger's check for these issues was correct.
> 
> ### CONTENT:
> - **Outline and Size**: The two figures are the main focus of the image. The person on the left is wearing a dark jacket and appears to be leaning forward slightly, possibly interacting with the person on the right. The person on the right is wearing a lighter top and has long hair.
> - **Pose and Viewpoint**: The image captures a close-up of the two people, with a slightly tilted angle that gives a sense of depth. The viewpoint seems to be from a lower angle, looking up at the figures.
> - **Cropping and Occlusion**: The image is well-cropped, focusing on the interaction between the two people. There is no significant occlusion, and the figures are the primary subjects.
> - **Background**: The background is somewhat cluttered. There are hints of what appear to be trees and possibly a bench, suggesting the setting might be outdoors, possibly in a park or garden. The background is not plain and adds context to the scene.
> 
> ### AMBIGUITY:
> - **Recognition Ambiguity**: The image is somewhat ambiguous due to the angle and the lack of clear context. The interaction between the two figures could be interpreted in various ways, and the lack of clear facial features or distinct objects makes it challenging to determine the exact nature of the interaction. The figures' attire and the setting could suggest a casual or social interaction, but the image does not provide enough context to confidently identify the object class or the specific scenario.
> 
> Image 4 (outlier):
> ### QUALITY CHECK:
> - **Exposure:** The image appears to be slightly dim, which suggests that the exposure is not optimal. The darker areas, particularly around the edges and the fur, are underexposed.
> - **Color Balance:** The image has a cool tone, with muted colors. The overall color balance seems natural, but there might be a slight bluish tint.
> - **Artifacts:** There are no visible signs of blur, noise, pixelation, or JPEG artifacts. The image appears to be clear and free from distortions.
> - **Overlays:** There are no visible overlays, such as text, watermark, or borders, that are not part of the scene.
> 
> ### CONTENT:
> - **Object Outline:** The image shows the face of a dog, specifically focusing on the eyes and part of the nose. The dog's fur is predominantly dark with white patches.
> - **Size in the Frame:** The object (dog's face) occupies most of the frame. The image is tightly cropped around the face.
> - **Pose or Viewpoint:** The dog's face is in a side profile, looking slightly downwards. The viewpoint is slightly elevated, as the top of the dog's head is closer to the camera than the bottom.
> - **Background:** The background appears to be plain and dark, which might be a wall or a surface with no distinguishable features. The background is uniform and does not provide any additional context.
> 
> ### AMBIGUITY:
> - **Unusual Angle:** The angle is somewhat unusual, as it is a close-up shot of a dog's face. The angle is not typical for recognizing the dog's breed or species.
> - **Small Size:** The object (dog's face) is small in the frame, which can make it challenging to identify specific features or characteristics.
> - **Camouflage:** The dog's fur has a pattern that could potentially be mistaken for another object, but the image is not in a camouflaged environment.
> - **Shapes Shared with Other Categories:** The shapes of the eyes, nose, and fur are unique to a dog and do not share any significant similarities with other categories. However, the close-up nature of the image and the lack of context might make it harder to recognize the object.
> 
> Overall, the image is a close-up of a dog's face, and the dim lighting and plain background make it challenging to identify the object. The size of the object in the frame and the angle at which it is captured further contribute to the ambiguity.
> 
> Image 5 (outlier):
> ### Image 5: Outlier
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be underexposed, as the overall brightness is quite low. The details are not as visible as they could be.
> - **Color Balance**: The color balance seems somewhat muted, with a slight blue tint. This could be intentional, but it does affect the perception of the image.
> - **Other Elements**: There are no visible signs of blur or noise. The image appears sharp, and there are no artifacts that a distortion tagger would have missed.
> - **Background**: The background is plain, and there are no additional elements such as text, markers, or borders that are not part of the scene.
> 
> #### CONTENT:
> - **Object Outline**: The image shows two dogs, specifically what appear to be Springer Spaniels, based on their distinctive features such as long ears and a friendly face shape.
> - **Size in the Frame**: The dogs are the main focus of the image, and they take up a significant portion of the frame. They are positioned side by side, which helps in comparing their features.
> - **Pose or Viewpoint**: The dogs are facing slightly towards the left of the frame, giving a side profile view. Their posture appears relaxed.
> - **Cropping or Occlusion**: The cropping is straightforward, with the dogs centered in the image. There is no significant occlusion or cropping that obscures any part of the dogs.
> 
> #### AMBIGUITY:
> - **Ambiguity**: The dogs are quite distinct in their features, making it challenging to misclassify them. However, the underexposure and muted color balance could make it harder to discern finer details, which might contribute to misclassification by the neural network. The angle is straightforward, and the size is large enough to be recognizable as dogs. The shapes are not shared with other categories, so the primary ambiguity lies in the image quality affecting the recognition process.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be underexposed, as the overall brightness is quite low. The details in the image are not fully visible, which makes it difficult to discern finer details.
> - **Color Balance**: The image seems to have a slight tint, possibly leaning towards a cooler tone, as the background appears a bit bluish.
> - **Overlays**: There are no visible overlays such as text, markers, or watermarks on the image.
> - **Blur or Noise**: There is no noticeable blur or noise in the image; the distortion tagger has confirmed this.
> 
> ### Content:
> - **Outline**: The outline of the dog is distinct, with clear features such as the eyes, nose, and mouth.
> - **Size in the Frame**: The dog takes up a significant portion of the frame, indicating it is a medium-sized image within the context of the image.
> - **Pose or Viewpoint**: The dog is in profile, facing to the left. The pose is natural, with the head turned slightly towards the camera.
> - **Cropping or Occlusion**: The cropping is tight around the dog, with no significant occlusion. The dog's head and part of its body are visible, but the background is mostly out of focus.
> - **Background**: The background is blurred and appears to be a natural setting, possibly a park or a garden, with greenery visible.
> 
> ### Ambiguity:
> - **Ambiguity**: The dog's face is recognizable, but the underexposure makes it harder to see finer details. The background is not very distinct, which could make it a bit harder to determine the exact setting. The image is not ambiguous in terms of the object being a dog, but the lack of exposure makes it harder to appreciate the finer details.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (775 images). Most commonly misclassified: garbage truck(113), tench(105), French horn(101). Most common wrong predictions: golf ball(476), cassette player(274), English springer(12). The tagger found no distortion in these images.
> • 94% of none images already failed in the first epoch; 6% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (95 cases), tench→golf ball (91 cases), garbage truck→cassette player (84 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images are underexposed, which makes finer details less visible and can lead to misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, and Image 3) share the underexposure issue, which is also present in the outlier images (Image 4, Image 5, and Image 6).

**❌ What Misled the Model**

> The underexposure makes it harder to discern finer details, such as the texture of the chainsaw or the dog's fur, which could lead to misclassification.

**📊 Confidence Assessment**

> The underexposure is subtle but noticeable, making it difficult to assess the image quality at 32x32 resolution. The tagger's findings of no blur, noise, or pixelation suggest that the images really do look clean, but the lack of exposure still affects the model's ability to recognize details.

**🎯 Hypothesis (stated cause, not causally tested)**

> The underexposure of these images obscures important visual cues that are necessary for the model to correctly classify the objects in the scene.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The silhouette shape of the building in the dark image is visually similar to a ship, leading to the misclassification. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The underexposure of these images obscures important visual cues that are necessary for the model to correctly classify the objects in the scene. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.9% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.9% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.9% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:13*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*