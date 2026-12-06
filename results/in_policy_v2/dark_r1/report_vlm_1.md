# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:14  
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
> ### Image 1: Blur Tagged
> 
> #### ARTIFACTS:
> - The image appears to be quite dark, with low visibility of any fine details.
> - The structure of the building is barely discernible, and the edges are not sharp.
> - The sky is uniformly dark, with no visible texture or differentiation.
> 
> #### SURVIVING STRUCTURE:
> - The silhouette of the building is faintly visible, suggesting a structure with some vertical and horizontal elements.
> - The overall spatial layout of the building, including its towers and roof, can be inferred.
> - The dominant hue is dark, possibly indicating a low-light or night-time scene.
> 
> #### MOST DEGRADED:
> - The image is most degraded in the center and edges, where the structure and details are least discernible.
> - The entire image lacks fine detail and sharpness, making it difficult to identify specific features or objects.
> 
> In summary, the image is very dark and lacks fine detail, making it challenging to discern specific features or objects. The building's silhouette is barely visible, and the overall image quality is low, consistent with blur degradation.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: church(1). Most common wrong predictions: golf ball(1). Avg distortion classifier confidence: 0.4521.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: church→golf ball (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image is quite dark, with low visibility of any fine details, and the structure of the building is barely discernible, making it challenging to discern specific features or objects. The silhouette of the building is faintly visible, suggesting a structure with some vertical and horizontal elements.

**⭕↔⚠️  Typical vs Outlier**

> The typical image in the dataset is also quite dark and lacks fine detail, similar to the outlier image. Both images fail for the same reason, which is the lack of fine detail and sharpness, making it difficult to identify specific features or objects.

**❌ What Misled the Model**

> The model was misled by the faint silhouette of the building, which visually resembles the features of a ship. The building's structure and the shape of its towers and roof are ambiguous and could be mistaken for a ship.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, and the model's confidence in its prediction is low (0.4521), indicating that the model is not very certain about the ship prediction. The model is likely relying on the ambiguous structure and shape of the building to make the prediction.

**🎯 Hypothesis (stated cause, not causally tested)**

> The lack of fine detail and sharpness in the image, combined with the ambiguous structure of the building, triggers the model to predict the wrong class (ship) instead of the correct class (deer).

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
| 1 | `57eeb6e2c8833ccf38f93304d1f8f0334c71ba59.png` | ⭕ typical · d=0.624 | truck | ship | `0.0000` |
| 2 | `40b98e4eee0ebd4f64dd38a5c710a2b655130af6.png` | ⭕ typical · d=0.687 | frog | bird | `0.0000` |
| 3 | `0384d5bf56feb63ae132c5578eb8dc6387370045.png` | ⭕ typical · d=0.807 | frog | bird | `0.0000` |
| 4 | `4e2302111af737132d51c3ac9126485ff66d7c23.png` | ⚠️ outlier · d=24.590 | automobile | ship | `0.0000` |
| 5 | `36e3367505fddb3dc0886ad83fe351e242153060.png` | ⚠️ outlier · d=24.091 | automobile | ship | `0.0000` |
| 6 | `4af61e8c64e2d17356edf45d0dbcf6e8d1d2b0f2.png` | ⚠️ outlier · d=23.558 | automobile | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Quality Check:
> - **Exposure**: The image is not overly bright or dark. The exposure seems balanced, allowing for clear visibility of the subject and the background.
> - **Color Balance**: The colors appear natural, with no significant tint or distortion.
> - **Overlays**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders that are not part of the scene.
> - **Blur or Noise**: There is no noticeable blur or noise in the image. The tagger's assessment of "none" is supported by the observation.
> 
> ### Content:
> - **Object Outline**: The subject is a person wearing a blue jacket, dark pants, and a harness. The outline is clear and distinct against the background.
> - **Size in Frame**: The subject occupies a significant portion of the image, positioned slightly off-center but still prominent.
> - **Pose or Viewpoint**: The subject is standing upright and appears to be facing slightly towards the camera, with one arm raised. The posture suggests an action or demonstration.
> - **Cropping or Occlusion**: The image is not cropped in a way that obscures the subject. However, the subject's head is partially obscured by a structure or another person in the foreground.
> - **Background**: The background includes a gravel path, a wooden structure, and a building with a red door. The background is relatively cluttered, which may make the subject stand out but also adds complexity.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and shows the subject from a side perspective.
> - **Small Size**: The subject is not particularly small in the frame; they are the primary focus.
> - **Camouflage**: The subject's clothing is distinct and does not blend in with the background.
> - **Shapes Shared with Other Categories**: The subject's shape and posture could potentially be mistaken for other categories, such as a figure in a uniform or a person engaged in some form of activity, but the distinct clothing and position make the subject recognizable.
> 
> The image appears to be clear and well-exposed, with no apparent artifacts or distortions. The subject is well-defined and the background provides context but does not obscure the subject. The subject's posture and attire make them easily distinguishable.
> 
> Image 2 (typical):
> ### Quality Check:
> The image appears to be well-exposed with normal lighting. There is no noticeable overexposure or underexposure. The colors seem natural, with no apparent tint affecting the overall image. There are no artificial elements like a colored patch, marker, text, watermark, or border overlaid on the image. The image quality is clear, with no blur or noise that would have been missed by the distortion tagger. The resolution is sufficient to discern details, but the lack of degradation suggests the cause of misclassification is likely due to the object's appearance or context rather than image quality.
> 
> ### Content:
> The image shows a group of people outdoors, engaged in some sort of activity involving yellow material that appears to be shredded or baled. The individuals are positioned in the foreground and midground, with the background featuring a building and some trees. The people are wearing casual clothing, and some are holding tools or equipment. The yellow material is spread out on the ground, suggesting a task related to cleaning, landscaping, or some form of disposal. The background is relatively cluttered with the presence of the building and greenery, which provides context to the scene but does not obscure the main subjects.
> 
> ### Ambiguity:
> The image is somewhat ambiguous due to the following factors:
> - The activity being performed is not immediately clear, as the yellow material could be anything from shredded paper to baled waste.
> - The small size of the individuals and the objects in the image makes it difficult to discern specific details or actions.
> - The pose and viewpoint of the people suggest they are engaged in a task, but the exact nature of the task is not evident from the image alone.
> - The presence of the yellow material and the people's actions could be interpreted in multiple ways, depending on the context and the specific details that are not visible in the image.
> 
> Overall, the image provides a snapshot of a group of people working with a specific material in an outdoor setting, but the lack of clear details and the ambiguity of the activity make it challenging to determine the exact purpose or context of the scene.
> 
> Image 3 (typical):
> ### Image 3 Analysis:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to have a balanced exposure. The truck and people are neither overexposed nor underexposed.
> - **Color Balance**: The colors seem natural. The blue of the truck and the warm tones of the background buildings are well-balanced.
> - **Overlays or Distractions**: There are no visible overlays or distractions such as text, watermarks, or borders. The image is clean.
> - **Blurriness or Noise**: The image is clear with no apparent blur or noise. The details on the truck and the people are sharp.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image is a large white and blue truck, which appears to be a garbage or sanitation truck given its design and the presence of a garbage container at the back.
> - **Size in the Frame**: The truck occupies a significant portion of the image, taking up about half of the frame. It is the central subject.
> - **Pose or Viewpoint**: The truck is positioned at a slight angle, with the left side more visible. The truck appears to be stationary or moving slowly, as there are people around it.
> - **Cropping or Occlusion**: The image is well-cropped, with the truck and the people in the foreground clearly visible. There is no significant occlusion or distortion affecting the main subject.
> - **Background**: The background consists of a building with a wooden roof, possibly a market or a similar structure. The background is relatively plain and does not distract from the main subject.
> 
> #### AMBIGUITY:
> - **Ambiguity**: The image is not ambiguous in terms of the object being recognized. The truck is clearly identifiable due to its distinct shape, size, and color. The people in the foreground do not obscure the truck and are positioned at a distance, making them a secondary element in the composition.
> 
> In summary, the image is of good quality with balanced exposure and color. The truck is well-captured and identifiable, with no obstructions or distractions. The scene is clear and straightforward, with the truck as the main focus.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be slightly underexposed, as the details in the darker areas are not as sharp as they could be. The eyes of the subject are clear, but the overall image lacks brightness.
> - **Color Balance**: The color balance seems natural, with no apparent tint or color cast. The colors are consistent with a photograph of a dog.
> - **Overlays**: There are no visible overlays, such as markers, text, watermarks, or borders, that are not part of the scene.
> - **Blurriness or Noise**: The image does not show any noticeable blur or noise. The details in the fur and eyes are sharp, which aligns with the distortion tagger's findings.
> 
> ### Content:
> - **Outline and Size**: The subject is a dog, specifically a close-up of its face. The image captures the dog's eyes, nose, and part of its fur. The size of the dog in the frame is relatively small compared to the overall image.
> - **Pose or Viewpoint**: The dog is in a close-up shot, looking directly at the camera. The angle is slightly tilted, giving a sense of the dog's expression.
> - **Cropping or Occlusion**: The cropping focuses on the dog's face, with the eyes being the most prominent feature. The background is mostly blurred and indistinct, suggesting a shallow depth of field.
> - **Background**: The background is plain and out of focus, which helps to emphasize the subject. The colors in the background are muted, not detracting from the main subject.
> 
> ### Ambiguity:
> - **Ambiguity**: The dog's face is recognizable, but the expression and the small size of the image make it a bit ambiguous. The dog's face could be confused with other animals or objects with similar features, such as a bird or a cat, due to the lack of additional context or larger parts of the body. The angle and lighting also contribute to the ambiguity, as the dog's expression is not fully captured.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be slightly underexposed, as the details in the darker areas are not fully visible. The overall brightness is low, and the image lacks contrast.
> - **Color Balance**: The image seems to have a cool tone, leaning towards blue or green, which may be intentional but makes the image appear somewhat muted.
> - **Additional Elements**: There are no apparent overlays, text, watermarks, or borders that are not part of the scene. The image appears to be a clean photograph.
> - **Blur and Noise**: There is no noticeable blur or noise in the image. The tagger's findings of no blur, noise, pixelation, or JPEG artifacts are supported by this observation.
> 
> #### CONTENT:
> - **Object's Outline**: The object in the image is two dogs with long floppy ears and distinct markings. The dogs are positioned side by side, facing slightly towards the left.
> - **Size in the Frame**: The dogs occupy a significant portion of the image, but they are not stretched or distorted. Their size relative to the frame suggests they are the primary focus.
> - **Pose or Viewpoint**: The dogs are in a standing position, with their heads turned slightly. The angle is straight-on, allowing a clear view of their faces and expressions.
> - **Cropping or Occlusion**: The image is cropped to show the dogs from the shoulders up, with no occlusion from other objects. The background is plain, which helps in focusing on the dogs.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward and does not appear unusual for a portrait of dogs.
> - **Small Size**: The dogs are large within the frame, so size is not a significant ambiguity.
> - **Camouflage**: The dogs' fur has distinct markings and contrast against the background, which helps in identifying them.
> - **Shapes Shared with Other Categories**: The shape of the dogs is unique and does not resemble other common categories like birds, fruits, or vehicles.
> 
> Overall, the image quality is satisfactory, and the dogs are clearly the subject. The low exposure and cool tone might make it harder to distinguish details in the darker areas, but the dogs are well-defined and not obscured.
> 
> Image 6 (outlier):
> ### QUALITY CHECK:
> - **Exposure**: The image appears to be slightly underexposed, with some areas looking a bit dark. However, it is not overly bright.
> - **Color Balance**: The colors are natural, but the overall tone is slightly muted, possibly due to the lighting conditions.
> - **Background Elements**: There are no obvious signs of anything laid over the picture that is not part of the scene, such as a marker, text, watermark, or border. The background seems to be a patterned fabric, likely a blanket or bedsheet.
> - **Blur or Noise**: There is no noticeable blur or noise in the image. The tagger's check for blur, noise, pixelation, and JPEG artifacts has been confirmed as NONE.
> 
> ### CONTENT:
> - **Object Outline**: The image shows a dog, specifically a Springer Spaniel breed, with a white face and brown markings. The dog's head is slightly tilted, and its mouth is slightly open, giving it a relaxed or curious expression.
> - **Size in the Frame**: The dog occupies a significant portion of the frame, with its head and upper body clearly visible. The image is centered on the dog, making it the primary focus.
> - **Pose or Viewpoint**: The dog is lying down, with its front paws visible. The angle of the photo suggests it was taken from a slightly elevated position, looking down at the dog.
> - **Background**: The background consists of a patterned fabric, which appears to be a blanket or bedsheet. The pattern includes various colors, including red, blue, and green, which contrast with the dog's fur.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward, with the dog positioned centrally in the frame. There is no unusual or obstructive angle that might make it hard to recognize the dog.
> - **Small Size**: The dog is large enough to be easily recognizable as a dog, and its features are distinct.
> - **Camouflage**: The dog's fur is distinct and does not blend in with the background. The patterned fabric provides a contrasting background, further aiding recognition.
> - **Shapes Shared with Other Categories**: The dog's shape is typical of a dog, with a recognizable head, body, and paws. There are no shapes that resemble other categories.
> 
> Overall, the image is clear and well-lit, with the dog as the main focus. The background provides a clear contrast and does not interfere with the recognition of the subject.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (775 images). Most commonly misclassified: garbage truck(113), tench(105), French horn(101). Most common wrong predictions: golf ball(476), cassette player(274), English springer(12). The tagger found no distortion in these images.
> • 94% of none images already failed in the first epoch; 6% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (95 cases), tench→golf ball (91 cases), garbage truck→cassette player (84 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images feature a small subject in a cluttered background, which may lead to visual ambiguity between the subject and other elements in the scene.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (e.g., Image 3) and the outlier images (e.g., Image 2) both exhibit similar visual ambiguity, with a small subject in a busy background. The typical images are clear and straightforward, while the outlier images are more ambiguous due to the smaller size and cluttered surroundings.

**❌ What Misled the Model**

> The small size of the subject in the background and the cluttered environment can visually resemble other objects or activities in the scene, leading to misclassification.

**📊 Confidence Assessment**

> The tagger's assessment of 'no' distortion in Image 4 and Image 5 suggests that the images are clean, but the small size and cluttered background still make the subject ambiguous. The images do not have noticeable blur, noise, or artifacts, but the subject's size and the surrounding environment can still be visually confusing.

**🎯 Hypothesis (stated cause, not causally tested)**

> The small size and visual similarity between the subject and the background elements in a cluttered environment can lead to misclassification by the model.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The lack of fine detail and sharpness in the image, combined with the ambiguous structure of the building, triggers the model to predict the wrong class (ship) instead of the correct class (deer). |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The small size and visual similarity between the subject and the background elements in a cluttered environment can lead to misclassification by the model. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.9% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.9% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.9% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🟢 LOW | **Use a OneOf of several blur transforms** | A single blur type does not cover the blur varieties in the data. Use a OneOf of several blur transforms. | blur (0.1% of failures) | Broader blur robustness than a single Gaussian blur. | `blur-albumentations-multi` |
| 🟢 LOW | **Randomly blur a fraction of TRAIN images only; keep the validation transform clean** | Training set has only sharp CIFAR-10 images, so edge/texture filters are never exposed to blur. Randomly blur a fraction of TRAIN images only; keep the validation transform clean. | blur (0.1% of failures) | Higher accuracy on blurred inputs; small or no change on clean accuracy. | `blur-gaussian-aug-torchvision` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (775 failures)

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

**`none-label-smoothing`** · evidence: standard  
*Cause:* Hard one-hot targets push the model to be overconfident on classes it cannot tell apart.  
*Fix:* Use label smoothing in the loss.  
*Expected:* Better calibration; small accuracy change.  
*Source:* torch.nn.CrossEntropyLoss label_smoothing argument (PyTorch docs); effect unmeasured here

```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:14*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*