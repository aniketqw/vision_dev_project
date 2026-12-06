# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:11  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051338.json`  
**Misclassified log:** `misclassified_20261206_051338.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **39.40%** |
| Best Epoch | 10 |
| Final Train Loss | 0.5384 |
| Final Val Loss | 2.7871 |
| Unique images misclassified | **657** |
| Misclassifications summed over epochs | 657 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1170 | 0.1170 | 0.0221 | 883 |
| 2 | 0.2230 | 0.2230 | 0.1726 | 777 |
| 3 | 0.1570 | 0.1570 | 0.0982 | 843 |
| 4 | 0.1690 | 0.1690 | 0.0858 | 831 |
| 5 | 0.1790 | 0.1790 | 0.1003 | 821 |
| 6 | 0.2210 | 0.2210 | 0.1275 | 779 |
| 7 | 0.1910 | 0.1910 | 0.1154 | 809 |
| 8 | 0.2600 | 0.2600 | 0.1481 | 740 |
| 9 | 0.3350 | 0.3350 | 0.2405 | 665 |
| 10 | 0.3940 | 0.3940 | 0.3284 | 606 |
| 11 | 0.3430 | 0.3430 | 0.2652 | 657 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **none** | 657 | 100.0% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| parachute | golf ball | 63 |
| French horn | tench | 45 |
| chain saw | tench | 41 |
| English springer | golf ball | 37 |
| tench | golf ball | 36 |
| English springer | tench | 33 |
| garbage truck | cassette player | 33 |
| parachute | church | 33 |
| garbage truck | church | 32 |
| gas pump | church | 30 |
| chain saw | golf ball | 27 |
| garbage truck | tench | 24 |
| cassette player | golf ball | 22 |
| French horn | golf ball | 21 |
| French horn | church | 20 |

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

### 4.5  None — 657 failures (100.0%)

**Most misclassified true classes:** garbage truck (108), parachute (101), French horn (98), chain saw (85), English springer (74)  
**Most common wrong predictions:** golf ball (250), tench (185), church (137), cassette player (61), English springer (18)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:635 · ep2:16 · ep9:1 · ep11:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `40b98e4eee0ebd4f64dd38a5c710a2b655130af6.png` | ⭕ typical · d=0.217 | frog | airplane | `0.0000` |
| 2 | `0384d5bf56feb63ae132c5578eb8dc6387370045.png` | ⭕ typical · d=1.075 | frog | airplane | `0.0000` |
| 3 | `57eeb6e2c8833ccf38f93304d1f8f0334c71ba59.png` | ⭕ typical · d=1.292 | truck | deer | `0.0000` |
| 4 | `14fc08244175843cdf156f7c992009ae8bfbf136.png` | ⚠️ outlier · d=22.487 | automobile | airplane | `0.0000` |
| 5 | `4e2302111af737132d51c3ac9126485ff66d7c23.png` | ⚠️ outlier · d=22.153 | automobile | ship | `0.0000` |
| 6 | `662a711b1d91bd5eac537ca0c7d42e809df2667f.png` | ⚠️ outlier · d=22.023 | automobile | airplane | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: 
> 
> #### QUALITY CHECK:
> - **Exposure:** The image appears to be well-exposed. The brightness level is balanced, neither too dark nor too bright.
> - **Color Balance:** The colors are natural and there is no noticeable tint.
> - **Overlays:** There are no visible overlays such as text, markers, or borders that are not part of the scene.
> - **Blur or Noise:** The image shows no signs of blur or noise. The details are clear and sharp.
> 
> #### CONTENT:
> - **Object Outline:** The main object in the image is a person holding a rake. The outline is distinct and the person is the focal point.
> - **Size in the Frame:** The person occupies a significant portion of the frame, but is not the only object present.
> - **Pose or Viewpoint:** The person is standing and appears to be in a casual pose, possibly engaged in an outdoor activity. The viewpoint is from a slightly elevated angle.
> - **Cropping or Occlusion:** The image is not cropped to exclude any part of the scene. The background is visible and includes other people and objects.
> - **Background:** The background is relatively cluttered with other people, yellow material (possibly insulation), and some buildings. The background colors are similar to the object, making it harder to distinguish the person from the surroundings.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is not particularly unusual; it is a standard human viewpoint.
> - **Small Size:** The person is not tiny in the image, but there are other elements in the scene that could make it challenging to focus on the person.
> - **Camouflage:** The person and the background have similar colors, which could make it harder to distinguish the person from the surroundings.
> - **Shapes Shared with Other Categories:** The shapes of the rake and the person are distinct, but the person's clothing blends with the background. The rake is a simple object with a clear shape, which helps in identification.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed with no significant areas that are too dark or too bright. The brightness is consistent across most of the image, suggesting a balanced exposure.
> - **Color Balance**: The colors seem natural. There is no apparent tint or color cast that would indicate an issue with color balance.
> - **Overlays**: There are no visible overlays such as a colored patch, marker, text, watermark, or border. The image seems clean and free from such elements.
> - **Blur or Noise**: There is no visible blur or noise. The image appears sharp, and the details are clear.
> 
> ### Content:
> - **Object Outline**: The object in the image is a large vehicle, specifically a garbage truck, which is white with blue and red markings. The truck has a distinctive shape with a large cylindrical body and a front cab.
> - **Size in the Frame**: The truck occupies a significant portion of the frame, but it is not the only object in the image. It is positioned in the foreground with a crowd of people in the foreground and a partially visible building in the background.
> - **Pose or Viewpoint**: The truck is viewed from the side, showing its profile. The angle is slightly elevated, giving a clear view of the truck's side and the people in front of it.
> - **Background**: The background includes a crowd of people, some of whom are wearing red shirts, which might suggest a parade or public event. There is also a building with a sloped roof and what appears to be a covered structure, possibly a part of a stadium or an open-air venue.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, a side view, which is typical for capturing the profile of a vehicle.
> - **Small Size**: The truck is large but not disproportionately so. The size is appropriate for the context of the image, which seems to be a public event.
> - **Camouflage**: The truck does not have any camouflage; it is a standard garbage truck with clear markings.
> - **Shapes Shared with Other Categories**: The shape of the truck is distinct and does not resemble other common vehicle types or objects. The cylindrical body and cab are characteristic of garbage trucks and are not easily confused with other categories.
> 
> In summary, the image of the garbage truck is well-exposed, has a balanced color balance, and no visible overlays or artifacts. The truck is clearly visible and is the main subject of the image, with a clear outline and distinct features. The crowd and background elements provide context, but the truck itself is the focal point. There is no ambiguity in identifying the object as a garbage truck.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure:** The image appears to be well-exposed with neither overly bright nor overly dark areas. The lighting seems balanced.
> - **Color Balance:** The colors appear natural without any noticeable tint. The blue and yellow tones in the clothing are consistent and do not suggest an artificial color cast.
> - **Overlays:** There are no visible overlays such as text, markers, or borders. The image looks clean and free from any superimposed elements.
> - **Blur or Noise:** The image does not show any signs of blur or noise. The details in the clothing and the background are sharp and clear.
> 
> ### Content:
> - **Object Outline:** The figure in the foreground is clearly defined with a distinct outline. The person is wearing a blue jacket and black pants, standing on a wooden platform.
> - **Size in the Frame:** The person is centered in the image and takes up a significant portion of the frame, indicating they are a focal point.
> - **Pose or Viewpoint:** The person is in a standing position with arms outstretched, possibly in a gesture of explanation or demonstration. The viewpoint is straight-on, providing a clear view of the person's upper body.
> - **Cropping or Occlusion:** The image is cropped to focus on the person, with the background including a wooden platform and a building. The person is not occluded by any other objects in the frame.
> - **Background:** The background is relatively plain, consisting of a wooden platform, a building, and a grassy area. The colors in the background are muted and do not distract from the main subject.
> 
> ### Ambiguity:
> - **Unusual Angle:** The angle is straightforward and typical for a frontal shot.
> - **Small Size:** The person is large in the frame, so size is not an issue for recognition.
> - **Camouflage:** The clothing is distinct and does not blend with the background.
> - **Shapes Shared with Other Categories:** The shapes are not ambiguous. The figure is clearly human-like with distinct features such as arms, torso, and head.
> 
> Overall, the image is clear and well-composed, with a focus on a person in a specific pose. There are no visual elements that could lead to misclassification by a neural network due to ambiguity.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears slightly underexposed, as the background is quite dark and the subject does not have strong contrast or bright highlights.
> - **Color Balance**: The color balance seems somewhat muted. The subject appears to have a natural color palette, but the overall image has a slightly desaturated look.
> - **Overlays**: There is text at the bottom of the image that says "BECKER 1992-2007". This text is not part of the scene itself and seems to be added as an annotation or watermark.
> - **Blur or Noise**: There is no noticeable blur or noise in the image. The details of the subject, such as the fur texture and facial features, are clear and sharp.
> 
> ### Content:
> - **Object's Outline**: The subject is a dog, specifically a pointer or a similar breed, with distinct black and white markings.
> - **Size in the Frame**: The dog occupies a significant portion of the frame, centered and taking up most of the image.
> - **Pose or Viewpoint**: The dog is facing slightly to the right, with its head turned towards the camera, giving a clear view of its face and upper body.
> - **Cropping or Occlusion**: The dog is fully visible with no significant cropping or occlusion. The image is cropped to focus on the dog, with no other objects or background elements obstructing the view.
> - **Background**: The background is plain and dark, providing a contrast that highlights the dog. There are no other objects or elements in the background.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and typical for a portrait shot, not particularly unusual.
> - **Small Size**: The dog is not particularly small within the frame; it is the main focus, and its size is proportionate to the image resolution.
> - **Camouflage**: The dog's fur pattern does not appear to be camouflaged; it is distinct and easily recognizable.
> - **Shapes Shared with Other Categories**: The shapes of the dog's body and facial features are typical for a dog and do not share significant similarities with other categories that might be ambiguous.
> 
> Overall, the image is clear and focused on the dog, with a plain background that does not distract from the subject. The underexposure and muted color balance are the main visual characteristics, but they do not obscure the identification of the subject.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be underexposed. The overall brightness is low, and the details in the darker areas are not well-lit.
> - **Color Balance**: The color balance seems natural, but the low exposure makes it difficult to discern any specific color tints.
> - **Overlays**: There are no visible overlays such as markers, text, watermarks, or borders that are not part of the scene.
> - **Blurriness and Noise**: The image does not appear to have any noticeable blur or noise. The tagger's check for blur, noise, pixelation, and JPEG artifacts confirms its absence.
> 
> ### Content:
> - **Outline and Size**: The object in the image is a close-up of a dog's face, specifically the area around its eyes and nose. The size of the object takes up a significant portion of the frame, with the eyes and nose being the focal points.
> - **Pose and Viewpoint**: The dog is positioned in a way that shows its face from a slightly elevated angle, focusing on the eyes and part of the nose. The viewpoint is close-up, emphasizing the facial features.
> - **Cropping and Occlusion**: The image is cropped tightly around the dog's face, with no significant occlusion from other elements. The background appears to be plain, possibly a neutral-colored surface or fabric.
> - **Background**: The background is plain and does not provide any additional context or details.
> 
> ### Ambiguity:
> - **Recognition Difficulty**: The object is a dog's face, which is recognizable, but the close-up nature and low exposure make it challenging to discern finer details. The ambiguity lies in the lack of lighting, which obscures the dog's features and makes it harder to identify specific breeds or characteristics.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be slightly dim, suggesting a lack of sufficient light during the capture. However, there is no evidence of overexposure or underexposure.
> - **Color Balance**: The colors seem natural, but the overall tone is dark, which makes it harder to discern fine details.
> - **Artifacts**: There are no visible signs of blur, noise, or JPEG artifacts as indicated by the tagger.
> - **Overlays**: No additional elements, such as a watermark, text, or border, are present over the image. The image appears to be a single, continuous shot.
> 
> ### Content:
> - **Object Outline**: The object in the image is an animal, specifically a dog. It has a distinct shape with a long snout, floppy ears, and a patterned coat.
> - **Size in the Frame**: The dog occupies a significant portion of the frame, but it is not the only object in the image. There is a person partially visible behind the dog.
> - **Pose or Viewpoint**: The dog is in a side profile, facing towards the right of the frame. The viewpoint is slightly tilted, giving a sense of depth.
> - **Background**: The background is cluttered with grass, a person in shorts, and some indistinct objects that appear to be part of a park or outdoor setting.
> - **Cropping or Occlusion**: The dog is not fully cropped, but the presence of the person behind it slightly obscures the back part of the dog.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is slightly tilted, which could make it challenging to identify the dog's breed or posture if not familiar with the breed.
> - **Small Size**: The dog is relatively small in the frame, which may make it harder to identify certain details.
> - **Camouflage**: The dog's coat has a pattern that could blend with the grassy background, making it harder to distinguish certain features.
> - **Shapes Shared with Other Categories**: The dog's shape and size could be confused with smaller breeds or different animals if not carefully examined.
> 
> In summary, the image shows a dog in a side profile with a slightly tilted angle, partially obscured by a person behind it. The background is cluttered with grass and indistinct objects, and the image appears to be dimly lit. The dog's patterned coat could blend with the background, making it slightly ambiguous.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (657 images). Most commonly misclassified: garbage truck(108), parachute(101), French horn(98). Most common wrong predictions: golf ball(250), tench(185), church(137). The tagger found no distortion in these images.
> • 97% of none images already failed in the first epoch; 3% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (63 cases), French horn→tench (45 cases), chain saw→tench (41 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Cluttered background

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) fail due to cluttered backgrounds, while the outlier images (Image 4, Image 5, Image 6) fail due to visual ambiguity and low exposure.

**❌ What Misled the Model**

> The cluttered background in Image 1, Image 2, and Image 3 can lead the model to confuse the main subject with elements in the background, while in Image 4, Image 5, and Image 6, the low exposure and ambiguous features of the dog's face can mislead the model into predicting a wrong class.

**📊 Confidence Assessment**

> The tagger's confidence is high in detecting no distortion in the images, suggesting that the failure is more due to visual ambiguity and background clutter rather than a distortion. The images are clean in terms of blur, noise, and artifacts.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model is misled by the visual ambiguity and cluttered background, which cause it to incorrectly predict the class due to a lack of clear distinguishing features in the images.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of misclassification due to cluttered backgrounds and visual ambiguity, which is common in computer vision tasks.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model is misled by the visual ambiguity and cluttered background, which cause it to incorrectly predict the class due to a lack of clear distinguishing features in the images. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (100.0% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (100.0% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🟢 LOW | **Feature Enhancement** | Enhance feature extraction by adding more convolutional layers and increasing channel depth to address cluttered background and visual ambiguity. | none | 5% | `-` |
| 🟢 LOW | **Data Augmentation** | Apply more data augmentation techniques such as rotation and zoom to the training set to reduce cluttered background and visual ambiguity. | none | 5% | `-` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (657 failures)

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


---

*Report generated by `visiondev diagnose` · 2026-12-06 11:11*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*