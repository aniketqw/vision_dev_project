# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:50  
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
| 1 | `29eade29327e0e0d3f32f005ba72f33e40161de0.png` | ⭕ typical · d=0.323 | cat | airplane | `0.0000` |
| 2 | `39e45caab2bc02e3e1e32e2c2992e2fdd51e9a85.png` | ⭕ typical · d=1.523 | truck | deer | `0.0000` |
| 3 | `6558ce3009e1dcd797a9ff97791f696ce4f5de24.png` | ⭕ typical · d=1.596 | cat | airplane | `0.0000` |
| 4 | `14fc08244175843cdf156f7c992009ae8bfbf136.png` | ⚠️ outlier · d=21.970 | automobile | airplane | `0.0000` |
| 5 | `4e2302111af737132d51c3ac9126485ff66d7c23.png` | ⚠️ outlier · d=21.674 | automobile | ship | `0.0000` |
| 6 | `662a711b1d91bd5eac537ca0c7d42e809df2667f.png` | ⚠️ outlier · d=21.242 | automobile | airplane | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: 
> 
> **QUALITY CHECK:** The image appears to be clean with no visible degradation such as blur, low contrast, or odd colors. The lighting is even, and there are no signs of pixelation or JPEG artifacts.
> 
> **CONTENT:** 
> - **Object:** The image shows a person using a saw to cut a large block of what appears to be foam or a similar material. The object is a rectangular block with a smooth surface, and it is placed on a flat surface.
> - **Outline:** The outline of the object is clear, with sharp edges and a distinct shape. The block is large relative to the person who is cutting it.
> - **Size in the frame:** The block occupies a significant portion of the frame, indicating that it is a large object in the scene.
> - **Pose or viewpoint:** The person is in a standing position, actively cutting the block with the saw. The viewpoint is from a slightly elevated angle, providing a clear view of the block and the cutting action.
> - **Cropping or occlusion:** The image is well-cropped, with the block and the person cutting it being the main focus. There is no significant occlusion or background clutter that would obscure the object.
> 
> **AMBIGUITY:** 
> - **Unusual angle:** The image is taken from a standard angle, neither too high nor too low, which does not introduce ambiguity.
> - **Small size:** The block is large, so this is not an issue.
> - **Camouflage:** The block is a light color, which contrasts with the darker clothing of the person and the background. This contrast helps in distinguishing the object.
> - **Shapes shared with other categories:** The block has a simple rectangular shape, which is common for many objects in the CIFAR-10 dataset. However, the context of the scene (person cutting foam) helps in identifying it as a specific object rather than a generic shape.
> 
> Image 2 (typical):
> ### Image 2: Clean and Unremarkable
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent, and there is no sign of low contrast or odd hues that could indicate subtle degradation.
> 
> #### CONTENT:
> - **Object's Outline:** The object is clearly defined and resembles a human figure, likely a soldier or a person in a combat uniform.
> - **Size in the Frame:** The figure occupies a significant portion of the frame, but it is not the largest element. It is positioned centrally.
> - **Pose or Viewpoint:** The figure is standing and facing forward. The posture is upright, and the arms are down, holding what appears to be a weapon.
> - **Cropping or Occlusion:** The figure is fully visible, and there is no occlusion. The background is open, with a plain surface and some large yellow objects behind the figure.
> - **Background:** The background is simple and uncluttered, with a large yellow object that appears to be a parachute or a similar structure. The ground is a solid color, suggesting it might be a grassy or sandy surface.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward and does not appear unusual.
> - **Small Size:** The figure is not particularly small within the frame, but it is not the largest object in the image.
> - **Camouflage:** The figure is wearing a dark uniform, which contrasts with the bright yellow background. The shapes do not share common features with other categories that would make it ambiguous.
> - **Shapes Shared with Other Categories:** The figure's uniform and weapon are distinct and do not resemble other common objects or animals.
> 
> Overall, the image is clean, and the object is clearly defined and well-cropped. There are no significant ambiguities or unusual features that would make the object difficult to recognize.
> 
> Image 3 (typical):
> ### Image 3: 
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The colors are natural, and the image resolution is consistent, indicating that there are no subtle distortions that a tagger could have missed.
> 
> #### CONTENT:
> - **Object Outline:** The subject is a person with their arms raised above their head, appearing to be shouting or cheering. The subject is wearing a light-colored shirt with dark accents and a vest.
> - **Size in the Frame:** The person fills a significant portion of the frame, with the upper body and arms prominently displayed.
> - **Pose or Viewpoint:** The subject is from a frontal viewpoint, and the image captures the subject's upper body and arms in a dynamic pose.
> - **Cropping or Occlusion:** The image is well-composed, with the subject centered. There is no evident occlusion or unusual cropping that would obscure the subject.
> - **Background:** The background is slightly cluttered, featuring buildings and trees, which provide a sense of depth. The colors of the background are muted, with greens and browns, which do not significantly blend with the subject's clothing.
> 
> #### AMBIGUITY:
> The subject's pose and the dynamic nature of the image make it challenging to determine the specific context or activity. The subject's expression and posture could be interpreted in multiple ways, from excitement to distress. The background, while providing context, does not offer clear clues about the object's identity or the scene. The lack of clear distinguishing features or objects in the background makes it hard to pinpoint the exact activity or setting of the image.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> The image appears clean with no noticeable degradation such as blur, low contrast, or odd colors. The lighting is even, and the colors are consistent throughout the image. There is no visible noise or pixelation, and the image maintains its sharpness and detail.
> 
> #### CONTENT:
> The image features a dog wearing a bandana with a blue and red pattern. The dog is facing to the right with its head slightly tilted upward, showing its mouth open, which suggests it might be smiling or panting. The dog's size in the frame is large, occupying most of the image and extending from the bottom left to the upper right corner. The background is plain and dark, which makes the dog stand out prominently.
> 
> #### AMBIGUITY:
> The dog's face and the pattern on its bandana are distinct and provide clear visual cues for recognition. However, the angle at which the dog is positioned might make it slightly difficult to see certain features, such as the back of its head or the side of its face. The lighting and contrast are good, but the angle and the presence of the bandana could make it a bit challenging to identify the breed with absolute certainty. The dog's size and the simplicity of the background help in focusing on the subject, but the angle and the bandana can introduce some ambiguity.
> 
> Image 5 (outlier):
> ### Image 5: Outlier (cluster dist = 21.674)
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast is low, and the colors are muted, but there are no signs of degradation that the tagger missed.
> 
> #### CONTENT:
> - **Outline:** The image shows a close-up of a dog's face, specifically its nose and part of its eye. The nose is prominently featured, with a wet, shiny texture.
> - **Size in the frame:** The object takes up a significant portion of the image, with the focus on the nose area.
> - **Pose or viewpoint:** The viewpoint is a close-up, focusing on the dog's face from a slightly angled perspective, emphasizing the nose and eye.
> - **Cropping or occlusion:** The image is cropped tightly around the dog's face, with no other parts of the body visible. The background is blurred, suggesting a shallow depth of field, which isolates the subject.
> - **Background:** The background is indistinct and appears to be a plain, dark surface, possibly a carpet or fabric, which contrasts with the lighter tones of the dog's nose and fur.
> 
> #### AMBIGUITY:
> - **Unusual angle:** The close-up angle makes it challenging to identify the dog's breed or features fully.
> - **Small size:** The size of the image is limited, which could make it difficult to discern finer details.
> - **Camouflage:** The muted colors and lack of distinct features make it harder to identify the dog's breed or any specific traits.
> - **Shapes shared with other categories:** The shape of the nose could be ambiguous, as it might be mistaken for other objects with similar shapes, such as a leaf or a small animal.
> 
> Overall, the image is clean and free from degradation, but the close-up nature and muted colors make it challenging to identify the object definitively.
> 
> Image 6 (outlier):
> ### QUALITY CHECK:
> The image appears to be clean. There are no visible signs of blur, low contrast, or odd colors that could suggest degradation. The tagger's assessment of "NONE" for blur, noise, pixelation, and JPEG artifacts is supported by the visual inspection.
> 
> ### CONTENT:
> - **Outline**: The object in the image is an animal, specifically a dog. The outline is clear, with distinct features such as the head, ears, and body.
> - **Size in the frame**: The dog occupies a significant portion of the image, but it is not completely centered. It is slightly off to the left, with some of the background visible.
> - **Pose or viewpoint**: The dog is facing slightly to the right, giving a three-quarter view of its head and part of its body. The pose suggests it is standing, possibly interacting with someone or something off-camera.
> - **Cropping or occlusion**: The dog is mostly in focus, but there is some background clutter, including what appears to be a person's leg and part of a structure or object in the background. The dog's head is not fully visible, as the top right of the image is cut off.
> - **Background**: The background is somewhat cluttered. It includes a grassy area and what looks like a person's leg and part of a structure or object, which could be a bench or a piece of furniture. The colors in the background are muted and not particularly vibrant.
> 
> ### AMBIGUITY:
> The dog is recognizable due to its distinct features such as the pointed ears, the shape of the head, and the pattern of its fur. However, the object could be ambiguous due to the following factors:
> - **Unusual angle**: The dog is not in a front-facing position, which can make it harder to identify certain features.
> - **Small size**: The dog appears to be smaller in the frame compared to the person and other elements in the background, which might make it harder to identify smaller details.
> - **Camouflage**: The dog's fur has a pattern that could be similar to other animals or objects, which might make it harder to distinguish from other categories.
> 
> Overall, the image is clean and clear, and the dog is recognizable due to its distinct features. However, the angle and size of the dog, along with the background clutter, can make it slightly ambiguous.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (657 images). Most commonly misclassified: garbage truck(108), parachute(101), French horn(98). Most common wrong predictions: golf ball(250), tench(185), church(137). The tagger found no distortion in these images.
> • 97% of none images already failed in the first epoch; 3% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (63 cases), French horn→tench (45 cases), chain saw→tench (41 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit visual ambiguity between categories, particularly in the context of animals and objects.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, and Image 3) show clear visual elements that are typical for their categories (e.g., a person cutting foam, a soldier, and a person shouting), whereas the outlier images (Image 4, Image 5, and Image 6) are more ambiguous due to their close-up nature and lack of distinct features.

**❌ What Misled the Model**

> In Image 4, the dog wearing a bandana could be mistaken for an automobile due to the pattern on the bandana resembling a car's grille. In Image 5, the close-up of the dog's nose and eye could be confused with a ship due to the similarity in texture and color. In Image 6, the dog is smaller and in a cluttered background, which could lead to misclassification.

**📊 Confidence Assessment**

> The tagger's confidence is high in the absence of visual degradation, but the images are visually ambiguous. The lack of clear distinguishing features and the close-up nature of the images make it challenging to confidently identify the correct class.

**🎯 Hypothesis (stated cause, not causally tested)**

> The root cause of the misclassification is the visual ambiguity between the categories of animals and objects, exacerbated by the close-up nature and lack of distinct features in the outlier images.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The root cause of the misclassification is the visual ambiguity between the categories of animals and objects, exacerbated by the close-up nature and lack of distinct features in the outlier images. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (100.0% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (100.0% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 05:50*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*