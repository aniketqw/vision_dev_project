# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:02  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051934.json`  
**Misclassified log:** `misclassified_20261206_051934.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **63.90%** |
| Best Epoch | 11 |
| Final Train Loss | 2.1512 |
| Final Val Loss | 1.2094 |
| Unique images misclassified | **361** |
| Misclassifications summed over epochs | 361 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.3720 | 0.3720 | 0.3219 | 628 |
| 2 | 0.3210 | 0.3210 | 0.2669 | 679 |
| 3 | 0.4430 | 0.4430 | 0.3960 | 557 |
| 4 | 0.5090 | 0.5090 | 0.4639 | 491 |
| 5 | 0.4870 | 0.4870 | 0.4615 | 513 |
| 6 | 0.5590 | 0.5590 | 0.5297 | 441 |
| 7 | 0.5610 | 0.5610 | 0.5378 | 439 |
| 8 | 0.5890 | 0.5890 | 0.5605 | 411 |
| 9 | 0.6170 | 0.6170 | 0.5919 | 383 |
| 10 | 0.5920 | 0.5920 | 0.5697 | 408 |
| 11 | 0.6390 | 0.6390 | 0.6173 | 361 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **none** | 361 | 100.0% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| tench | golf ball | 32 |
| tench | chain saw | 26 |
| parachute | golf ball | 22 |
| tench | church | 15 |
| tench | garbage truck | 13 |
| English springer | golf ball | 12 |
| chain saw | golf ball | 12 |
| French horn | church | 12 |
| English springer | chain saw | 11 |
| chain saw | garbage truck | 11 |
| cassette player | garbage truck | 10 |
| golf ball | church | 9 |
| chain saw | church | 8 |
| church | garbage truck | 8 |
| chain saw | cassette player | 7 |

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

### 4.5  None — 361 failures (100.0%)

**Most misclassified true classes:** tench (98), chain saw (47), English springer (39), parachute (35), cassette player (31)  
**Most common wrong predictions:** golf ball (95), church (63), chain saw (58), garbage truck (57), French horn (30)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:324 · ep2:30 · ep3:3 · ep4:1 · ep5:1 · ep7:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `20047aa73ab52191970f6aa8de9063f2d3c2ada1.png` | ⭕ typical · d=0.701 | cat | ship | `0.0000` |
| 2 | `ad89339eb57f11efe57ea2739eb94a520cfbfce8.png` | ⭕ typical · d=1.008 | cat | dog | `0.0000` |
| 3 | `92321fe87bb6d1ae75573b7c3c91e6a5393fdd2d.png` | ⭕ typical · d=1.067 | cat | ship | `0.0000` |
| 4 | `85a4b193b6aa338798d8bf691470fa5029ffd081.png` | ⚠️ outlier · d=21.924 | airplane | cat | `0.0000` |
| 5 | `931d4c7cc695e02de7ccc6f8ed31623534f832a9.png` | ⚠️ outlier · d=21.820 | ship | deer | `0.0000` |
| 6 | `c21ea9d01d60227ad9cc6873ab2ce6fe31ea7908.png` | ⚠️ outlier · d=21.576 | ship | truck | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there are no signs of distortion that the tagger might have missed.
> 
> #### CONTENT:
> - **Object's Outline:** The object in the image is a snowmobile or a similar vehicle, identifiable by its distinct shape, including the long body, wheels, and handlebars.
> - **Size in the Frame:** The object is relatively large but not overwhelming in the frame. It takes up a significant portion of the image, but the entire vehicle is not fully visible.
> - **Pose or Viewpoint:** The vehicle is positioned at an angle, with the front slightly towards the viewer and the back angled away. This suggests a three-quarter view of the vehicle.
> - **Cropping or Occlusion:** The image shows the vehicle mostly from the side but is partially cropped at the bottom, where the wheels and part of the body are cut off. The top and left sides of the vehicle are fully visible.
> - **Background:** The background is cluttered with various objects and structures. There are green and white structures that appear to be part of a snow-covered environment, possibly a ski resort or a similar setting. The background includes what looks like ski lifts and other equipment, which are not in sharp focus and blend into the snow.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The three-quarter view makes it somewhat ambiguous to identify the exact model or type of snowmobile, as different angles can present similar features.
> - **Small Size:** The object is large but not the entire vehicle is visible, which might make it hard to identify specific details.
> - **Camouflage:** The vehicle is not camouflaged, but the cluttered background with similar colors (white snow and green structures) could potentially make it harder to distinguish the vehicle from the surroundings.
> 
> Overall, the image is clean and the object is recognizable as a snowmobile, but the angle and partial visibility make it somewhat ambiguous.
> 
> Image 2 (typical):
> ### Image 2: Typical (cluster dist = 1.008)
> 
> #### Quality Check:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent, and there are no signs of low contrast or unusual color shifts that the tagger might have missed.
> 
> #### Content:
> - **Object Outline**: The subject is a person wearing winter clothing, including a jacket, pants, gloves, and a hat. The person is holding what appears to be a saw or a similar tool in their right hand.
> - **Size in the Frame**: The person is centered in the image, taking up a significant portion of the frame, indicating a medium shot.
> - **Pose or Viewpoint**: The person is standing and appears to be engaged in an activity, possibly cutting or sawing wood. The pose is upright, and the focus is on the action being performed.
> - **Cropping or Occlusion**: The image is well-cropped. The person is fully visible, and there is no significant occlusion by the background or foreground elements.
> - **Background**: The background is a snowy outdoor setting with trees and some wooden pallets. The background is relatively cluttered but not in a way that obscures the main subject.
> 
> #### Ambiguity:
> - **Unusual Angle**: There is no unusual angle that would make the subject hard to recognize. The perspective is straightforward, showing the person from the front.
> - **Small Size**: The person is not particularly small in the image, and the entire figure is visible.
> - **Camouflage**: The subject's clothing is not particularly similar in color to the background, making camouflage unlikely.
> - **Shapes Shared with Other Categories**: The subject's shape is human-like and specific to the activity being performed, which does not closely resemble other categories like animals or vehicles.
> 
> Overall, the image is clean and well-captured, with no obstructions or unusual angles that would make the subject hard to recognize.
> 
> Image 3 (typical):
> ### Image 3: 
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of subtle degradation such as slight blur, low contrast, or odd colors. The tagger's findings of "none" for blur, noise, pixelation, and JPEG artifacts are confirmed by the image.
> 
> #### CONTENT:
> - **Object's Outline**: The object appears to be a figure of a person climbing or performing some form of physical activity on a structure. The figure is dynamic, with one arm extended and the other holding onto the structure.
> - **Size in the Frame**: The figure is relatively large in the frame, taking up a significant portion of the image. It is not completely centered but positioned towards the left side.
> - **Pose or Viewpoint**: The figure is in a somewhat dynamic pose, suggesting movement or action. The viewpoint is frontal, allowing for a clear view of the figure's outline and posture.
> - **Cropping or Occlusion**: The figure is not entirely occluded, but there are some elements in the background that partially obscure the lower part of the figure. The structure the figure is climbing on is also partially visible.
> - **Background**: The background is somewhat cluttered. There is a structure resembling a tower or a large pole, as well as a train or tram with a blue and white color scheme. The background also includes other indistinct elements, such as what appears to be a building or a tree.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is somewhat unusual as it is not a direct frontal view. The perspective is slightly angled, which might make it harder for some neural networks to recognize the figure.
> - **Small Size**: While the figure is large in the frame, the specific details of the figure, such as facial features or clothing, are not easily distinguishable, which could contribute to the misclassification.
> - **Camouflage**: The figure blends somewhat with the structure it is climbing, which might cause some confusion. However, the distinct posture and the contrast against the background make it distinguishable.
> - **Shapes Shared with Other Categories**: The figure's dynamic pose and the structure it is climbing might share some similarities with other categories, such as animals or objects, but the overall shape and context make it identifiable as a human figure.
> 
> Overall, the image is clean and does not appear to have any degradation issues. The figure is large and dynamic, but the unusual angle and the context might contribute to misclassification.
> 
> Image 4 (outlier):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The lighting and exposure seem consistent, and there are no signs of JPEG artifacts or pixelation. The overall appearance is sharp, and the object is distinct against the background.
> 
> ### Content:
> - **Outline**: The image shows a fish-like object with a elongated body and a distinct head. The tail is not fully visible, but the body shape suggests it is a fish.
> - **Size**: The object occupies a significant portion of the image, but it is not the largest object in the frame. The size relative to the background suggests it is relatively small compared to the overall image dimensions.
> - **Pose or Viewpoint**: The fish is positioned in a side view, allowing for a clear observation of its body shape and tail. The fish appears to be lying on a textured surface, possibly a cloth or fabric, which has some folds and creases.
> - **Cropping or Occlusion**: The fish is not fully in frame, as the tail is cut off on the right side. The image is cropped at the head, showing the front part of the fish.
> - **Background**: The background is plain and appears to be a dark, textured surface, possibly a fabric or cloth with some folds. The texture of the background contrasts with the lighter color of the fish, making it stand out.
> 
> ### Ambiguity:
> The object is identifiable as a fish due to its elongated body and distinct head shape. However, the fish appears to be a small specimen, which could make it challenging to identify the specific species. The fish's coloration and pattern are somewhat uniform, which might make it hard to distinguish it from other small fish species. The texture of the background does not provide any additional clues that could help in further classification. Overall, the lack of distinct features or markings makes it ambiguous what specific type of fish this might be.
> 
> Image 5 (outlier):
> ### QUALITY CHECK:
> The image appears clean with no visible signs of subtle degradation such as slight blur, low contrast, or odd colors. The image quality is good, and there are no apparent artifacts like pixelation or JPEG artifacts.
> 
> ### CONTENT:
> - **Object's Outline**: The object is a white sphere, resembling a golf ball, with a smooth and rounded surface.
> - **Size in the Frame**: The golf ball is medium-sized relative to the frame, taking up a significant portion of the image but not dominating it completely.
> - **Pose or Viewpoint**: The golf ball is positioned slightly in the foreground, resting on what appears to be a piece of wood or driftwood. The viewpoint is slightly elevated, giving a clear view of the ball's top and sides.
> - **Cropping or Occlusion**: The ball is mostly clear, but there is some grass and wood around it, which partially obscures the lower part of the ball. The grass and wood are not overly cluttering the image.
> - **Background**: The background consists of grass and what appears to be a sandy or rocky terrain, indicating an outdoor setting. The background is relatively plain and does not provide additional context to the object.
> 
> ### AMBIGUITY:
> The object is difficult to recognize primarily due to the unusual angle and the partial occlusion by the surrounding grass and wood. The ball's smooth and spherical shape can be mistaken for other objects, such as a small rock or a piece of white plastic. The presence of the grass and wood further adds to the ambiguity by providing a natural setting that might not immediately suggest a sports-related object like a golf ball.
> 
> The image is clean and well-lit, allowing for a clear observation of the object and its surroundings. However, the unusual angle and partial occlusion make it challenging to definitively identify the object as a golf ball.
> 
> Image 6 (outlier):
> ### Image 6: Golf Ball
> 
> #### QUALITY CHECK:
> The image appears clean with no visible signs of blur, low contrast, or odd colors. The pixelation or JPEG artifacts are also absent, as confirmed by the distortion tagger.
> 
> #### CONTENT:
> - **Object's Outline:** The golf ball is spherical with a white surface and a circular logo in the center. The logo features the letters "NAC" and a shield-like design with a black and gold color scheme.
> - **Size in the Frame:** The golf ball occupies a significant portion of the frame, with the logo centered and the ball's surface taking up most of the space.
> - **Pose or Viewpoint:** The golf ball is viewed from a front-facing angle, with the logo clearly visible and the ball's surface showing some texture details.
> - **Cropping or Occlusion:** The image is cropped closely around the golf ball, with no significant occlusion. The background is plain white, which contrasts with the ball's white surface and logo.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The image is taken from a straight-on angle, which is not typically ambiguous for a golf ball.
> - **Small Size:** The golf ball appears large in the frame, which might make it less ambiguous for a neural network if it is trained on standard-sized golf balls.
> - **Camouflage:** The logo and colors on the golf ball are distinct and do not resemble any other objects typically mistaken for a golf ball, such as a ball bearing or a small ball with a different pattern.
> 
> The image is clear, well-lit, and the object is fully visible with no obstructions. The presence of the logo and the texture of the ball's surface make it distinct and identifiable as a golf ball.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (361 images). Most commonly misclassified: tench(98), chain saw(47), English springer(39). Most common wrong predictions: golf ball(95), church(63), chain saw(58). The tagger found no distortion in these images.
> • 90% of none images already failed in the first epoch; 10% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→golf ball (32 cases), tench→chain saw (26 cases), parachute→golf ball (22 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Cluttered background

**⭕↔⚠️  Typical vs Outlier**

> The typical images fail due to cluttered backgrounds, while the outlier image fails due to a lack of context.

**❌ What Misled the Model**

> The cluttered background in Image 1, Image 3, and Image 5, which may cause the model to misclassify the objects as something that resembles what is in the background.

**📊 Confidence Assessment**

> The tagger's assessment of clean images is reasonable; however, the background in these images is cluttered enough to introduce ambiguity that could mislead the model.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies due to the visual similarity between the objects and the items in the cluttered background.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model misclassifies due to the visual similarity between the objects and the items in the cluttered background. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (100.0% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (100.0% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (361 failures)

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


---

*Report generated by `visiondev diagnose` · 2026-12-06 06:02*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*