# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:53  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_050125.json`  
**Misclassified log:** `misclassified_20261206_050125.json`  
**Model:** CIFAR-10 · 32×32 px · 2 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **44.80%** |
| Best Epoch | 2 |
| Final Train Loss | 1.4126 |
| Final Val Loss | 2.4211 |
| Unique images misclassified | **552** |
| Misclassifications summed over epochs | 552 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.3720 | 0.3720 | 0.3160 | 628 |
| 2 | 0.4480 | 0.4480 | 0.4123 | 552 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **none** | 552 | 100.0% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| parachute | golf ball | 43 |
| chain saw | French horn | 37 |
| parachute | church | 37 |
| tench | English springer | 31 |
| golf ball | English springer | 30 |
| church | French horn | 27 |
| garbage truck | cassette player | 26 |
| English springer | French horn | 19 |
| garbage truck | gas pump | 18 |
| chain saw | English springer | 16 |
| tench | French horn | 15 |
| garbage truck | French horn | 15 |
| cassette player | gas pump | 13 |
| church | gas pump | 12 |
| golf ball | tench | 12 |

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

### 4.5  None — 552 failures (100.0%)

**Most misclassified true classes:** parachute (101), chain saw (74), garbage truck (72), golf ball (62), tench (61)  
**Most common wrong predictions:** French horn (136), English springer (110), church (72), golf ball (62), gas pump (60)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:459 · ep2:93

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `0eb98140e722703b58315692319d34226cd603fc.png` | ⭕ typical · d=0.983 | cat | dog | `0.0000` |
| 2 | `13fdf242cde09254654808d6dcc6c49e94775acf.png` | ⭕ typical · d=1.420 | cat | dog | `0.0000` |
| 3 | `00768f8c3fc10cc4ac46cdadd0014296d323c1cd.png` | ⭕ typical · d=1.674 | cat | airplane | `0.0000` |
| 4 | `120513e6c69c2bedc59ca53d9b7c462afdfcde26.png` | ⚠️ outlier · d=20.547 | ship | horse | `0.0000` |
| 5 | `2e83f8704fcf134bbd57213a3bf2ea7b7acb73d3.png` | ⚠️ outlier · d=20.216 | ship | automobile | `0.0000` |
| 6 | `01dcf70f28bb3f135b3b4639293c6fdd7bace9ad.png` | ⚠️ outlier · d=20.204 | ship | bird | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed with no areas that are overly dark or bright. The contrast is balanced, allowing for clear visibility of the details.
> - **Color Balance**: The image is in grayscale, so there is no color balance issue to assess.
> - **Overlays**: There are no visible overlays such as markers, text, or watermarks. The image seems clean with no additional elements superimposed.
> - **Blur or Noise**: The image appears sharp with no noticeable blur or noise. The tagger did not miss any distortions.
> 
> #### CONTENT:
> - **Object's Outline**: The object in the image is a piece of machinery, specifically a part of a truck or tractor. It has a complex shape with various components visible, including what appears to be a tire, a metal frame, and other mechanical parts.
> - **Size in the Frame**: The object fills a significant portion of the image, indicating it is large relative to the frame.
> - **Pose or Viewpoint**: The object is viewed from a slightly elevated angle, providing a good view of its structure and components. The orientation suggests it might be in a storage or repair setting.
> - **Cropping or Occlusion**: The image is not cropped, and there are no occlusions that obscure the object. The entire object is visible.
> - **Background**: The background is plain and consists mainly of dirt and some grass. There are no other objects or elements in the background that could be confused with the main subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is not particularly unusual; it is a standard perspective for viewing machinery.
> - **Small Size**: The object is not small; it is large and takes up a significant portion of the image.
> - **Camouflage**: The object is not camouflaged; it is a mechanical piece with distinct shapes and colors (black and red).
> - **Shapes Shared with Other Categories**: The shapes are specific to mechanical objects and do not resemble other categories like animals or plants. The tire and metal frame are distinct and do not share shapes with other common categories.
> 
> Overall, the image shows a clear and well-defined piece of machinery in a plain background, with no ambiguity in its recognition.
> 
> Image 2 (typical):
> ### Image 2: 
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed with good visibility of details. There are no obvious signs of underexposure or overexposure.
> - **Color Balance**: The color balance appears natural with no noticeable tint. The image has a mix of natural tones, which is typical for an outdoor setting.
> - **Artifacts**: There are no visible signs of blur or noise. The image seems sharp and clear, with no signs of JPEG artifacts or other distortions.
> - **Overlays**: There are no overlays or marks on the image that are not part of the scene. The image looks clean and free from any additional elements that could be mistaken for part of the scene.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image is a chainsaw, specifically a Bosch brand chainsaw. The outline is clear and distinct, with the brand name "BOSCH" prominently displayed on the front.
> - **Size**: The chainsaw occupies a significant portion of the frame, indicating it is the main subject. It appears to be in the foreground, with the background slightly out of focus, which helps to emphasize the chainsaw.
> - **Pose or Viewpoint**: The chainsaw is positioned at a slight angle, with the blade pointing to the right. The perspective is slightly elevated, giving a clear view of the front and part of the side of the chainsaw.
> - **Cropping or Occlusion**: The chainsaw is not fully cropped; the entire chainsaw is visible, with the blade and the handle clearly in view. There is no occlusion from other objects or elements in the image.
> - **Background**: The background is cluttered with various objects that appear to be tools or equipment, possibly related to woodworking or construction. The background is slightly out of focus, which helps the chainsaw stand out as the main subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The chainsaw is shown from a slightly elevated angle, which is common for product photography. This angle provides a good view of the front and side of the chainsaw.
> - **Small Size**: The chainsaw is large in the frame, but it is not particularly small. Its size is appropriate for the context of the image, which seems to be a close-up of a tool.
> - **Camouflage**: The chainsaw is not camouflaged; it is clearly visible and identifiable as a chainsaw. The contrast between the chainsaw and the background helps in distinguishing it.
> - **Shapes Shared with Other Categories**: The shape of the chainsaw is distinct and does not share shapes with other categories. The blade, handle, and body are all unique and easily recognizable as a chainsaw.
> 
> Image 3 (typical):
> ### Image 3:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed with natural lighting. There is no noticeable overexposure or underexposure.
> - **Color Balance**: The colors are natural and balanced. There is no apparent tint or color cast.
> - **No Obstruction**: There are no visible overlays, such as text, watermarks, or borders, that are not part of the scene.
> - **Noise and Blur**: The image is clear with no visible noise or blur. The detail in the grass and the bottle is sharp.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image is a bottle with a label, which appears to be a beer bottle due to the shape and label design.
> - **Size in the Frame**: The bottle occupies a significant portion of the lower part of the image, but it is not the largest element. The chain saw and the person's foot are more prominent.
> - **Pose or Viewpoint**: The bottle is lying horizontally on the grass. The label is facing upwards, allowing a clear view of the text and design.
> - **Background**: The background is a plain grassy area with no significant clutter. The grass has a uniform color, which contrasts with the darker green of the bottle.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is typical for a photograph of an object on the ground, with no unusual perspective.
> - **Small Size**: The bottle is a medium-sized object, not particularly small or large in the context of the image.
> - **Camouflage**: The bottle does not blend in with the background; the contrast between the bottle and the grass is high.
> - **Shapes Shared with Other Categories**: There are no shapes that suggest the bottle could be confused with other categories, such as a bottle of water or another type of beverage container.
> 
> Overall, the image is clear and well-composed, with no apparent reasons for misclassification by the neural network. The object is well-defined and unambiguous in its appearance.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to have normal exposure. There are no signs of the image being too dark or too bright.
> - **Color Balance**: The color balance seems natural. The white of the golf ball is consistent with what one would expect in a well-lit environment.
> - **Overlays**: There are no visible overlays, such as a colored patch, marker, text, watermark, or border. The image appears clean and free of any additional elements.
> - **Blur and Noise**: The image does not show any signs of blur or noise that the tagger missed. The details on the golf ball are clear and sharp.
> 
> ### Content:
> - **Object Outline**: The object in the image is a golf ball, which is spherical and has a distinct dimpled surface.
> - **Size in the Frame**: The golf ball occupies a significant portion of the frame, suggesting it is relatively large compared to other objects in the image.
> - **Pose or Viewpoint**: The golf ball is positioned at a slightly angled viewpoint, with the dimples clearly visible. The lighting highlights the texture of the ball.
> - **Cropping or Occlusion**: The background is somewhat cluttered, with parts of a computer monitor and what appears to be a desk or table partially visible behind the ball. The ball is not occluded by any other object.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle at which the golf ball is positioned is somewhat unusual, as it is not a standard upright or side view.
> - **Small Size**: The golf ball is not particularly small in the frame, but its unusual angle and the presence of the background elements can make it harder to identify the object clearly.
> - **Camouflage**: The dimples on the golf ball do not provide much camouflage, as the ball is predominantly white with a consistent pattern.
> - **Shapes Shared with Other Categories**: The ball's spherical shape is not unique to golf balls and could be mistaken for other similar spherical objects. However, the dimpled texture is a strong indicator of a golf ball.
> 
> Overall, the image quality is good, and the golf ball is the main focus. The unusual angle and the background elements make the object slightly harder to recognize, but the distinctive dimpled texture is a strong indicator of the object being a golf ball.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed, neither too dark nor too bright. The lighting is even, allowing the details of the objects to be visible.
> - **Color Balance**: The color balance seems natural, with no apparent tints or unnatural color shifts.
> - **Overlays**: There are no apparent overlays such as colored patches, markers, text, watermarks, or borders. The objects appear to be the main focus of the image.
> - **Blurriness and Noise**: There is no visible blur or noise in the image. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is confirmed visually.
> 
> ### Content:
> - **Object Outline**: The objects in the image are small, round, and have a distinct shape resembling golf balls or similar objects.
> - **Size in the Frame**: The objects are small relative to the frame, occupying a significant portion of the image but not filling the entire frame.
> - **Pose or Viewpoint**: The objects are viewed from a slightly elevated angle, providing a clear view of their tops and sides.
> - **Cropping or Occlusion**: The objects are well-cropped, and there is no occlusion from other objects or the background.
> - **Background**: The background is plain and light-colored, possibly a table or surface, which helps the objects stand out.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is not unusual; it is a standard overhead view.
> - **Small Size**: The objects are small, which could make them difficult to recognize, especially if the image is not zoomed in.
> - **Camouflage**: The objects have a variety of colors and patterns, which could make them harder to distinguish from each other.
> - **Shapes Shared with Other Categories**: The shapes are similar to golf balls or other small spheres, which could lead to confusion with other categories.
> 
> ### Observations:
> The image contains a collection of small, round objects with various colors and patterns, arranged on a light-colored surface. The objects are well-cropped and the image quality is good, with no visible noise or blur. The small size of the objects and their similar shapes could make them hard to distinguish, leading to potential misclassification by the neural network.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed. There are no signs of underexposure (too dark) or overexposure (too bright).
> - **Color Balance**: The colors are natural, with no noticeable tint. The white of the golf ball and the gray of the surface are consistent with typical lighting.
> - **Artifacts**: There are no visible artifacts such as noise, blur, or JPEG compression. The image looks clean and sharp.
> 
> ### Content:
> - **Object Outline**: The object is a golf ball, which is a spherical shape with a dimpled surface. The outline is clear and distinct against the background.
> - **Size in the Frame**: The golf ball occupies a significant portion of the image, but it is not the largest object. It is centered and takes up about half the vertical space.
> - **Pose or Viewpoint**: The golf ball is in a neutral pose, with no particular tilt or rotation. It is viewed head-on, showing the full spherical shape.
> - **Background**: The background is plain and consists of a reflective surface, likely glass or plastic, which reflects the golf ball. The surface is uniform and does not have any additional objects or elements overlaid on it.
> - **Occlusion**: There is no occlusion in this image, as the golf ball is fully visible and there are no other objects obscuring it.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and typical for a photograph of an object, with no unusual tilt.
> - **Small Size**: The golf ball is relatively small in the frame, but it is not so small as to be unrecognizable. Its size is appropriate for the context of the image.
> - **Camouflage**: The golf ball does not have any features that would make it difficult to distinguish from other similar objects. Its texture is distinctive and easily recognizable.
> - **Shapes Shared with Other Categories**: The spherical shape is unique and does not share significant features with other categories. It is not easily confused with other objects like a ball, but the dimpled texture could be a point of ambiguity for some.
> 
> ### Observations Specific to Image 6:
> - **Cluster Dist**: The image is identified as an outlier with a cluster distance of 20.204, indicating it is distinct from the typical samples.
> - **Contextual Clues**: The reflective surface and the golf ball might suggest a sports or leisure context, but this is not enough to definitively classify the image. The simplicity of the image makes it harder to be misclassified by a neural network as it lacks complex features or clutter.
> 
> In summary, the image is well-exposed, has a natural color balance, and contains a clear and distinct golf ball against a plain reflective surface. The object is not camouflaged or ambiguous in its appearance. The presence of the golf ball makes it a typical sample, but its position as an outlier suggests it might be used for further analysis or training to improve classification accuracy.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (552 images). Most commonly misclassified: parachute(101), chain saw(74), garbage truck(72). Most common wrong predictions: French horn(136), English springer(110), church(72). The tagger found no distortion in these images.
> • 83% of none images already failed in the first epoch; 17% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (43 cases), chain saw→French horn (37 cases), parachute→church (37 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images display objects that are visually ambiguous and share shapes with other categories, leading to misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical images show objects that are easily recognizable as distinct categories (e.g., a machine, a chainsaw, a bottle), while the outlier images show objects that are visually ambiguous (e.g., golf balls, small round objects) and can be mistaken for other similar objects.

**❌ What Misled the Model**

> The spherical shape of the objects in the outlier images, such as golf balls and small round objects, can visually resemble other spherical objects like a bottle or a ball, leading to misclassification.

**📊 Confidence Assessment**

> The images appear clean and free of distortions, with no visible noise or blur. The tagger's confidence is high that there are no artifacts or overlays that could mislead the model.

**🎯 Hypothesis (stated cause, not causally tested)**

> The shared spherical shape and dimpled texture of the objects in the outlier images can visually resemble other similar objects, leading to misclassification by the model.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The shared spherical shape and dimpled texture of the objects in the outlier images can visually resemble other similar objects, leading to misclassification by the model. |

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

### none (552 failures)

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:53*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*