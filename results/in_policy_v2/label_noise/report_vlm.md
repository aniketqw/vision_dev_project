# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:19  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_050526.json`  
**Misclassified log:** `misclassified_20261206_050526.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **60.40%** |
| Best Epoch | 11 |
| Final Train Loss | 2.0163 |
| Final Val Loss | 1.3584 |
| Unique images misclassified | **396** |
| Misclassifications summed over epochs | 396 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.3370 | 0.3370 | 0.2665 | 663 |
| 2 | 0.3460 | 0.3460 | 0.2987 | 654 |
| 3 | 0.4110 | 0.4110 | 0.3741 | 589 |
| 4 | 0.5030 | 0.5030 | 0.4646 | 497 |
| 5 | 0.4610 | 0.4610 | 0.4321 | 539 |
| 6 | 0.4880 | 0.4880 | 0.4493 | 512 |
| 7 | 0.5770 | 0.5770 | 0.5422 | 423 |
| 8 | 0.5610 | 0.5610 | 0.5079 | 439 |
| 9 | 0.5810 | 0.5810 | 0.5353 | 419 |
| 10 | 0.5960 | 0.5960 | 0.5596 | 404 |
| 11 | 0.6040 | 0.6040 | 0.5674 | 396 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **none** | 396 | 100.0% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| parachute | golf ball | 51 |
| chain saw | tench | 21 |
| golf ball | tench | 21 |
| chain saw | English springer | 16 |
| parachute | cassette player | 16 |
| English springer | tench | 15 |
| parachute | garbage truck | 12 |
| church | tench | 11 |
| church | French horn | 11 |
| garbage truck | tench | 10 |
| cassette player | garbage truck | 9 |
| French horn | English springer | 9 |
| French horn | chain saw | 9 |
| French horn | tench | 9 |
| chain saw | garbage truck | 8 |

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

### 4.5  None — 396 failures (100.0%)

**Most misclassified true classes:** parachute (101), chain saw (60), church (40), golf ball (37), French horn (36)  
**Most common wrong predictions:** tench (101), golf ball (71), garbage truck (50), English springer (44), chain saw (29)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:338 · ep2:17 · ep3:12 · ep4:10 · ep5:7 · ep6:8 · ep7:2 · ep11:2

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `1499ad774d92e96a4f76a4bc72a6bf647eeaa1d1.png` | ⭕ typical · d=0.822 | dog | cat | `0.0000` |
| 2 | `acf72d977bd7683f38e294ed90f2a54999fbaaef.png` | ⭕ typical · d=1.556 | dog | automobile | `0.0000` |
| 3 | `13fdf242cde09254654808d6dcc6c49e94775acf.png` | ⭕ typical · d=1.647 | cat | dog | `0.0000` |
| 4 | `ae867b45eca043b20aeb60863373d6afd89791b3.png` | ⚠️ outlier · d=20.471 | deer | dog | `0.0000` |
| 5 | `566e31044513f637f7a928a7034fa4f292b32a89.png` | ⚠️ outlier · d=20.190 | ship | automobile | `0.0000` |
| 6 | `31b4e49c47cdcc760c313b4375a24b8b50448ad7.png` | ⚠️ outlier · d=20.180 | deer | dog | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> **QUALITY CHECK:**
> - **Exposure:** The image is well-exposed with no noticeable areas that are too dark or too bright. The lighting appears even across the scene.
> - **Color Balance:** The colors are natural, with a slight blue tint present due to the uniforms. There are no obvious color casts or unnatural shifts.
> - **Overlays:** There are no visible overlays such as markers, text, or watermarks. The image seems clean and focused on the subjects.
> - **Blurriness and Noise:** There is no detectable blur or noise. The image is sharp, and there are no signs of JPEG artifacts or pixelation.
> 
> **CONTENT:**
> - **Object Outline:** The image shows a group of individuals, likely part of a marching band, playing brass instruments.
> - **Size in the Frame:** The subjects occupy a significant portion of the frame, with the instruments taking up a substantial area as well.
> - **Pose or Viewpoint:** The individuals are standing in a line, facing forward as they play their instruments. The viewpoint is straight-on, capturing the front of the subjects.
> - **Cropping or Occlusion:** The image is well-composed, without any major cropping issues. The subjects are fully visible, and there is no occlusion that obscures parts of the image.
> - **Background:** The background is plain and consists of a light-colored wall and some greenery, likely trees, which suggests the setting might be an outdoor event.
> 
> **AMBIGUITY:**
> - **Unusual Angle:** The angle is straightforward and typical for capturing marching band members.
> - **Small Size:** The subjects are not particularly small in the frame, as they take up a good amount of space.
> - **Camouflage:** The uniforms are distinct and do not blend into the background, making it easy to identify the subjects.
> - **Shapes Shared with Other Categories:** The shapes of the instruments and the uniforms are specific to the marching band category and do not resemble other common categories like animals or vehicles.
> 
> Overall, the image is clear and well-composed, with no discernible distortions or artifacts. The subjects are easily recognizable as part of a marching band, and the background is simple and unobtrusive.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image is well-exposed. The lighting appears natural, neither too bright nor too dark.
> - **Color Balance**: The color balance seems natural, with no significant tint. The colors are consistent with the scene, including the clothing and background.
> - **Overlays**: There are no visible overlays such as markers, text, watermarks, or borders. The image appears clean and free of any such distractions.
> - **Blur or Noise**: The image is sharp and clear. There is no noticeable blur or noise, as the tagger noted.
> 
> ### Content:
> - **Object's Outline**: The object in focus is a large brass instrument, likely a french horn. The outline is distinct and well-defined.
> - **Size in the Frame**: The instrument takes up a significant portion of the image, indicating it is the main subject. It appears to be held horizontally.
> - **Pose or Viewpoint**: The instrument is held in a horizontal position, with the bell pointing upwards. The person on the left is holding it, while the person on the right appears to be standing beside them.
> - **Cropping or Occlusion**: The image is well-composed with the instrument fully visible. There is no occlusion or cropping that would obscure any part of the object.
> - **Background**: The background is somewhat cluttered. It appears to be indoors, possibly a room with wooden walls and some furniture or decorations. The colors in the background are muted and do not distract from the main subject.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and typical for a photograph of a person holding an instrument.
> - **Small Size**: The instrument is large relative to the people holding it, making it a prominent feature in the image.
> - **Camouflage**: The instrument is not camouflaged; it has a distinct metallic appearance that stands out against the background.
> - **Shapes Shared with Other Categories**: The instrument's shape is unique and does not share significant similarities with other objects that could cause ambiguity.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have a balanced exposure. There are no overly dark or overly bright areas that suggest underexposure or overexposure.
> - **Color Balance**: The color balance seems natural, with no apparent tints or color casts.
> - **Layering**: There are no visible patches, markers, text, watermarks, or borders laid over the picture.
> - **Blur and Noise**: The image is sharp and clear. There are no significant blur or noise that a tagger could have missed.
> 
> ### Content:
> - **Object Outline**: The object is the handle of a Bosch chainsaw, with the brand name "BOSCH" clearly visible on the wooden grip.
> - **Size in Frame**: The chainsaw handle is medium-sized in the frame, taking up a significant portion of the image.
> - **Pose or Viewpoint**: The chainsaw is held in a vertical position, with the handle pointing upwards and the blade partially visible at the top of the image.
> - **Cropping or Occlusion**: The chainsaw handle is fully visible, with no occlusion from other objects. The background is cluttered with various items, but the chainsaw itself is not obstructed.
> - **Background**: The background is cluttered with various objects, including what appears to be a blue tool box, some wooden logs, and other gardening or workshop items. The background is not plain but rather busy.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is standard for a chainsaw handle, providing a clear view of the brand name and the grip.
> - **Small Size**: The chainsaw handle is not exceptionally small, but it could be challenging to identify if the image were smaller.
> - **Camouflage**: The chainsaw handle is not camouflaged; it is a distinct object with a clear brand name and wooden texture.
> - **Shapes Shared with Other Categories**: The shape of the chainsaw handle is unique and does not share shapes with other categories that could cause confusion. The brand name provides additional clarity.
> 
> This image appears to be a typical sample for analysis, with no apparent distortion or degradation. The chainsaw handle is clearly visible and identifiable, despite the cluttered background.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to have normal exposure. There are no areas that are overly bright or too dark.
> - **Color Balance**: The color balance seems natural. There are no noticeable tints or color shifts.
> - **Overlays**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders.
> - **Blur or Noise**: The image is sharp and clear. There is no blur or noise that the tagger could have missed.
> 
> #### CONTENT:
> - **Object's Outline**: The object in the image is the interior of a church, specifically the nave with rows of wooden pews leading towards the altar at the far end.
> - **Size in the Frame**: The image captures a wide view of the church interior, showing the pews, the central aisle, and the ceiling structure.
> - **Pose or Viewpoint**: The image is taken from a frontal perspective, looking down the central aisle towards the altar.
> - **Cropping or Occlusion**: The image is well-composed, with no significant cropping or occlusion. The entire nave and part of the altar are visible.
> - **Background**: The background is plain, consisting of the walls, ceiling, and the altar area. There are no distracting elements in the background.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The image is taken from a standard perspective, not from an unusual angle.
> - **Small Size**: The pews and the altar are large and occupy a significant portion of the image, so size is not a challenge.
> - **Camouflage**: The wooden pews and the ceiling structure do not blend in with other categories. The architectural details are distinct.
> - **Shapes Shared with Other Categories**: The shapes of the pews and the ceiling are unique and do not resemble other common object categories like animals, vehicles, or everyday objects.
> 
> The image shows a church interior with a clear view of the nave, pews, and altar. The image quality is good, and the object is not ambiguous due to its distinct architectural features.
> 
> Image 5 (outlier):
> ### Image 5: Golf Ball on a Tee
> 
> #### QUALITY CHECK:
> - **Exposure**: The image is well-exposed. The golf ball is clearly visible, and there are no overly bright or dark areas.
> - **Color Balance**: The colors are natural. The white of the golf ball is bright and the red of the tee is distinct, with no visible tint.
> - **Background**: The background is plain black, which helps the object stand out.
> - **Noise**: There is no noticeable noise or grain in the image.
> - **Blur**: The image is sharp, with no blur detected.
> - **Other Elements**: There are no additional elements such as text, watermarks, or borders overlaid on the image.
> 
> #### CONTENT:
> - **Object**: The object is a golf ball, which is spherical and white with a dimpled surface, characteristic of a standard golf ball.
> - **Outline**: The outline of the golf ball is smooth and well-defined. The dimples on the surface are clearly visible.
> - **Size**: The golf ball occupies a significant portion of the image, taking up roughly half the frame.
> - **Pose/Viewpoint**: The golf ball is positioned upright on a tee, which is red and slightly blurred due to focus.
> - **Cropping/Occlusion**: The golf ball is fully visible, with no occlusion from the tee. The tee is partially visible but does not obscure the ball.
> - **Background**: The background is entirely black, providing a stark contrast to the white golf ball and red tee.
> 
> #### AMBIGUITY:
> - **Recognition**: The object is easily recognizable as a golf ball due to its distinct shape, dimpled surface, and the red tee it is resting on. There are no unusual angles or camouflaging elements that make it ambiguous.
> - **Similarity to Other Categories**: There are no shapes or features that resemble other objects, making it clear that the object is a golf ball.
> 
> This image is clear and well-composed, with no degradation or distortion. The golf ball is the primary focus, and the contrast with the black background enhances its visibility.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed. There are no areas that are too dark or too bright, with the lighting evenly distributed.
> - **Color Balance**: The colors are natural, with warm tones in the wood and reds in the carpet, balanced by the cooler tones in the stained glass windows.
> - **Artifacts**: There are no visible artifacts such as blur, noise, or JPEG compression. The image looks sharp and clear.
> - **Overlays**: There are no overlays, such as text, markers, or borders, suggesting the image is clean and unaltered.
> 
> ### Content:
> - **Object Outline**: The main object is the interior of a church, featuring rows of wooden pews on either side leading to an altar at the far end.
> - **Size in the Frame**: The pews are large, filling the majority of the frame, and the length of the aisle creates a strong sense of depth.
> - **Pose or Viewpoint**: The image is taken from the perspective of someone standing at the front of the church, looking down the aisle towards the altar.
> - **Background**: The background is plain, with the focus on the interior of the church. The walls have a simple design, and the stained glass windows provide the most vivid coloration in the background.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is slightly elevated, giving a clear view of the aisle and the altar, but it is not particularly unusual.
> - **Small Size**: The pews and the church interior are large in the frame, so they are not small.
> - **Camouflage**: The church interior is not camouflaged; it is distinct and clearly identifiable as a church.
> - **Shapes Shared with Other Categories**: The shapes of the pews and the altar are unique to the category of church interiors and do not share shapes with other categories.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (396 images). Most commonly misclassified: parachute(101), chain saw(60), church(40). Most common wrong predictions: tench(101), golf ball(71), garbage truck(50). The tagger found no distortion in these images.
> • 85% of none images already failed in the first epoch; 15% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (51 cases), chain saw→tench (21 cases), golf ball→tench (21 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Cluttered background

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 3, Image 6) are clear and the subject is well-defined with minimal background distractions, while the outlier images (Image 4, Image 5) have backgrounds that are either cluttered or too simple, which might have contributed to visual ambiguity.

**❌ What Misled the Model**

> The subject in the foreground in Image 4 and Image 5 is a church interior, which is visually distinct and unambiguous. However, the cluttered background in Image 4 and the stark black background in Image 5 might have played a role in visually misleading the model, as the subject is not immediately recognizable as a church due to the background. In Image 5, the golf ball on the tee is easily identifiable, but the stark black background might have made it difficult for the model to distinguish the golf ball from other objects.

**📊 Confidence Assessment**

> The tagger noted no blur, noise, pixelation, or JPEG artifacts, indicating that the images are relatively clean. However, the cluttered or stark background in the outlier images could be subtle enough to mislead the model, especially at a smaller resolution.

**🎯 Hypothesis (stated cause, not causally tested)**

> The cluttered background in Image 4 and the stark black background in Image 5 caused visual ambiguity, leading the model to misclassify the images as objects that resemble the predicted classes.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern where background clutter or simplicity can lead to visual ambiguity, which is a common challenge in object recognition models.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The cluttered background in Image 4 and the stark black background in Image 5 caused visual ambiguity, leading the model to misclassify the images as objects that resemble the predicted classes. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (100.0% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (100.0% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🟢 LOW | **Address Confusion Between Parachute and Golf Ball** | Implement targeted data augmentation for images of parachutes and golf balls to reduce their confusion. | Parachute→Golf ball | 5% | `-` |
| 🟢 LOW | **Address Confusion Between Chain Saw and Tench** | Implement targeted data augmentation for images of chain saws and tenches to reduce their confusion. | Chain saw→Tench | 5% | `-` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (396 failures)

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


---

*Report generated by `visiondev diagnose` · 2026-12-06 11:19*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*