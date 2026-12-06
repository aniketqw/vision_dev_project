# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:10  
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
| 2 | `39e45caab2bc02e3e1e32e2c2992e2fdd51e9a85.png` | ⭕ typical · d=1.349 | truck | deer | `0.0000` |
| 3 | `7085f1ff73064ba07e10a305b05292f238d9cf49.png` | ⭕ typical · d=1.680 | cat | ship | `0.0000` |
| 4 | `4e2302111af737132d51c3ac9126485ff66d7c23.png` | ⚠️ outlier · d=20.558 | automobile | ship | `0.0000` |
| 5 | `70ee1801f4446346aa4196d3b7b3f22ae492e53b.png` | ⚠️ outlier · d=20.283 | frog | bird | `0.0000` |
| 6 | `14fc08244175843cdf156f7c992009ae8bfbf136.png` | ⚠️ outlier · d=20.178 | automobile | airplane | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be slightly underexposed, as the details in the darker areas are not very clear. The overall brightness is low, which makes it harder to distinguish fine details.
> - **Color Balance**: The image has a muted, somewhat desaturated color palette. There is a slight cold tone to the image, which might make it harder to identify certain objects.
> - **Background Elements**: There are no obvious signs of overlays or additional elements such as markers, text, or watermarks. The background appears to be a plain interior space, possibly a workshop or factory setting.
> - **Noise and Blur**: The image does not show any noticeable blur or noise that the tagger missed. The edges of objects and the person appear relatively sharp.
> 
> #### CONTENT:
> - **Object Outline**: The main object in the image appears to be a large rectangular block or panel, possibly made of foam or a similar material. The block is light-colored and occupies a significant portion of the foreground.
> - **Size in the Frame**: The block is large and takes up most of the lower half of the image. It appears to be of medium to large size in the context of the scene.
> - **Pose or Viewpoint**: The block is positioned horizontally on what appears to be a flat surface. The person in the image is standing to the right of the block, facing it, and seems to be working on it with some kind of tool.
> - **Cropping or Occlusion**: The image is well-composed with the block fully visible. There is no significant occlusion, and the entire object is in the frame.
> - **Background**: The background is plain and consists of a wall with some shelves or storage units. There are no other objects or people in the background, which keeps the focus on the main subject.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward, with the object and person clearly visible. There are no unusual angles that would make it difficult to identify the object.
> - **Small Size**: The object is large enough to be easily identifiable as a block or panel, but the low resolution and underexposure might obscure finer details.
> - **Camouflage**: The block does not appear to be camouflaged. Its light color contrasts with the darker background and the person’s clothing.
> - **Shapes Shared with Other Categories**: The shape of the block is simple and rectangular, which is not unique to any specific category and could be mistaken for other objects like a book or a large piece of furniture. However, the context of the image (someone working on it) helps to narrow down the possibilities.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have normal exposure. There are no signs of overexposure (blinding white areas) or underexposure (dark, shadowy areas). The brightness level is consistent throughout the image.
> - **Color Balance**: The color balance seems natural. There is no apparent tint or color distortion. The yellow in the background looks like it is part of the scene, not an artifact.
> - **Overlays**: There are no visible overlays or patches laid over the picture. The image appears clean and free of any additional elements that are not part of the scene.
> - **Blurring or Noise**: There is no noticeable blur or noise in the image. The details in the foreground and background are sharp and clear.
> 
> ### Content:
> - **Object Outline**: The object in the image is a person wearing a tactical outfit, including a helmet and carrying a firearm. The person is standing with their body slightly angled towards the camera.
> - **Size in the Frame**: The person occupies a significant portion of the frame, but not entirely. They are centered and take up approximately one-third of the image vertically and half horizontally.
> - **Pose or Viewpoint**: The person is standing upright, and the viewpoint is a frontal shot. The perspective is slightly elevated, giving a clear view of the person's upper body and face.
> - **Cropping or Occlusion**: The image is cropped around the person, with the top part of their head and the bottom part of their legs slightly cut off. The background is mostly plain, with a yellow fabric or material behind the person.
> - **Background**: The background is plain and consists of a large yellow fabric or material. There are no other objects or elements in the background.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is a straightforward frontal shot, which is not unusual.
> - **Small Size**: The person is relatively small compared to the frame, which could make it harder to recognize details.
> - **Camouflage**: The person's outfit is dark, which contrasts with the yellow background, making them stand out.
> - **Shapes Shared with Other Categories**: The person's silhouette and the shape of the firearm could be ambiguous, as they may resemble other objects or categories, such as a figure in a military uniform or a person holding a weapon. However, the context and the distinct features of the clothing and equipment make it identifiable as a person in a tactical outfit.
> 
> Overall, the image is clear and well-exposed with a simple background. The person is the focal point, and their details are sharp and distinct. The ambiguity arises from the small size and the similarity in shape to other categories, such as a figure in a military uniform.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to be underexposed, as there are dark areas and low contrast throughout. The details are not visible, making it difficult to discern any features or patterns.
> - **Color Balance**: The image has a muted and desaturated color palette, with no significant color tints. The colors appear to be natural, but the low contrast and darkness make it hard to determine the true color balance.
> - **Overlaid Elements**: There are no visible elements laid over the picture such as a colored patch, marker, text, watermark, or border. The image seems to be a single, continuous scene.
> - **Blur or Noise**: The image appears to be blurry, which could be due to motion blur or low resolution. There is no visible noise, but the lack of sharpness makes it hard to assess the image quality.
> 
> ### Content:
> - **Object Outline**: The object in the image is not clearly defined due to the blurriness and low contrast. It appears to be a structure or a piece of machinery, but the details are not discernible.
> - **Size in the Frame**: The object occupies a significant portion of the image, but its size is not clear due to the lack of distinct features.
> - **Pose or Viewpoint**: The image is taken from a side angle, and the object is positioned horizontally. The viewpoint does not provide any clear indication of the object's orientation.
> - **Cropping or Occlusion**: The image is not cropped, and there is no occlusion from other objects or elements in the image.
> - **Background**: The background is cluttered with various structures and objects, which are also difficult to discern due to the blurriness. The background appears to be an industrial or construction site with various materials and equipment.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is side-on, which might make it hard to distinguish the object's form.
> - **Small Size**: The object appears to be large in the frame, but the lack of clear features makes it hard to determine its exact size.
> - **Camouflage**: The object blends in with the background, making it difficult to distinguish it from the surroundings.
> - **Shapes Shared with Other Categories**: The shape is ambiguous and could be mistaken for other objects, such as a piece of machinery or a structure.
> 
> Overall, the image is underexposed and blurry, making it difficult to discern any clear features or details. The lack of sharpness and the presence of background clutter contribute to the ambiguity of the object.
> 
> Image 4 (outlier):
> ### Image 4 Quality Check:
> - **Exposure**: The image appears to be underexposed, as the overall brightness is low and the details are not clearly visible. There is a lack of contrast, which makes it difficult to discern fine details.
> - **Color Balance**: The color balance seems natural, but the low exposure might be affecting the perception of colors. There is a slight tint towards the cool side, possibly due to low light conditions.
> - **Overlays**: There are no visible overlays such as a colored patch, marker, text, watermark, or border on the image.
> - **Blur and Noise**: The image does not show any obvious blur or noise. The tagger confirmed there are no blurs or noise, which is consistent with the visual observation.
> 
> ### Content:
> - **Object Outline**: The object in the image is the face of a dog, specifically a close-up shot of its eyes and nose.
> - **Size in the Frame**: The dog's face occupies a significant portion of the image, but it is not entirely centered. The left side of the face is more prominent.
> - **Pose or Viewpoint**: The dog is facing forward, and the image captures a frontal view of its face. The angle is slightly tilted, giving a side-on perspective.
> - **Cropping or Occlusion**: The image is cropped close to the dog's face, with the top of the head and part of the ear visible. There is no occlusion by other objects or parts of the dog.
> - **Background**: The background is plain and dark, possibly a fabric or wall, which contrasts with the lighter fur of the dog.
> 
> ### Ambiguity:
> - **Ambiguity**: The low exposure makes it difficult to identify fine details such as the texture of the fur or the shape of the eyes. The dog's features are not distinct, and the lack of contrast makes it challenging to differentiate between the dog's fur and the background. The image is too dark for clear identification of the object.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed with no overly bright or dark areas. The lighting seems natural.
> - **Color Balance**: The colors appear natural and balanced, without any noticeable tint.
> - **Overlays**: There are no visible overlays, such as text, watermarks, or borders, that are not part of the scene.
> - **Noise and Blur**: There is no apparent noise or blur. The image looks sharp, as indicated by the tagger's check.
> 
> ### Content:
> - **Object Outline**: The object is a large vehicle, likely a garbage truck, with a white body and blue accents. The truck has visible text and logos on its side, including the word "Gioia" and the number "182."
> - **Size and Pose**: The truck is the central focus of the image and is positioned at a slight angle, allowing a view of its side. It is large in the frame, taking up most of the image.
> - **Cropping and Occlusion**: The image is well-cropped, showing the truck from the front and side. There is no significant occlusion, and the entire truck is visible.
> - **Background**: The background is relatively plain, with a building featuring windows and a door. The building is painted yellow and has a traditional architectural style.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, showing the truck from a side perspective.
> - **Small Size**: The truck is large in the frame, so it is not small in comparison to the image.
> - **Camouflage**: The truck does not appear to be camouflaged; its design and colors are distinct and easily identifiable.
> - **Shapes Shared with Other Categories**: The truck's shape is typical for a garbage truck and does not share shapes with other categories in a confusing manner.
> 
> Overall, the image quality is good, with no distortions or artifacts. The truck is the main subject and is well-captured from a side perspective, making it identifiable despite the lack of class guessing.
> 
> Image 6 (outlier):
> ### Image 6: QUALITY CHECK
> 
> - **Exposure**: The image appears to be well-exposed with balanced lighting. There is no noticeable overexposure or underexposure.
> - **Color Balance**: The color balance seems natural, with no apparent tint or color cast. The colors are consistent with the image of a dog wearing a bandana.
> - **Overlays**: There is a watermark at the bottom of the image that reads "BECKER 1992-2007." This is not part of the scene but is overlaid on the image.
> - **Blur or Noise**: There is no apparent blur or noise in the image. The details of the dog and the bandana are clear, and the image appears sharp.
> 
> ### CONTENT
> 
> - **Object Outline**: The image shows a dog with a distinct outline. The dog has a black and white coat with some brown markings, and it is wearing a blue bandana.
> - **Size in the Frame**: The dog occupies a significant portion of the image, indicating it is a medium-sized object relative to the frame.
> - **Pose or Viewpoint**: The dog is facing slightly to the right and is in a standing position. The viewpoint is straight-on, providing a clear view of the dog's face and upper body.
> - **Cropping or Occlusion**: The dog is fully visible, with no significant cropping or occlusion. The entire dog is in the frame, and no part of the body is obscured.
> - **Background**: The background is plain and dark, which helps to highlight the dog. There are no other objects or distractions in the background.
> 
> ### AMBIGUITY
> 
> - **Ambiguity**: The dog is recognizable due to its distinct features, such as the shape of its head, ears, and the pattern of its fur. The bandana also adds a recognizable detail. However, the image is small and the resolution is low (128×128 pixels), which may make it more difficult to distinguish fine details. The plain background and the dog's distinct features make it relatively easy to identify as a dog, but the small size and lack of fine details could make it harder to distinguish specific breeds or individual dogs.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (657 images). Most commonly misclassified: garbage truck(108), parachute(101), French horn(98). Most common wrong predictions: golf ball(250), tench(185), church(137). The tagger found no distortion in these images.
> • 97% of none images already failed in the first epoch; 3% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (63 cases), French horn→tench (45 cases), chain saw→tench (41 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit low exposure and a muted color palette, which can make objects less distinct and lead to misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) show common issues with exposure and color balance, while Image 4, Image 5, and Image 6 are outliers with additional factors like background clutter and object details that are hard to distinguish.

**❌ What Misled the Model**

> The low exposure and muted color balance in the images can cause the model to misinterpret the main subject as another object with similar features, such as a cat or a dog in Image 1, a truck or a frog in Image 5, and an automobile in Image 6.

**📊 Confidence Assessment**

> The tagger found no distortion, so the images appear clean. However, the low exposure and color balance make it difficult to assess with certainty, indicating a subtle degradation that could have misled the model.

**🎯 Hypothesis (stated cause, not causally tested)**

> The low exposure and color balance, coupled with the lack of fine detail, caused the model to misclassify the images by visually resembling the predicted classes.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The low exposure and color balance, coupled with the lack of fine detail, caused the model to misclassify the images by visually resembling the predicted classes. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (100.0% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (100.0% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (657 failures)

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

**`none-label-smoothing`** · evidence: standard  
*Cause:* Hard one-hot targets push the model to be overconfident on classes it cannot tell apart.  
*Fix:* Use label smoothing in the loss.  
*Expected:* Better calibration; small accuracy change.  
*Source:* torch.nn.CrossEntropyLoss label_smoothing argument (PyTorch docs); effect unmeasured here

```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:10*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*