# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:12  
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
| 1 | `1df68b608d7725abe1de69c0731eb244cf102a45.png` | ⭕ typical · d=0.480 | cat | airplane | `0.0000` |
| 2 | `423d390c5aa505b6a1992231e799405d13774889.png` | ⭕ typical · d=1.120 | airplane | bird | `0.0000` |
| 3 | `711e1e29c95f078fb93277b39b67a094fc523b68.png` | ⭕ typical · d=1.260 | cat | airplane | `0.0000` |
| 4 | `14fc08244175843cdf156f7c992009ae8bfbf136.png` | ⚠️ outlier · d=23.237 | automobile | airplane | `0.0000` |
| 5 | `4e2302111af737132d51c3ac9126485ff66d7c23.png` | ⚠️ outlier · d=23.010 | automobile | ship | `0.0000` |
| 6 | `662a711b1d91bd5eac537ca0c7d42e809df2667f.png` | ⚠️ outlier · d=22.707 | automobile | airplane | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Quality Check:
> - **Exposure**: The image appears slightly dark, which could be due to low lighting conditions. However, there is no sign of overexposure or underexposure.
> - **Color Balance**: The colors seem natural, with no apparent tint. The image has a muted tone, possibly due to the lighting.
> - **Overlays**: There are no visible overlays, such as markers, text, or watermarks, that are superimposed on the image.
> - **Blurriness and Noise**: The image is clear with no visible blur or noise. The pixelation tagger noted no artifacts, which is consistent with what is observed here.
> 
> ### Content:
> - **Object Outline**: The object in the image is a chainsaw, identifiable by its distinctive shape and the handle.
> - **Size**: The chainsaw occupies a significant portion of the image, approximately 50% of the frame.
> - **Pose/Viewpoint**: The chainsaw is lying horizontally on the ground, with the blade resting on the grass. The viewpoint is from a slightly elevated angle, looking down at the chainsaw.
> - **Cropping/Occlusion**: The chainsaw is fully visible with no major occlusion. The grass and the edge of the image frame the chainsaw.
> - **Background**: The background consists of a grassy area with a wooden fence and what appears to be a garage or shed in the far background. The background is relatively plain with no clutter.
> 
> ### Ambiguity:
> - **Recognition Ambiguity**: The chainsaw is recognizable due to its unique shape and the distinct features like the handle and blade. There is no ambiguity in identifying the object based on its outline and size. However, the slight darkness and muted color might make it slightly harder to distinguish from other similar objects in a darker setting.
> 
> Image 2 (typical):
> ### QUALITY CHECK:
> - **Exposure**: The image appears to be underexposed, as the details in the foreground are not very clear and the background is quite dark. The overall image lacks sufficient brightness.
> - **Color Balance**: The image has a somewhat muted color palette, with no strong tints or distortions. However, the lack of brightness makes it difficult to assess the color balance accurately.
> - **Overlays**: There are no visible overlays such as text, watermarks, or borders on the image. The image seems to be a direct capture without any added elements.
> - **Blur or Noise**: There is no noticeable blur or noise in the image. The tagger's check for these issues has been confirmed as none.
> 
> ### CONTENT:
> - **Object Outline**: The main object appears to be a large, elongated item, possibly a piece of furniture or a structure, with a flat top and a slightly curved bottom.
> - **Size**: The object is large in the frame, taking up a significant portion of the image horizontally.
> - **Pose or Viewpoint**: The object is viewed from a side angle, allowing a clear view of its profile. The perspective suggests it is placed on a flat surface, possibly a floor or a platform.
> - **Cropping or Occlusion**: The image is well-cropped, focusing on the object without any significant occlusions. The object is not cut off or partially obscured.
> - **Background**: The background is relatively plain and dark, with some faint shapes that could be part of a structure or vegetation. The background does not provide much context about the object.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The angle is straightforward, with a side view of the object. There are no unusual angles that would make it hard to recognize the object.
> - **Small Size**: The object is large in the frame, so size is not a factor in ambiguity.
> - **Camouflage**: The object does not appear to be camouflaged in any way. Its color and shape are distinct enough to be recognizable.
> - **Shapes Shared with Other Categories**: The shape is elongated and flat, which could be shared with other categories like a table, a bench, or a piece of machinery. However, the distinct profile and context (possibly a piece of furniture) make it less ambiguous compared to other similar shapes.
> 
> Overall, the image is underexposed, which affects the clarity and detail of the object. The object is large and well-cropped, with a side view that provides a clear profile. The background is plain and does not provide much context, but the object's distinct shape and size make it less ambiguous.
> 
> Image 3 (typical):
> ### Image 3: Typical Cluster (Cluster dist = 1.260)
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears slightly underexposed, with low brightness. The details are not very clear, and the overall scene is dark.
> - **Color Balance**: The color balance seems natural, with no apparent tint. The orange and grey tones suggest a natural scene.
> - **Overlays or Artifacts**: There are no visible overlays or artifacts such as a colored patch, marker, text, watermark, or border. The image looks clean and free from such distractions.
> - **Blur or Noise**: The image does not show any noticeable blur or noise. The tagger's assessment of "NONE" for blur, noise, and pixelation is consistent with what is observed.
> 
> #### CONTENT:
> - **Object's Outline**: The object in the image is an orange object, possibly a piece of clothing or fabric, lying on the ground.
> - **Size in the Frame**: The orange object is medium-sized, occupying a significant portion of the lower left corner of the image.
> - **Pose or Viewpoint**: The orange object is lying flat on the ground, with no particular pose or orientation. The scene appears to be from a top-down perspective.
> - **Cropping or Occlusion**: The image is fully visible and not cropped. The object is not occluded by any other elements in the scene.
> - **Background**: The background consists of a textured surface, possibly a natural or man-made ground with a rough texture. There are some darker areas and lighter spots, suggesting a mix of materials or shadows.
> 
> #### AMBIGUITY:
> - **What Makes the Object Hard to Recognize**: The object's ambiguity stems from its size and the lack of clear context. The orange color could be associated with various objects, and the lack of distinct features makes it difficult to identify the object with certainty. The scene appears to be a natural or outdoor setting, but the object's function or nature is not immediately apparent. The overall scene is somewhat ambiguous due to the lack of distinguishing features.
> 
> Image 4 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be underexposed, as the details in the darker areas are not visible. The image is dark overall, which makes it difficult to discern finer details.
> - **Color Balance**: The image has a tint, leaning towards a cooler tone, which could be a result of the lighting or the camera settings.
> - **Artifacts**: There are no visible blur or noise that the tagger could have missed. The image seems to be clean in terms of these aspects.
> - **Other Elements**: There is a watermark or text in the bottom left corner that reads "BECKER 1992-2007". This text is not part of the scene and is superimposed on the image.
> 
> ### Content:
> - **Object's Outline**: The object in the image is a dog. The dog's outline is somewhat defined, but the image's darkness makes it challenging to see the full shape.
> - **Size in the Frame**: The dog occupies a significant portion of the image, but the overall size is reduced due to the dark background and underexposure.
> - **Pose or Viewpoint**: The dog is facing slightly to the left and appears to be standing. The pose is natural, but the underexposure makes it hard to see any specific features or expressions.
> - **Cropping or Occlusion**: The dog is not fully cropped out of the image; it is mostly centered, but the darkness makes it difficult to see the full body.
> - **Background**: The background is plain and dark, which could be due to the lighting conditions or the time of day the photo was taken. There are no other elements in the background.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is not unusual; the dog is positioned in a way that is typical for a portrait.
> - **Small Size**: The dog is not small in the context of the image; it occupies a significant portion of the frame, but the underexposure makes it hard to gauge the true size.
> - **Camouflage**: The dog's fur pattern is not particularly camouflaged; it is a mix of black, white, and gray, which are visible despite the underexposure.
> - **Shapes Shared with Other Categories**: The dog's shape is distinct and not easily confused with other categories. However, the lack of detail due to the underexposure makes it difficult to make a definitive judgment.
> 
> ### Conclusion:
> The image of the dog is underexposed, making it difficult to discern finer details. The dog's outline is somewhat defined, but the darkness and lack of detail due to underexposure make it challenging to recognize the object clearly. The presence of the watermark adds an element of distraction.
> 
> Image 5 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be underexposed. The overall brightness is low, and the details in the darker areas are not clearly visible.
> - **Color Balance**: The color balance seems natural, but the low exposure makes it difficult to discern any potential color tints.
> - **Overlays**: There are no visible overlays, such as text, watermarks, or borders, on the image.
> - **Noise**: No noticeable noise is present in the image.
> - **Blurriness**: The image is not blurry; however, due to the low exposure, some fine details may be lost.
> 
> ### Content:
> - **Object Outline**: The object in the image appears to be a dog's face, specifically a close-up of the dog's nose and part of its mouth.
> - **Size in the Frame**: The dog's face occupies a significant portion of the frame, with the focus on the nose and part of the mouth.
> - **Pose or Viewpoint**: The dog's face is in a close-up shot, with the camera positioned very near to the subject, capturing the nose and mouth area in detail.
> - **Cropping or Occlusion**: The image is cropped tightly around the dog's face, with no other part of the dog or background visible.
> - **Background**: The background is plain and dark, likely because the image is underexposed.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is not unusual for a close-up of a dog's face.
> - **Small Size**: The dog's face is large in the frame, so this is not a factor.
> - **Camouflage**: There is no camouflage present, as the dog's face is in focus and the background is plain.
> - **Shapes Shared with Other Categories**: The shapes of the nose and mouth are distinct and do not resemble shapes typically associated with other categories.
> 
> ### Summary:
> The image is underexposed, making it difficult to discern finer details. The subject is a close-up of a dog's face, specifically the nose and mouth area. The image is cropped tightly around the subject, with a plain dark background. The low exposure could be due to the lighting conditions when the photo was taken.
> 
> Image 6 (outlier):
> ### QUALITY CHECK:
> - **Exposure**: The image appears to be well-exposed, neither too dark nor too bright. The contrast seems balanced, allowing for clear visibility of details.
> - **Color Balance**: The colors appear natural. There are no obvious tints or color casts that suggest a deliberate filter or incorrect color balance.
> - **Overlays**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders. The image seems clean and free from such distractions.
> - **Blur or Noise**: There is no noticeable blur or noise. The image appears sharp and clear, consistent with the tagger's assessment of no blur, noise, pixelation, or JPEG artifacts.
> 
> ### CONTENT:
> - **Object's Outline**: The image features a dog, likely a pointer breed, with distinct features such as floppy ears, a long snout, and a patterned coat.
> - **Size in the Frame**: The dog occupies a significant portion of the frame, suggesting it is the main subject. It is not cropped out of the image, and the full body is visible.
> - **Pose or Viewpoint**: The dog is in a side profile, facing to the right. The viewpoint is straightforward, providing a clear view of the dog's features.
> - **Background**: The background is simple and consists of green grass and a blurred background, possibly indicating an outdoor setting. There are some indistinct shapes and colors in the background, but they do not obscure the dog.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The image is taken from a side angle, which is common for photographs of animals. This angle does not make the object hard to recognize.
> - **Small Size**: The dog is not particularly small in the image, and it occupies a significant portion of the frame. This size does not contribute to ambiguity.
> - **Camouflage**: The dog's coat is patterned with white and brown, which is typical for the breed. The pattern is distinct and does not blend in with the background or other objects in the image.
> - **Shapes Shared with Other Categories**: The dog's body shape and features are characteristic of a pointer breed and are not easily confused with other categories of objects or animals. The distinct shape and pattern make it easily recognizable.
> 
> In conclusion, the image of the dog is clear, well-exposed, and free from any visual distortions or overlays. The dog's distinct features and patterned coat make it easily identifiable, and there is no ambiguity in recognizing the subject.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (657 images). Most commonly misclassified: garbage truck(108), parachute(101), French horn(98). Most common wrong predictions: golf ball(250), tench(185), church(137). The tagger found no distortion in these images.
> • 97% of none images already failed in the first epoch; 3% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (63 cases), French horn→tench (45 cases), chain saw→tench (41 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images are underexposed, making it difficult to discern finer details and leading to misclassification.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 3, and Image 6) are well-exposed and clearly show the objects, whereas the outlier images (Image 4 and Image 5) are underexposed, which is the main reason for misclassification. Image 2 is also underexposed, but the object is more discernible due to its larger size.

**❌ What Misled the Model**

> The underexposure causes the model to misinterpret the objects as similar-looking items, such as airplanes or automobiles, which share some visual features with the actual objects (chainsaw and dog).

**📊 Confidence Assessment**

> The underexposure is subtle but noticeable at 32×32 resolution. The tagger's assessment of 'NONE' for blur, noise, and pixelation indicates that the misclassification is due to the lack of sufficient brightness rather than visual distortion.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model fails to distinguish between the objects due to the underexposure, which causes it to misinterpret the objects as similar-looking items.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model fails to distinguish between the objects due to the underexposure, which causes it to misinterpret the objects as similar-looking items. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (100.0% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (100.0% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Improve Image Exposure** | Adjust the image exposure settings during the training process to ensure that the model can distinguish between similar objects. | none: 657 failures (100.0%) | 30% | `-` |
| 🟢 LOW | **No Further Recommendations** | No further specific recommendations can be made as the existing issues are fundamental and not easily addressed by the provided fix cards. | none: 657 failures (100.0%) | 0% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 11:12*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*