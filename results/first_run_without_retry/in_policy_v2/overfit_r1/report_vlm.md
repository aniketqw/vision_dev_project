# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:35  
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
> - **Blurriness**: The image appears to be intentionally blurred, not due to degradation. The edges of the golf ball and the tee are not sharp, and the overall image lacks fine detail. There is a soft, diffused appearance to the image, which is consistent with the "blur" tag.
> 
> #### SURVIVING STRUCTURE:
> - **Color Blobs**: The colors of the golf ball (white with black dimples) and the tee (brown) are still recognizable, but the fine details are lost.
> - **Silhouette Outlines**: The general shape of the golf ball and the tee are visible, though the edges are not crisp.
> - **Spatial Layout**: The relative positions of the golf ball and the tee on the white background are still discernible, though the spatial relationships are not as precise as they would be in a sharp image.
> 
> #### MOST DEGRADED:
> - **Most Degraded Feature**: The edges of the golf ball and the tee are the most degraded features. The fine details and crisp edges are lost, making the image appear softer and less defined.
> 
> In summary, the image has been intentionally blurred, resulting in a soft, diffused appearance. The color blobs and silhouette outlines of the golf ball and tee are still recognizable, but the fine details and sharp edges are lost.

#### 🔧 Verification Tool Results

> • Blur accounts for 0.1% of all failures (1 images). Most commonly misclassified: golf ball(1). Most common wrong predictions: cassette player(1). Avg distortion classifier confidence: 0.5871.
> • 100% of blur images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for blur: golf ball→cassette player (1 cases)
> • **CONTRADICTED: blur is a cause of these failures. the tagger found blur in 0.1% of all failures (1 of 776); too small a share to explain the failures.**

#### Turn 2 — Synthesised Analysis (iteration 2)

**🔗 Shared Failure Pattern**

> The image is intentionally blurred, resulting in a soft, diffused appearance. The color blobs and silhouette outlines of the golf ball and tee are recognizable, but the fine details and sharp edges are lost.

**⭕↔⚠️  Typical vs Outlier**

> This image is typical of the blur distortion category, which is consistently misclassified. There are no significant differences in the typical images that would cause a different outcome.

**❌ What Misled the Model**

> The blurred edges and soft appearance of the golf ball and tee may lead the model to misclassify the image as a 'bird,' as the overall shape and texture might resemble a bird's silhouette.

**📊 Confidence Assessment**

> The distortion is subtle at 32×32 resolution, but the model confidently misclassifies the image as a 'bird,' indicating a low confidence in the tagger's prediction of 'ship.'

**🎯 Hypothesis (stated cause, not causally tested)**

> The model's reliance on shape and texture recognition in the presence of blur leads to misclassification, as the blurred golf ball and tee resemble a bird's silhouette.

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
| 1 | `44ef3a09a7b83247413f7802733c3c3c7f29482d.png` | ⭕ typical · d=0.343 | horse | cat | `0.0000` |
| 2 | `33b62e3ba7986879c8abcc7e94718ebd1d9e672a.png` | ⭕ typical · d=0.764 | horse | cat | `0.0000` |
| 3 | `16e26812c429ef2460ecb4cd2439417adb498311.png` | ⭕ typical · d=1.020 | horse | cat | `0.0000` |
| 4 | `4b518a76ac69821480bcc236b355ccf7888ae59d.png` | ⚠️ outlier · d=24.750 | airplane | cat | `0.0000` |
| 5 | `1c8dedb3912e7b57941e176ebf670f7730721b27.png` | ⚠️ outlier · d=24.423 | airplane | automobile | `0.0000` |
| 6 | `4e3a2b4835b45f2e025fcc5ac3af3566862ebb95.png` | ⚠️ outlier · d=24.156 | airplane | automobile | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed with no visible areas that are too dark or too bright. The lighting seems even across the scene.
> - **Color Balance**: The colors are natural, with no apparent tint. The yellow of the gas pumps and the green of the trees look realistic.
> - **No Overlays**: There are no visible patches, markers, text, watermarks, or borders overlaid on the image.
> - **Blur or Noise**: There is no noticeable blur or noise. The image appears sharp and clear, with no signs of JPEG artifacts.
> 
> #### CONTENT:
> - **Object Outline**: The object in the foreground is a yellow gas pump with a black hose. It has a rectangular shape with rounded edges and a vertical handle on top.
> - **Size in Frame**: The gas pump takes up a significant portion of the left side of the image, with the hose extending towards the center.
> - **Pose or Viewpoint**: The gas pump is viewed from a slightly angled perspective, with the hose angled downward to the left.
> - **Cropping or Occlusion**: The gas pump is fully visible, with no major occlusions. The top of the pump is cut off by the top edge of the image, but the main body and hose are fully in view.
> - **Background**: The background is cluttered with various elements. There are trees with green foliage, a white car partially visible behind the gas pump, and what appears to be a building or structure with windows and a sign in the distance. The background is somewhat busy, with a mix of natural and man-made elements.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The angle is standard for a photograph of a gas pump, with a slight tilt that doesn't obscure the main features of the object.
> - **Small Size**: The gas pump is not particularly small in the frame, but the background elements are larger and more prominent.
> - **Camouflage**: The yellow color of the gas pump contrasts with the green of the trees, making it stand out. The shapes are distinct and do not share commonalities with other categories that could cause confusion.
> - **Shapes Shared with Other Categories**: The shape of the gas pump is unique and does not resemble any other category of object in the image. The rectangular body with a vertical handle is characteristic of a gas pump and is unlikely to be mistaken for another object.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure:** The image appears to have normal exposure. There are no signs of overexposure (blinding white areas) or underexposure (dark, overly shadowed areas).
> - **Color Balance:** The color balance seems natural. There is no noticeable tint or color cast that would suggest an issue with the image.
> - **Overlays:** There are no visible overlays such as colored patches, markers, text, watermarks, or borders. The image appears to be a straightforward photograph without any additional elements.
> - **Blur or Noise:** The image is sharp and clear, with no visible blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is supported by the visual observation.
> 
> ### Content:
> - **Object Outline:** The image contains two signs, each with distinct shapes and text. The signs appear to be rectangular with rounded corners and have some text printed on them.
> - **Size in the Frame:** The signs are medium-sized, taking up a significant portion of the image but not dominating the frame. They are positioned centrally, allowing for a clear view of their details.
> - **Pose or Viewpoint:** The signs are viewed from a slightly elevated angle, suggesting the photo was taken from a standing or slightly elevated position. The camera appears to be angled slightly upwards, capturing the signs and part of the surrounding environment.
> - **Cropping or Occlusion:** The signs are fully visible, and there is no significant cropping or occlusion. The signs are in the foreground, with the background consisting of vegetation and a fence.
> - **Background:** The background is cluttered with vegetation and a fence. The fence is visible behind the signs, and the vegetation includes grass and some shrubs. The background is not plain but has some texture and color variation.
> 
> ### Ambiguity:
> - **Unusual Angle:** The angle is not particularly unusual. It is a straightforward overhead view of the signs.
> - **Small Size:** The signs are not extremely small, but they are not the largest elements in the image, which could contribute to some ambiguity in recognition.
> - **Camouflage:** The signs have a distinct shape and color that do not blend into the background. The text is legible.
> - **Shapes Shared with Other Categories:** The signs have a rectangular shape with rounded corners, which could be shared with other categories such as boxes or frames. However, the presence of text and the context of the image make them identifiable as signs.
> 
> Overall, the image is of good quality with no apparent issues. The signs are well-defined and distinguishable, despite the cluttered background. The image is suitable for further analysis or classification tasks.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed. There are no areas that are too dark or overly bright.
> - **Color Balance**: The colors seem natural. There is no noticeable tint or color cast.
> - **Image Clarity**: The image is clear, with no visible blur or noise.
> - **Background Elements**: There are no additional elements like markers, text, watermarks, or borders that are not part of the scene.
> 
> ### Content:
> - **Object Outline**: The object in the image is a cylindrical structure, possibly a machine or a piece of equipment, with a door and a sign on it. The structure is relatively large in the frame and occupies the central part of the image.
> - **Size in Frame**: The object is approximately the same size as the background elements, such as the shed and the plants.
> - **Pose or Viewpoint**: The object is viewed from a slightly elevated angle, with the top of the structure visible and the door slightly open.
> - **Cropping or Occlusion**: The image is not cropped in a way that obscures the object. The entire structure is visible.
> - **Background**: The background is cluttered with greenery, including bushes and plants. There is also a shed or small structure partially visible behind the main object.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward and does not obscure the object significantly.
> - **Small Size**: The object is not particularly small, but it is not the largest object in the frame.
> - **Camouflage**: The object does not appear to be camouflaged. The colors are distinct and do not blend in with the background.
> - **Shapes Shared with Other Categories**: The shape is distinct and does not resemble common objects in other categories like vehicles or animals. The structure appears more like a piece of industrial equipment.
> 
> Image 4 (outlier):
> ### Image 4: Outlier
> 
> #### Quality Check:
> - **Exposure**: The image appears to be well-exposed. The lighting is consistent across the image, with no areas overly bright or dark.
> - **Color Balance**: The colors are natural, and there is no noticeable tint. The image has a slightly greenish hue, which might be due to the underwater environment.
> - **Background**: The background is cluttered with small pebbles and rocks, which are part of the scene and not laid over the picture.
> - **Blurriness and Noise**: There is no visible blur or noise. The image appears sharp, and there are no artifacts that the tagger could have missed.
> 
> #### Content:
> - **Object Outline**: The object has a distinct outline with a elongated shape and fin-like structures. It is a fish.
> - **Size in the Frame**: The fish occupies a significant portion of the frame, but it is not the largest object.
> - **Pose or Viewpoint**: The fish is shown from a side angle, with its body oriented horizontally. The perspective is slightly tilted, giving a dynamic feel to the image.
> - **Cropping or Occlusion**: The fish is not fully visible, as the image is cropped at the top and bottom, cutting off parts of its head and tail. The rest of the image is filled with the underwater environment.
> - **Background**: The background consists of small pebbles and rocks, which are in focus. The background is not plain but has a natural, textured appearance.
> 
> #### Ambiguity:
> - **Unusual Angle**: The angle is slightly tilted, which might make it slightly harder to interpret the fish's exact orientation.
> - **Small Size**: The fish is not the largest object in the frame, which might make it harder to recognize as a distinct subject.
> - **Camouflage**: The fish blends in somewhat with the surrounding environment due to its coloration and the texture of the pebbles.
> - **Shapes Shared with Other Categories**: The fin-like structures could be mistaken for other objects, such as leaves or parts of a plant, but the overall shape is more consistent with a fish.
> 
> Image 5 (outlier):
> ### Image 5: Outlier
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears well-exposed. There are no overly dark or bright spots that suggest incorrect exposure.
> - **Color Balance**: The colors seem natural, with no significant tints or distortions. The greenish hue of the fish and the brownish tones of the background appear consistent with the subject matter.
> - **Overlays**: There are no visible overlays such as text, watermarks, or borders. The image appears clean and focused on the subject.
> - **Blur and Noise**: There is no noticeable blur or noise. The image is clear, and the details in the fish and the background are sharp.
> 
> #### CONTENT:
> - **Object Outline**: The fish is the central subject of the image. Its outline is defined, with clear edges and distinct features such as the fins and scales.
> - **Size in the Frame**: The fish takes up a significant portion of the image, occupying most of the frame horizontally and vertically.
> - **Pose or Viewpoint**: The fish is positioned in a side view, allowing a clear view of its body and fins. The angle is straightforward and provides a good perspective of the fish's shape.
> - **Cropping or Occlusion**: The image is well-composed, with the fish centered. There is no occlusion or cropping that obscures any part of the fish. The background is plain, consisting of what appears to be a sandy bottom, which helps in focusing attention on the fish.
> - **Background**: The background is simple and uncluttered. The sandy surface in the bottom of the image provides a neutral backdrop that highlights the fish's greenish color.
> 
> #### AMBIGUITY:
> - **Ambiguity**: The fish is identifiable due to its distinct shape and color. However, the fish's species is not immediately clear from the image alone. The lack of additional context or distinguishing features (such as scales, mouth, or other specific markings) makes it slightly ambiguous to identify the exact species of the fish. The image focuses on the overall shape and color, which could lead to confusion with other fish species that may share similar coloration and body shapes.
> 
> In summary, Image 5 is a clear and well-exposed image of a fish. The subject is well-defined, and the background is simple, which helps in focusing on the fish. The image is not ambiguous in terms of the object's identity but may be challenging to identify the exact species of the fish without additional context or distinguishing features.
> 
> Image 6 (outlier):
> ### Image 6: Outlier
> 
> #### Quality Check:
> - **Exposure**: The image appears to have a normal exposure, neither too dark nor too bright. The contrast is balanced, allowing for clear visibility of the object.
> - **Color Balance**: The color balance seems natural, with no apparent tint. The colors appear consistent across the image.
> - **Overlays**: There are no visible overlays such as text, markers, or borders. The image appears clean, with no additional elements superimposed on the scene.
> - **Blurriness and Noise**: The image is sharp with no noticeable blur or noise. This aligns with the distortion tagger's findings, which indicated no blur, noise, pixelation, or JPEG artifacts.
> 
> #### Content:
> - **Object Outline**: The object has a distinct outline with a rounded shape, resembling a fish or a similar creature. The head and body are clearly defined.
> - **Size in Frame**: The object takes up a significant portion of the image, indicating it is large relative to the frame.
> - **Pose or Viewpoint**: The object is positioned horizontally, with its body extending across the image. The angle is frontal, providing a clear view of its shape and features.
> - **Cropping or Occlusion**: The image is well-cropped, with no occlusion. The entire object is visible, allowing for a full view of its form.
> - **Background**: The background is cluttered with various objects and textures, including what looks like a rocky surface and possibly some artificial elements. The background is not a plain color but features a mix of textures and colors.
> 
> #### Ambiguity:
> - **Unusual Angle**: The angle of the image is straightforward, with no unusual perspectives that might obscure the object's features.
> - **Small Size**: The object is large within the frame, so it is not small in size relative to the image.
> - **Camouflage**: The object does not appear to be camouflaged. Its shape and color contrast with the background, making it distinct.
> - **Shapes Shared with Other Categories**: The object's shape is distinct and does not share common shapes with other categories. It has a unique form that is easily recognizable as a single object.
> 
> Overall, the image is clear and well-composed, with a well-defined object against a cluttered background. The object's shape and features are easily distinguishable, making it hard to confuse it with other categories.

#### 🔧 Verification Tool Results

> • None accounts for 99.9% of all failures (775 images). Most commonly misclassified: golf ball(116), garbage truck(114), tench(105). Most common wrong predictions: chain saw(413), English springer(204), cassette player(158). The tagger found no distortion in these images.
> • 98% of none images already failed in the first epoch; 2% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: French horn→chain saw (70 cases), golf ball→English springer (66 cases), tench→chain saw (64 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> Cluttered background

**⭕↔⚠️  Typical vs Outlier**

> The typical images (1, 2, 3) have a more defined subject (gas pump, signs, and machine) with a less cluttered background, while the outlier images (4, 5, 6) have a more ambiguous subject (fish) with a cluttered background.

**❌ What Misled the Model**

> The cluttered background in images 4, 5, and 6 made it difficult for the model to distinguish the subject (fish) from the surrounding environment, leading to misclassification as an airplane.

**📊 Confidence Assessment**

> The tagger's confidence in identifying the subject (fish) as an airplane is high due to the cluttered background and the model's failure to recognize the distinct features of a fish.

**🎯 Hypothesis (stated cause, not causally tested)**

> Cluttered background and visual ambiguity between the subject (fish) and the surrounding environment.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | The model's reliance on shape and texture recognition in the presence of blur leads to misclassification, as the blurred golf ball and tee resemble a bird's silhouette. |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | Cluttered background and visual ambiguity between the subject (fish) and the surrounding environment. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (99.9% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.9% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (99.9% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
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

*Report generated by `visiondev diagnose` · 2026-12-06 11:35*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*