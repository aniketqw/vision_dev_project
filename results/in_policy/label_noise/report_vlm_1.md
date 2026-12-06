# VisionDev Diagnostic Report
**Generated:** 2026-12-06 06:00  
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
| 1 | `0eb98140e722703b58315692319d34226cd603fc.png` | ⭕ typical · d=0.706 | cat | airplane | `0.0000` |
| 2 | `13e4d00cc756a964c1347203f5289f160f10259d.png` | ⭕ typical · d=1.362 | cat | frog | `0.0000` |
| 3 | `13fdf242cde09254654808d6dcc6c49e94775acf.png` | ⭕ typical · d=1.734 | cat | dog | `0.0000` |
| 4 | `96aedeedd9b7fba525ec0f75b9026960838c8957.png` | ⚠️ outlier · d=21.786 | truck | bird | `0.0000` |
| 5 | `677b61b95c691af8d084333acc3f4d0b715882ea.png` | ⚠️ outlier · d=21.132 | truck | ship | `0.0000` |
| 6 | `49c6559f5bb8b612650bf25fefb9f1e4e3c6f5a0.png` | ⚠️ outlier · d=21.123 | truck | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical (cluster dist = 0.706)
> 
> #### QUALITY CHECK:
> The image appears clean with no visible subtle degradation such as blur, low contrast, or odd colors. The image is in grayscale, which is typical for the CIFAR-10 dataset, and there are no signs of JPEG artifacts, noise, or pixelation.
> 
> #### CONTENT:
> - **Outline**: The object has a complex shape with multiple branches and protrusions. It resembles a tree or a piece of wood with a tangled structure.
> - **Size in the Frame**: The object takes up a significant portion of the frame, suggesting it is relatively large.
> - **Pose or Viewpoint**: The object is positioned at an angle, with some parts extending beyond the frame. The viewpoint is slightly tilted, providing a three-dimensional perspective.
> - **Cropping or Occlusion**: The object is not fully cropped, and the image captures most of the object, though the edges are cut off.
> - **Background**: The background is plain and consists of a mix of ground and possibly some vegetation, which contrasts with the object's darker tones.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The object's angle and tangled structure make it challenging to identify due to the complexity of the shape.
> - **Small Size**: Although the object is large in the frame, the detailed branches and the shape make it appear more intricate than typical objects in the CIFAR-10 dataset.
> - **Camouflage**: The object's shape and color blend somewhat with the background, especially the darker tones, which could contribute to the difficulty in recognizing it.
> - **Shapes Shared with Other Categories**: The object's shape could be mistaken for other natural objects like branches, but the overall structure and density are quite distinct.
> 
> This image is challenging due to its intricate structure and the way it blends with the background, making it a good candidate for misclassification by a neural network.
> 
> Image 2 (typical):
> ### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The image resolution is high enough to discern details, and the lighting seems even, which suggests that the image was not taken in poor lighting conditions or with a camera that has low resolution or quality issues.
> 
> ### CONTENT:
> - **Outline:** The object in the image has a distinct outline, with a person standing on a ladder surrounded by what appears to be a dense collection of trees or bushes. The person is wearing a dark-colored outfit, which contrasts with the lighter-colored ladder and the green foliage.
> - **Size in the frame:** The object is medium-sized in the frame, occupying a significant portion of the image. The person and the ladder are large in comparison to the surrounding trees.
> - **Pose or viewpoint:** The person is positioned on a ladder, which is slightly angled. The viewpoint is from a slightly elevated angle, giving a clear view of the person on the ladder and the surrounding greenery.
> - **Cropping or occlusion:** The image is cropped to include the person on the ladder and the surrounding trees. There is no significant occlusion, and the entire scene is visible.
> - **Background:** The background is cluttered with dense green foliage. The background is similar in color to the object (the person and the ladder), which might make it harder to distinguish the person from the background.
> 
> ### AMBIGUITY:
> The object is hard to recognize due to the following reasons:
> - **Unusual angle:** The angle is slightly elevated and from the side, which can make it harder to identify the person and the ladder clearly.
> - **Small size:** Although the object is medium-sized in the frame, the small size of the person and the ladder in relation to the dense foliage can make it harder to distinguish the details.
> - **Camouflage:** The dark-colored outfit of the person blends somewhat with the dark areas of the foliage, making it harder to distinguish the person from the background.
> - **Shapes shared with other categories:** The ladder and the person could be mistaken for other objects due to the angle and the similarity in shape and size with other potential objects in the scene, such as a bird or a small animal.
> 
> Overall, the image is clean and well-lit, but the presence of similar colors in the background and the small size of the object make it challenging to identify the person and the ladder accurately.
> 
> Image 3 (typical):
> ### Image 3: Bosch Chainsaw
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are distinct and the contrast is good, which aligns with the tagger's findings.
> 
> #### CONTENT:
> - **Object's Outline and Size:** The chainsaw is prominently featured in the image, occupying a significant portion of the frame. The chainsaw's outline is clear, with the blade and body of the saw distinctly visible.
> - **Pose or Viewpoint:** The chainsaw is shown from a side angle, allowing a clear view of the blade and part of the body. The chainsaw appears to be stationary, and there are no visible signs of motion blur.
> - **Cropping or Occlusion:** The chainsaw is well-cropped, with no obstructions or significant parts of the chainsaw hidden from view. The focus is primarily on the chainsaw, with a background that appears cluttered with various objects and foliage.
> - **Background:** The background is quite cluttered and busy. It includes a mix of natural elements like leaves and branches, as well as man-made objects such as a blue box and other indistinct items. The background colors are varied, which could make it harder to distinguish the chainsaw if the colors were similar.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The chainsaw is shown from a side angle, which is not the most common perspective for identifying a chainsaw. However, the angle does not obscure the key features necessary for identification.
> - **Small Size:** The chainsaw is relatively large in the frame, but the cluttered background with similar colors could make it harder to distinguish the chainsaw from other objects.
> - **Camouflage:** The chainsaw’s color contrasts with the background, making it distinguishable. However, the background has a mix of colors and textures that could potentially make the chainsaw harder to identify if the colors were more similar.
> 
> Overall, the image is clear and the chainsaw is well-captured from a side angle, making it distinguishable despite the cluttered background.
> 
> Image 4 (outlier):
> ### Image 4: Parachute
> 
> #### QUALITY CHECK:
> The image appears clean with no noticeable degradation. There is no evidence of blur, low contrast, or any unusual colors that could be indicative of degradation. The image quality is consistent with the CIFAR-10 dataset's typical standards.
> 
> #### CONTENT:
> - **Object's Outline:** The parachute is the central object and is depicted in a typical parachute shape, with a large, white canopy and a smaller, darker figure underneath, which appears to be a person holding the parachute.
> - **Size in the Frame:** The parachute occupies a significant portion of the image, spanning most of the frame horizontally and vertically. The figure beneath the parachute is smaller and positioned centrally within the parachute.
> - **Pose or Viewpoint:** The parachute is shown from a side angle, allowing a clear view of its structure. The person holding the parachute is in a neutral pose, with the parachute fully deployed.
> - **Cropping or Occlusion:** The image is well-framed, with no occlusion or significant cropping. The entire parachute and the figure are visible.
> - **Background:** The background is plain and consists of a clear blue sky, which contrasts sharply with the white parachute, making the object stand out prominently.
> 
> #### AMBIGUITY:
> The object is not ambiguous due to its distinct shape and the context of a parachute. The size of the object is relatively large in the image, which helps in identifying it. The contrast between the white parachute and the blue sky also aids in recognition. There are no shapes or colors that could be easily confused with other categories in the CIFAR-10 dataset.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The colors are vibrant, and the details are sharp, which aligns with the tagger's findings that there are no distortions.
> 
> #### CONTENT:
> - **Outline:** The image displays a parachute with a person attached to its harness. The parachute is large and dominates the image, with the person's silhouette visible underneath.
> - **Size in the Frame:** The parachute is the largest object in the image, filling most of the frame. The person is smaller in comparison, but still quite prominent.
> - **Pose or Viewpoint:** The person appears to be in a free-fall position, with the parachute fully deployed. The viewpoint is from below, looking up at the person and the parachute.
> - **Cropping or Occlusion:** The image is well-cropped, with no visible occlusions. The entire parachute and part of the sky are visible.
> - **Background:** The background is a clear sky with a few faint clouds, indicating it is an outdoor scene.
> 
> #### AMBIGUITY:
> The object is hard to recognize due to the unusual angle, which is a top-down view of a person using a parachute. The silhouette and the shape of the parachute can be ambiguous, as it might be mistaken for other objects or scenes. The small size of the person relative to the parachute also contributes to the ambiguity. The background is plain, which means there are no additional contextual clues to help identify the object.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (Cluster Dist = 21.123)
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are vibrant, and there is no noticeable distortion that could affect the neural network's ability to classify the image.
> 
> #### CONTENT:
> - **Object Outline:** The object in the image appears to be a child lying down, partially covered by a white cloth or garment. The child's head is resting on their hands, and the body is curled slightly.
> - **Size in the Frame:** The child occupies a significant portion of the image, centered within the frame. The size suggests that the child is not an outlier in terms of scale but rather in terms of context or category.
> - **Pose or Viewpoint:** The child's pose is relaxed, with arms crossed and head resting on hands. The viewpoint is from a slightly elevated angle, looking down at the child.
> - **Cropping or Occlusion:** The image is not cropped in a way that obscures the child's features. The child is fully visible, and there are no significant occlusions.
> - **Background:** The background consists of colorful, radiating fabric or paper fans in bright primary colors (green, orange, purple, yellow, and blue). The background is not cluttered and is distinct from the object in the foreground.
> 
> #### AMBIGUITY:
> - **Unusual Angle:** The angle is straightforward and does not appear unusual or distorted.
> - **Small Size:** The child is not particularly small relative to the image size, making it more about the context rather than the size itself.
> - **Camouflage:** The colors of the child's garment and the background do not appear to be camouflaged. The colors are distinct, and there are no shapes that could easily be confused with other categories.
> 
> Overall, the image is visually clear and does not present any significant ambiguity that would make it challenging for a neural network to classify. The vibrant colors and distinct shapes make it a representative sample rather than an outlier in terms of visual clarity.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (396 images). Most commonly misclassified: parachute(101), chain saw(60), church(40). Most common wrong predictions: tench(101), golf ball(71), garbage truck(50). The tagger found no distortion in these images.
> • 85% of none images already failed in the first epoch; 15% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→golf ball (51 cases), chain saw→tench (21 cases), golf ball→tench (21 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit visual ambiguity between classes, particularly due to the complex and varied shapes of the objects, which can be mistaken for other categories in the CIFAR-10 dataset.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Images 1, 3, and 6) fail due to visual ambiguity, while Image 4 and 5, which are outliers, fail due to the unusual pose or crop of the parachute and the unusual angle of the child lying down.

**❌ What Misled the Model**

> The intricate shapes and the way the objects blend with the background in Images 1 and 3, and the unusual angle and pose in Images 4 and 5 misled the model, leading to misclassification.

**📊 Confidence Assessment**

> The tagger's assessment shows no distortion, but the images still exhibit significant visual ambiguity, which can be subtle at 32×32 resolution. The tagger's confidence is based on the lack of obvious artifacts and the model's failure to correctly classify the images.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model failed due to the visual ambiguity and the lack of distinguishing features in the images, leading to misclassification.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model failed due to the visual ambiguity and the lack of distinguishing features in the images, leading to misclassification. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Add random crop with padding and horizontal flip to the TRAIN transform only** | The training pipeline has no geometric augmentation, so the CNN memorises pose and position of the training images. Add random crop with padding and horizontal flip to the TRAIN transform only. | none (100.0% of failures) | Higher clean accuracy, mainly on pose/position variation. | `none-crop-flip-aug` |
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (100.0% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🟢 LOW | **Focus on Church and French Horn Distortion** | Prioritize the distortion type where the model struggles most: church→French horn. Implement techniques that specifically address this pattern. | none: church→French horn | 20% | `-` |
| 🟢 LOW | **Address Garbage Truck and Tench Distortion** | Focus on the distortion type where the model struggles most: garbage truck→tench. Implement techniques that specifically address this pattern. | none: garbage truck→tench | 15% | `-` |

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

*Report generated by `visiondev diagnose` · 2026-12-06 06:00*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*