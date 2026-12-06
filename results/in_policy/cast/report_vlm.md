# VisionDev Diagnostic Report
**Generated:** 2026-12-06 05:39  
**Method:** distortion tagging, ResNet18 + t-SNE image selection, vision-language analysis (observe, hypothesise, verify, conclude)  
**Training log:** `training_log_20261206_051510.json`  
**Misclassified log:** `misclassified_20261206_051510.json`  
**Model:** CIFAR-10 · 32×32 px · 11 epochs

---

## 1. Training Summary

| Metric | Value |
|--------|-------|
| Best Accuracy | **45.60%** |
| Best Epoch | 9 |
| Final Train Loss | 0.4702 |
| Final Val Loss | 3.7496 |
| Unique images misclassified | **554** |
| Misclassifications summed over epochs | 554 (an image that fails in several epochs counts each time) |

**Epoch progression:**

| Epoch | Accuracy | Overall Acc | F1 | Misclassified |
|-------|----------|-------------|-----|---------------|
| 1 | 0.1420 | 0.1420 | 0.0810 | 858 |
| 2 | 0.2660 | 0.2660 | 0.2072 | 734 |
| 3 | 0.2960 | 0.2960 | 0.2296 | 704 |
| 4 | 0.3140 | 0.3140 | 0.2684 | 686 |
| 5 | 0.3890 | 0.3890 | 0.3372 | 611 |
| 6 | 0.3590 | 0.3590 | 0.2995 | 641 |
| 7 | 0.4130 | 0.4130 | 0.3751 | 587 |
| 8 | 0.3980 | 0.3980 | 0.3374 | 602 |
| 9 | 0.4560 | 0.4560 | 0.4108 | 544 |
| 10 | 0.4070 | 0.4070 | 0.3647 | 593 |
| 11 | 0.4460 | 0.4460 | 0.3943 | 554 |

---

## 2. Failure Distribution by Distortion Type

| Distortion | Failures | % of Total | Avg Distortion Confidence |
|------------|---------|------------|--------------------------|
| **noise** | 1 | 0.2% | 0.7943 |
| **none** | 553 | 99.8% | 0.0000 |

---

## 3. Top Confusion Pairs

| True Class | Predicted Class | Count |
|-----------|----------------|-------|
| parachute | church | 54 |
| English springer | tench | 39 |
| parachute | golf ball | 36 |
| French horn | tench | 33 |
| golf ball | tench | 32 |
| chain saw | tench | 29 |
| chain saw | garbage truck | 23 |
| cassette player | garbage truck | 19 |
| English springer | golf ball | 17 |
| golf ball | church | 16 |
| garbage truck | cassette player | 14 |
| gas pump | church | 14 |
| chain saw | cassette player | 13 |
| tench | garbage truck | 11 |
| tench | golf ball | 11 |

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

### 4.4  Noise — 1 failures (0.2%)

**Most misclassified true classes:** French horn (1)  
**Most common wrong predictions:** tench (1)  
**Avg distortion confidence:** 0.7943  
**Epoch an image first failed:** ep1:1

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `517240b685fcba5fe57bffad82a8ad1be4130159.png` | ⭕ typical · d=0.000 | dog | airplane | `0.7943` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Noise Tagged Image
> 
> #### Artifacts:
> - The image appears highly pixelated and distorted, with no discernible features or patterns that would typically be associated with a noise artifact.
> - The pixelation is consistent throughout the image, with no specific region exhibiting more degradation than others.
> 
> #### Surviving Structure:
> - There are no surviving color blobs, silhouette outlines, or spatial layout that can be identified.
> - The dominant hue is a dark gray, which is uniform across the entire image.
> 
> #### Most Degraded:
> - The entire image is equally degraded with no particular region standing out as more affected than others.
> - The image lacks any recognizable structure or detail that could be associated with a specific feature or object.
> 
> ### Conclusion:
> The image is heavily pixelated and lacks any identifiable structure or detail. The level of degradation is uniform across the entire image, and no specific region shows more degradation than others. The image does not exhibit any noise artifacts but rather a complete loss of visual information.

#### 🔧 Verification Tool Results

> • Noise accounts for 0.2% of all failures (1 images). Most commonly misclassified: French horn(1). Most common wrong predictions: tench(1). Avg distortion classifier confidence: 0.7943.
> • 100% of noise images already failed in the first epoch; 0% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for noise: French horn→tench (1 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The image is heavily pixelated and lacks any identifiable structure or detail. The level of degradation is uniform across the entire image, and no specific region shows more degradation than others.

**⭕↔⚠️  Typical vs Outlier**

> The typical image is heavily pixelated and lacks any identifiable structure or detail, similar to the outlier image.

**❌ What Misled the Model**

> The pixelation and the abstract shape of the image may have resembled a stylized airplane or a cluster of abstract lines that could be misinterpreted as an airplane.

**📊 Confidence Assessment**

> The distortion is obvious at 32×32 resolution, as the entire image is heavily pixelated and lacks any identifiable structure or detail.

**🎯 Hypothesis (stated cause, not causally tested)**

> The uniform and heavy pixelation of the image caused the neural network to misclassify it as an airplane due to the abstract and stylized lines resembling an airplane.

### 4.5  None — 553 failures (99.8%)

**Most misclassified true classes:** parachute (101), chain saw (81), French horn (80), English springer (72), golf ball (56)  
**Most common wrong predictions:** tench (156), church (121), garbage truck (89), golf ball (86), cassette player (58)  
**Avg distortion confidence:** 0.0000  
**Epoch an image first failed:** ep1:511 · ep2:19 · ep3:5 · ep4:1 · ep5:4 · ep7:1 · ep8:1 · ep9:2 · ep10:4 · ep11:5

**Images analysed (after semantic deduplication):**

| # | File | Role | True | Predicted | Dist. Conf. |
|---|------|------|------|-----------|-------------|
| 1 | `78b42750055ba27dec8e155ba1d072b77ab99915.png` | ⭕ typical · d=0.735 | dog | bird | `0.0000` |
| 2 | `31dc2472faf2db9c0f8b3a900bd8cdf4bd9089a9.png` | ⭕ typical · d=1.184 | dog | airplane | `0.0000` |
| 3 | `02620350d1dd413a9a4564afc26f2173d78441ed.png` | ⭕ typical · d=2.296 | cat | frog | `0.0000` |
| 4 | `6404cac6ddaa3b2ea248de08634c43009bc8ac9d.png` | ⚠️ outlier · d=23.568 | automobile | airplane | `0.0000` |
| 5 | `3f6dbf57f97bd20efbdeb19d935c656ac6f9146b.png` | ⚠️ outlier · d=22.812 | automobile | airplane | `0.0000` |
| 6 | `513773b6033e6ea03a7627860997e3cbb8b52c3c.png` | ⚠️ outlier · d=22.632 | automobile | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1:
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The contrast is good, and the colors are distinct, with no signs of low contrast or unusual color shifts that might have been missed by the tagger.
> 
> #### CONTENT:
> - **Object Outline:** The image shows a person holding a trumpet. The outline of the trumpet is clear, with the person's silhouette visible against the background.
> - **Size in the Frame:** The person and the trumpet take up a significant portion of the frame, indicating that the subject is central and occupies a substantial area.
> - **Pose or Viewpoint:** The person is in a standing position, holding the trumpet with both hands, and appears to be playing or presenting it. The viewpoint is from the front, capturing the full profile of the trumpet and the person's upper body.
> - **Cropping or Occlusion:** The image is well-cropped, with no significant occlusion. The background is clear and does not obscure the subject.
> - **Background:** The background appears to be a plain sky, which is a solid, light blue color. There is no clutter or other objects in the background that could obscure the subject.
> 
> #### AMBIGUITY:
> The object is not ambiguous due to unusual angles or small size. The trumpet is clearly visible, and the silhouette of the person is distinct. However, the image does not provide enough detail to definitively identify the specific type of trumpet or the person's identity.
> 
> Image 2 (typical):
> ### Quality Check:
> The image appears clean with no visible degradation such as blur, low contrast, or odd colors. The pixelation and JPEG artifacts are also absent, which aligns with the tagger's findings.
> 
> ### Content:
> The image shows a musical instrument, specifically a clarinet, inside an open case. The clarinet is positioned diagonally within the frame, with its bell pointing towards the upper right corner. The instrument is placed on a surface that appears to be a light blue background. The case is open, revealing the clarinet and its bell. The case itself is dark-colored, likely black or dark gray, with a soft texture that suggests it is padded. The background is plain and light blue, with no other objects or distractions.
> 
> ### Ambiguity:
> The object is not ambiguous due to its distinct shape and the context of the case. However, the small size of the object in the frame might make it harder to identify the clarinet from a distance or in a cluttered environment. The instrument's shape, with its long cylindrical body and bell, is quite characteristic and can help in identification. The open case further helps in recognizing the object as a musical instrument, though a more detailed view might be needed to confirm the exact type of instrument.
> 
> In summary, the image is clear and free from degradation, making the object easily recognizable. The size and context of the image, along with the distinct shape of the clarinet, contribute to its clarity.
> 
> Image 3 (typical):
> ### Image 3: Clean and High-Quality Image
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and there is no noticeable low contrast.
> 
> #### CONTENT:
> - **Outline:** The object in the image is a black power tool, likely a chainsaw, with a visible cord extending from it.
> - **Size in the frame:** The chainsaw is medium-sized, taking up a significant portion of the image but not dominating it entirely.
> - **Pose or viewpoint:** The chainsaw is positioned on the ground, with the handle pointing upwards and the blade facing to the right. The image is taken from a slightly elevated angle, providing a clear view of the tool.
> - **Cropping or occlusion:** The image is cropped to focus on the chainsaw, with no significant occlusions. The background includes some orange fabric and what appears to be a white container, but these are not obscuring the chainsaw.
> - **Background:** The background is cluttered, with some greenery and what looks like a piece of orange fabric and a white container. The ground appears to be a mix of dirt and possibly some snow or a light-colored surface.
> 
> #### AMBIGUITY:
> The chainsaw is not ambiguous in terms of its outline or shape. The object is recognizable as a chainsaw due to its distinct shape, handle, and cord. The presence of the cord and the overall structure make it clear what the object is. However, the background clutter could potentially make it harder to immediately identify the object if the image were smaller or the background was more uniform. The chainsaw's size and placement in the frame do not present any unusual angles or sizes that would make it difficult to recognize.
> 
> Image 4 (outlier):
> ### Image 4: Outlier
> 
> #### Quality Check:
> The image appears clean with no visible distortions such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent and the contrast is adequate, suggesting no degradation that could cause misclassification. The image looks sharp and well-defined.
> 
> #### Content:
> - **Outline:** The image shows a dog with distinct features such as long ears, a white face with black spots, and a black body. The dog's pose is sitting or crouching, with its body facing slightly towards the right.
> - **Size:** The dog occupies a significant portion of the frame but is not overly large. It is centered in the image, allowing for a clear view of its features.
> - **Pose or Viewpoint:** The dog is in a seated position, which provides a good view of its face and body. The angle is slightly above and to the side, giving a three-quarter view.
> - **Cropping or Occlusion:** The dog is fully visible, with no parts of its body or features obscured. The cropping is centered around the dog, ensuring all relevant details are captured.
> - **Background:** The background consists of a grassy surface, which is uniform and does not contain any clutter. The grass is a consistent shade of green, providing a clear contrast to the black and white fur of the dog.
> 
> #### Ambiguity:
> - **Unusual Angle:** The angle of the shot is straightforward, providing a clear view of the dog.
> - **Small Size:** The dog is not tiny, but it is not a large image either. This size can be a factor in misclassification if the neural network is not trained to handle smaller objects.
> - **Camouflage:** The dog's fur has a distinct pattern with black and white colors, which is not easily confused with other categories. However, the black spots on the face could potentially be mistaken for another object from a distance or under certain lighting conditions.
> - **Shapes Shared with Other Categories:** The dog's shape is recognizable and not easily confused with other categories like a bird or a car. However, the subtle details, such as the facial features and the pattern on the fur, can make it challenging for a neural network to distinguish the dog from other similar-looking animals.
> 
> Overall, the image is clean and well-captured, with the dog clearly visible against a simple background. The potential ambiguity lies in the small size of the dog, which could be a factor in misclassification if the neural network is not trained to handle smaller objects effectively.
> 
> Image 5 (outlier):
> ### Image 5
> 
> #### QUALITY CHECK:
> The image appears clean with no visible degradation such as blur, low contrast, or noise. The colors are consistent and there are no signs of pixelation or JPEG artifacts, as indicated by the distortion tagger.
> 
> #### CONTENT:
> The object in the frame is a dog wearing a yellow floral headband and a black jacket with white stripes. The dog's face is prominently featured in the center of the image, and it has long, floppy ears. The dog is sitting, and its body occupies a significant portion of the frame, extending from the bottom left to the center-right. The dog's pose is relaxed, with its head slightly tilted, and its eyes are looking directly at the camera.
> 
> The background is relatively plain, with a reddish-brown surface that appears to be a floor or a table. There are no other objects in the background, and the surface is smooth without any significant texture or clutter.
> 
> #### AMBIGUITY:
> The dog is the only object in the image, and its features are distinct and well-defined. The yellow floral headband and black jacket with white stripes make the dog visually distinct and easy to identify. The dog's relaxed pose and the direct gaze make it easy to recognize as a dog. There is no ambiguity in the image regarding the object being classified.
> 
> Image 6 (outlier):
> ### Image 6: Outlier (cluster dist = 22.632)
> 
> #### QUALITY CHECK:
> - The image appears clean with no visible degradation such as blur, noise, pixelation, or JPEG artifacts. The colors are consistent, and the contrast is high, making it easy to distinguish the subjects.
> 
> #### CONTENT:
> - The image features two dogs, likely spaniels, positioned side by side in a portrait orientation.
> - The dogs are the central focus, with their heads and upper bodies prominently displayed.
> - The size of the dogs in the frame is medium, occupying a significant portion of the image.
> - The pose is frontal, with the dogs looking directly at the viewer.
> - The cropping is tight around the dogs, with no visible background clutter. The background is a plain, dark blue, which contrasts sharply with the dogs' fur, making them stand out.
> 
> #### AMBIGUITY:
> - The dogs have distinct features that make them recognizable as animals, but the similarity in shape and coloration between the two dogs might cause some ambiguity.
> - The size and positioning of the dogs make them the primary subjects, but the lack of distinct background or additional elements could make it harder to determine their specific breeds or differentiate between them.
> - The blue background does not provide any additional context or clues to aid in identification.

#### 🔧 Verification Tool Results

> • None accounts for 99.8% of all failures (553 images). Most commonly misclassified: parachute(101), chain saw(81), French horn(80). Most common wrong predictions: tench(156), church(121), garbage truck(89). The tagger found no distortion in these images.
> • 92% of none images already failed in the first epoch; 8% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: parachute→church (54 cases), English springer→tench (39 cases), parachute→golf ball (36 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images contain objects that are visually similar in shape and color, leading to confusion for the model. The trumpet, clarinet, chainsaw, and dogs all have distinct shapes but can be mistaken due to their size and context.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 2, Image 3) do not show the same ambiguity as the outlier images (Image 4, Image 5, Image 6). The typical images have objects with clear, distinct features that are less likely to be confused with other categories, whereas the outliers have objects that are more visually similar and can be mistaken for other classes.

**❌ What Misled the Model**

> The images of the trumpet, clarinet, chainsaw, and dogs all have similar shapes and colors, which can be misleading for the model when the objects are small or the background is simple. The model's classification is likely driven by the size and context of the object rather than its specific features.

**📊 Confidence Assessment**

> The images look clean and free from degradation, which suggests that the tagger's confidence in their assessment is high. The objects are clearly visible, and the lack of noise or artifacts supports the tagger's observation that the images are not distorted.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model misclassifies these images because of the visual ambiguity between the classes due to the similar shapes and colors of the objects, which are not easily distinguished by the model.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | The uniform and heavy pixelation of the image caused the neural network to misclassify it as an airplane due to the abstract and stylized lines resembling an airplane. |
| **none** | The model misclassifies these images because of the visual ambiguity between the classes due to the similar shapes and colors of the objects, which are not easily distinguished by the model. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (99.8% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (99.8% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Rank failures by the model's confidence in its wrong class and review the top ones by eye** | Some of these images are ambiguous or carry a wrong label, which no model change can fix. Rank failures by the model's confidence in its wrong class and review the top ones by eye. | none (99.8% of failures) | Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data. | `none-label-audit` |
| 🟢 LOW | **Use ISONoise (optionally with GaussNoise) in the train pipeline** | Camera-style noise differs statistically from additive Gaussian noise. Use ISONoise (optionally with GaussNoise) in the train pipeline. | noise (0.2% of failures) | Robustness to sensor-style noise. | `noise-iso-albumentations` |
| 🟢 LOW | **Add random Gaussian noise to a fraction of training tensors before Normalize** | Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs. Add random Gaussian noise to a fraction of training tensors before Normalize. | noise (0.2% of failures) | Higher accuracy on noisy inputs; watch clean accuracy for a small drop. | `noise-gaussian-aug` |

---

## 7. Retrieved Fix Cards  _(from the fault → fix knowledge base)_

> Evidence levels: **literature** = source opened and checked, **standard** = common technique, effect not measured here, **hypothesis** = our own reasoning, needs a retrain to confirm.

### none (553 failures)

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

**`none-label-audit`** · evidence: standard  
*Cause:* Some of these images are ambiguous or carry a wrong label, which no model change can fix.  
*Fix:* Rank failures by the model's confidence in its wrong class and review the top ones by eye.  
*Expected:* Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data.  
*Source:* common data-audit practice (high-confidence errors as label-noise suspects); effect unmeasured here

```python
import torch
import torch.nn.functional as F
@torch.no_grad()
def suspect_labels(model, loader, device, top=50):
    model.eval(); rows = []
    for idx, (x, y) in enumerate(loader):
        p = F.softmax(model(x.to(device)), dim=1).cpu()
        conf, pred = p.max(1)
        for j in range(len(y)):
            if pred[j] != y[j]:
                rows.append((conf[j].item(), idx * loader.batch_size + j, y[j].item(), pred[j].item()))
    return sorted(rows, reverse=True)[:top]   # (confidence, dataset index, true, predicted)
```

### noise (1 failures)

**`noise-iso-albumentations`** · evidence: standard  
*Cause:* Camera-style noise differs statistically from additive Gaussian noise.  
*Fix:* Use ISONoise (optionally with GaussNoise) in the train pipeline.  
*Expected:* Robustness to sensor-style noise.  
*Source:* Albumentations docs (explore.albumentations.ai, ISONoise); parameter names vary by version

```python
import albumentations as A
noise_aug = A.OneOf([A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5)), A.GaussNoise()], p=0.3)
```

**`noise-gaussian-aug`** · evidence: standard  
*Cause:* Model relies on high-frequency pixel patterns that noise destroys; never trained on noisy inputs.  
*Fix:* Add random Gaussian noise to a fraction of training tensors before Normalize.  
*Expected:* Higher accuracy on noisy inputs; watch clean accuracy for a small drop.  
*Source:* standard noise augmentation; implementation written here, effect unmeasured

```python
import torch
from torchvision import transforms

class AddGaussianNoise:
    def __init__(self, std_range=(0.02, 0.15), p=0.3):
        self.std_range, self.p = std_range, p
    def __call__(self, x):  # x: float tensor in [0, 1]
        if torch.rand(1).item() > self.p:
            return x
        std = torch.empty(1).uniform_(*self.std_range).item()
        return (x + torch.randn_like(x) * std).clamp(0, 1)

train_tf = transforms.Compose([transforms.ToTensor(), AddGaussianNoise(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
```


---

*Report generated by `visiondev diagnose` · 2026-12-06 05:39*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*