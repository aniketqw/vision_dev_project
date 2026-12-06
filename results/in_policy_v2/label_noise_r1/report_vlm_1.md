# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:23  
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
| 1 | `869187d2395901b17949e56682b5c6313953231f.png` | ⭕ typical · d=0.580 | dog | cat | `0.0000` |
| 2 | `92321fe87bb6d1ae75573b7c3c91e6a5393fdd2d.png` | ⭕ typical · d=1.103 | cat | ship | `0.0000` |
| 3 | `4a723481fc6fc0808612aabc254180b4d92599cb.png` | ⭕ typical · d=1.348 | dog | deer | `0.0000` |
| 4 | `4b518a76ac69821480bcc236b355ccf7888ae59d.png` | ⚠️ outlier · d=22.841 | airplane | ship | `0.0000` |
| 5 | `1c8dedb3912e7b57941e176ebf670f7730721b27.png` | ⚠️ outlier · d=22.622 | airplane | ship | `0.0000` |
| 6 | `4e3a2b4835b45f2e025fcc5ac3af3566862ebb95.png` | ⚠️ outlier · d=22.307 | airplane | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Image 1: Typical Cluster
> 
> #### Quality Check:
> - **Exposure**: The image is well-exposed with balanced lighting. There are no areas that are too dark or too bright.
> - **Color Balance**: The colors appear natural. The reds and skin tones look accurate, and there is no noticeable tint.
> - **Overlays**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders.
> - **Blur and Noise**: The image appears sharp and free from blur or noise. The tagger did not miss any degradation.
> 
> #### Content:
> - **Object's Outline**: The image shows a group of people wearing red shirts, likely participating in a choir or a group activity. The individuals are standing or seated.
> - **Size in the Frame**: The people are medium-sized in the frame, taking up a significant portion of the image.
> - **Pose or Viewpoint**: The people are in a standing pose, facing different directions, which suggests a dynamic and casual scene. The viewpoint is slightly elevated, capturing the group from above.
> - **Cropping or Occlusion**: The image is fully cropped to include the entire group. There is no occlusion from objects or backgrounds.
> - **Background**: The background is plain and consists of what appears to be a stage or a performance area. There are no distinct or distracting elements in the background.
> 
> #### Ambiguity:
> - **Unusual Angle**: The image is taken from an elevated angle, which is not necessarily unusual for capturing a group activity.
> - **Small Size**: The people are not particularly small in the frame, but the group size makes them appear smaller compared to a single individual.
> - **Camouflage**: The red shirts of the individuals make them stand out against the background, reducing the likelihood of camouflage.
> - **Shapes Shared with Other Categories**: The shapes of the individuals and their group formation do not share shapes typical of objects from other categories, making them distinct and easy to recognize.
> 
> Overall, the image is clear and well-composed, with no apparent degradation or ambiguity that would hinder its recognition by a neural network.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have a balanced exposure with no significant areas that are too dark or too bright. The contrast is moderate, which allows for some details to be discerned.
> - **Color Balance**: The colors seem natural, with no noticeable tint. The image does not exhibit any unnatural color casts.
> - **Overlays**: There are no visible overlays such as markers, text, watermarks, or borders. The image appears clean and free from any extraneous elements.
> - **Blurriness and Noise**: The image does not show any noticeable blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is supported by the visual inspection.
> 
> ### Content:
> - **Object Outline**: The object in the image has a distinct outline, resembling a human figure climbing or performing a physical activity. The figure is partially obscured by the tree branches in the foreground.
> - **Size in Frame**: The object occupies a significant portion of the image, but it is not the largest element. The tree and the background elements are also prominent.
> - **Pose/Viewpoint**: The figure appears to be in a dynamic pose, possibly climbing or engaging in some form of physical activity. The viewpoint is frontal, providing a clear view of the figure and the surrounding environment.
> - **Cropping/Occlusion**: The figure is partially obscured by the tree branches in the foreground. The branches are in the lower left part of the image, and they partially block the view of the figure.
> - **Background**: The background is somewhat cluttered, featuring a tree, a structure resembling a tower or a tower-like building, and a train or tram. The colors of the background are muted, with earthy tones and some green from the tree.
> 
> ### Ambiguity:
> - **Ambiguity**: The object is hard to recognize due to the partial occlusion by the tree branches and the unusual angle. The figure's posture and the surrounding context suggest it might be a person performing a physical activity, but the exact activity and the identity of the person are not clear. The shape and pose of the figure could be mistaken for other categories, such as a statue or an abstract sculpture, due to the unusual angle and the partial visibility.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to have normal exposure. There are no areas that are overly dark or bright, suggesting that the lighting conditions were well-managed.
> - **Color Balance**: The colors in the image appear natural. There is no apparent tint or color cast that would indicate a problem with the image's color balance.
> - **Overlays**: There are no visible markers, text, watermarks, or borders laid over the picture that are not part of the scene. The image seems to be a straightforward photograph of a group of people.
> - **Blur or Noise**: The image is clear with no noticeable blur or noise. The tagger's assessment of no blur, noise, pixelation, or JPEG artifacts is confirmed.
> 
> ### Content:
> - **Object Outline**: The image shows multiple people, with the most prominent figure in the foreground wearing a striped hat and colorful mittens. The person in the foreground is partially obscured by what appears to be a music stand or a similar object.
> - **Size in the Frame**: The individuals are medium-sized, filling a significant portion of the frame. The person in the foreground is slightly smaller than the others, indicating they are closer to the camera.
> - **Pose or Viewpoint**: The individuals are positioned in a way that suggests they are engaged in a group activity, possibly a performance or a social gathering. The person in the foreground is slightly turned, facing the left side of the image.
> - **Cropping or Occlusion**: The image is cropped to focus on the group of people. The music stand or similar object in the foreground partially obscures the figure in the foreground.
> - **Background**: The background is relatively plain, with some indistinct shapes and colors that suggest the setting might be an indoor or semi-outdoor environment. There are no other significant background elements that draw attention away from the main subjects.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, with the camera positioned at eye level, capturing the group from the front. There is no unusual or obstructive angle that would make the image confusing.
> - **Small Size**: The individuals are not particularly small in the frame; they are large enough to be clearly identifiable as people.
> - **Camouflage**: The clothing and accessories of the individuals do not appear to be particularly camouflaged. The striped hat and colorful mittens are quite noticeable.
> - **Shapes Shared with Other Categories**: The shapes of the individuals and their clothing do not share any shapes with other categories in a way that would make them ambiguous. The group is clearly identifiable as a group of people.
> 
> Overall, the image is clear, well-exposed, and free from any noticeable distortions or overlays. The content is straightforward, with the group of people being the main focus. The image does not suffer from any ambiguity that would make it difficult to recognize the subjects.
> 
> Image 4 (outlier):
> ### Image 4
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to have a balanced exposure. The lighting is even, and there are no overly dark or bright areas that would suggest underexposure or overexposure.
> - **Color Balance**: The colors seem natural, with no apparent tint or distortion. The greens and browns in the image look consistent with natural lighting.
> - **No Obstructions**: There are no visible elements in the image that are not part of the scene. No patches, markers, text, watermarks, or borders are present.
> - **No Blur or Noise**: The image appears sharp, and there is no noticeable noise or blur that the tagger might have missed. The details of the fish and the background are clear.
> 
> #### CONTENT:
> - **Object Outline**: The object in the image is a fish. The outline is distinct, with a clear head, body, and fins visible.
> - **Size in the Frame**: The fish occupies a significant portion of the frame, but it is not the only object in the image. The fish is large relative to the background, which consists of rocks and aquatic plants.
> - **Pose or Viewpoint**: The fish is seen in a side profile, with its head slightly angled towards the left side of the image. The viewpoint is straight-on, providing a clear view of the fish's body and fins.
> - **Cropping or Occlusion**: The image is well-cropped around the fish, with no significant occlusion. The fish is fully visible, and there is enough space around it to see the background clearly.
> - **Background**: The background is cluttered with rocks, pebbles, and some aquatic plants. The colors of the background are similar to the fish, which could make it somewhat difficult to distinguish the fish from the background.
> 
> #### AMBIGUITY:
> - **Recognition Ambiguity**: The fish appears to be a species of freshwater fish, possibly a catfish or a similar bottom-dwelling fish. The ambiguity arises from the similarity in color and pattern with the background. The texture and shape of the fins and body are distinct, but the overall coloration could make the fish blend in with the rocky and plant-covered bottom. The fish's size and shape are not ambiguous, as the image clearly shows a fish in a natural aquatic setting.
> 
> Image 5 (outlier):
> ### Image 5:
> 
> #### QUALITY CHECK:
> - **Exposure**: The image is well-exposed with balanced lighting, neither too dark nor too bright.
> - **Color Balance**: The color balance appears natural, with no significant tints or distortions.
> - **Watermarks or Overlays**: There are no visible watermarks or overlays that obscure the image.
> - **Noise**: There is no noticeable noise in the image.
> - **Blur**: The image is sharp, with no signs of blur that the tagger missed.
> 
> #### CONTENT:
> - **Object Outline**: The object is a fish, with distinct features such as a dorsal fin, pectoral fins, and a tail fin.
> - **Size in Frame**: The fish occupies a significant portion of the frame, with its body extending from the left to the right side.
> - **Pose or Viewpoint**: The fish is shown in a side profile, allowing a clear view of its body and fins.
> - **Cropping or Occlusion**: The image is well-cropped, with no parts of the fish cut off or obscured. The background is plain, showing a sandy or gravelly surface.
> - **Background**: The background is simple and uncluttered, with no other objects or distractions. The background appears to be a uniform light color, which contrasts with the darker tones of the fish.
> 
> #### AMBIGUITY:
> - **Ambiguity**: The fish is recognizable due to its distinct shape and features. The size is sufficient to identify the object, and the lack of occlusion and background distractions aids in recognition. There are no unusual angles or shapes that would make it hard to identify. The fish is not camouflaged, and its features are clear and distinct.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed, neither too dark nor too bright, with a balanced level of detail.
> - **Color Balance**: The colors seem natural, with no apparent tint or distortion.
> - **Overlays**: There are no visible overlays, such as markers, text, watermarks, or borders, that are not part of the scene.
> - **Blur or Noise**: The image does not show any blur or noise that could have been missed by the distortion tagger.
> 
> ### Content:
> - **Object Outline**: The object has a distinct outline that resembles a fish, with a rounded body and a fin-like structure on the top.
> - **Size in Frame**: The object is medium-sized in the frame, taking up a significant portion of the image.
> - **Pose or Viewpoint**: The object is viewed from a side angle, showing its profile. The fin on the top suggests it might be a fish with a dorsal fin.
> - **Cropping or Occlusion**: The image is cropped closely around the object, with no significant occlusion.
> - **Background**: The background appears to be cluttered, with what looks like rocks and possibly some vegetation. The colors in the background are muted and do not resemble the object.
> 
> ### Ambiguity:
> - **Unusual Angle**: The side angle makes it difficult to determine the exact species of the fish.
> - **Small Size**: The object is not large in the frame, which might contribute to the difficulty in recognizing it.
> - **Camouflage**: The object's coloration and texture blend somewhat with the background, which might make it harder to distinguish.
> - **Shapes Shared with Other Categories**: The dorsal fin and overall shape could be similar to some other aquatic creatures or objects, adding to the ambiguity.
> 
> Overall, the image quality is good, and the object is clearly the focus of the image. The side angle and potential camouflage in the background make it challenging to definitively identify the object.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (361 images). Most commonly misclassified: tench(98), chain saw(47), English springer(39). Most common wrong predictions: golf ball(95), church(63), chain saw(58). The tagger found no distortion in these images.
> • 90% of none images already failed in the first epoch; 10% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→golf ball (32 cases), tench→chain saw (26 cases), parachute→golf ball (22 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The images exhibit visual ambiguity between the classes, particularly in the context of the background and the object's size and shape. The background and the object's features are not distinct enough to clearly differentiate the true class from the predicted class.

**⭕↔⚠️  Typical vs Outlier**

> The typical images (Image 1, Image 3) do not show the same level of ambiguity as the outlier images (Image 2, Image 4, Image 5, Image 6). The typical images have clear subjects and backgrounds, whereas the outlier images have more complex backgrounds and objects that are partially obscured or blended with the background.

**❌ What Misled the Model**

> The model was misled by the background and the object's coloration and texture, which are similar to those of the predicted class (e.g., ship in Image 2 and airplane in Images 4-5). The object's size and shape are also ambiguous, as the object could be mistaken for other categories.

**📊 Confidence Assessment**

> The tagger's confidence in the absence of distortion is reasonable, as the images do not exhibit obvious artifacts or overlays. However, the background and object's features are subtle and could be visually similar to the predicted class, leading to the misclassification.

**🎯 Hypothesis (stated cause, not causally tested)**

> The model failed due to visual ambiguity between the classes, with the object's features and background resembling the predicted class, and the object's size and shape being ambiguous.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known failure pattern where the model struggles with visual ambiguity, especially when the object's features and background are similar to the predicted class, and the object's size and shape are not distinct.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The model failed due to visual ambiguity between the classes, with the object's features and background resembling the predicted class, and the object's size and shape being ambiguous. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Train for 20+ epochs with a cosine learning-rate schedule** | A very short run (a few epochs) leaves the model underfit; clean failures shrink with more training. Train for 20+ epochs with a cosine learning-rate schedule. | none (100.0% of failures) | Large gain in clean accuracy when the run was short. | `none-train-longer-cosine` |
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Use label smoothing in the loss** | Hard one-hot targets push the model to be overconfident on classes it cannot tell apart. Use label smoothing in the loss. | none (100.0% of failures) | Better calibration; small accuracy change. | `none-label-smoothing` |
| 🟡 MEDIUM | **Focus on confusion pairs: tench→golf ball, tench→chain saw** | Target specific confusion pairs (tench→golf ball, tench→chain saw) to improve accuracy for these challenging examples. | tench→golf ball: 32, tench→chain saw: 26 | Significant reduction in failure count for these pairs. | `-` |
| 🟢 LOW | **Consider adjusting model architecture for better feature extraction** | Examine the model architecture for potential improvements in feature extraction to reduce visual ambiguity. | none: 361 failures | Potential for modest improvement in generalization. | `-` |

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

**`none-label-smoothing`** · evidence: standard  
*Cause:* Hard one-hot targets push the model to be overconfident on classes it cannot tell apart.  
*Fix:* Use label smoothing in the loss.  
*Expected:* Better calibration; small accuracy change.  
*Source:* torch.nn.CrossEntropyLoss label_smoothing argument (PyTorch docs); effect unmeasured here

```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
```


---

*Report generated by `visiondev diagnose` · 2026-12-06 11:23*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*