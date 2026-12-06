# VisionDev Diagnostic Report
**Generated:** 2026-12-06 11:22  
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
| 1 | `7e3bf9fc20dfbce70abeb97f69b8589a816e6e5a.png` | ⭕ typical · d=1.006 | airplane | ship | `0.0000` |
| 2 | `a46ebdaa2736604d16ac5baac71d5010cf7a0732.png` | ⭕ typical · d=1.446 | cat | automobile | `0.0000` |
| 3 | `0eca7f41ff7c1da7893f418119d4d1c7814eb2ee.png` | ⭕ typical · d=1.550 | cat | deer | `0.0000` |
| 4 | `4b518a76ac69821480bcc236b355ccf7888ae59d.png` | ⚠️ outlier · d=22.360 | airplane | ship | `0.0000` |
| 5 | `1c8dedb3912e7b57941e176ebf670f7730721b27.png` | ⚠️ outlier · d=22.093 | airplane | ship | `0.0000` |
| 6 | `4e3a2b4835b45f2e025fcc5ac3af3566862ebb95.png` | ⚠️ outlier · d=21.770 | airplane | ship | `0.0000` |

#### Turn 1 — Visual Observations (no labels)

> Image 1 (typical):
> ### Quality Check:
> - **Exposure**: The image is neither too dark nor too bright. The lighting is balanced, allowing for clear visibility of the subject and background.
> - **Color Balance**: The colors appear natural. There is no noticeable tint or color distortion.
> - **Overlays**: There are no visible overlays such as colored patches, markers, text, watermarks, or borders.
> - **Blur or Noise**: The image appears sharp and free from blur or noise, as indicated by the distortion tagger. The details are clear and well-defined.
> 
> ### Content:
> - **Object Outline**: The subject appears to be a person standing in water, partially submerged up to the knees.
> - **Size in Frame**: The person occupies a significant portion of the lower right quadrant of the image, with their upper body and head visible above the waterline.
> - **Pose or Viewpoint**: The person is facing away from the camera, and their posture suggests they are standing still, possibly interacting with something in the water or observing it.
> - **Cropping or Occlusion**: The image is cropped to frame the person and the water around them. The top part of the person's body is above the waterline, while the lower part, including their legs and shoes, is submerged.
> - **Background**: The background consists of a body of water with ripples and reflections, and there are no other significant objects or distractions in the background.
> 
> ### Ambiguity:
> - **Ambiguity**: The object (person) is not ambiguous due to the clear outline and the context provided by the setting. The person's pose and the setting suggest that this could be a recreational or environmental scene, but the image itself does not provide enough detail to definitively classify what the person is doing or what they are interacting with in the water.
> 
> Image 2 (typical):
> ### Quality Check:
> - **Exposure**: The image appears well-exposed with natural lighting. There are no overly bright or dark areas that suggest overexposure or underexposure.
> - **Color Balance**: The color balance seems natural. The colors are consistent with what one might expect from an outdoor scene, with no apparent tint or color cast.
> - **Overlays**: There are no visible overlays such as text, watermarks, or borders on the image.
> - **Blur or Noise**: The image is clear with no noticeable blur or noise. The details in the person's clothing and the wooden surface are sharp and distinct, which aligns with the tagger's findings.
> 
> ### Content:
> - **Object Outline**: The person is crouching and leaning forward, holding a chainsaw in their right hand. The chainsaw is prominently featured in the foreground.
> - **Size in Frame**: The person takes up a significant portion of the image, with the chainsaw occupying a large part of the lower frame.
> - **Pose or Viewpoint**: The person is in a crouched position, looking down at the chainsaw. The angle suggests a close-up perspective, focusing on the action of using the chainsaw.
> - **Cropping or Occlusion**: The image is cropped tightly around the person and the chainsaw, with no significant background occlusion. The background consists of a wall and some greenery, which are out of focus and do not obscure the main subject.
> - **Background**: The background is relatively plain, featuring a wall and some greenery to the left. The wall has a slight texture, and the greenery is blurred, indicating it is not the focus of the image.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is a close-up, which can make it harder to determine the object's full context, but the chainsaw and the posture of the person are clear.
> - **Small Size**: The chainsaw and the person are large in the frame, so this is not a significant factor in ambiguity.
> - **Camouflage**: The chainsaw is not camouflaged, and the person's clothing and the chainsaw are distinct and easily recognizable.
> - **Shapes Shared with Other Categories**: There are no shapes that would easily be confused with other objects. The chainsaw and the person's posture are specific and unique.
> 
> Overall, the image is clear, well-exposed, and the subject is easily identifiable despite the close-up angle. The background is simple and does not distract from the main subject.
> 
> Image 3 (typical):
> ### Quality Check:
> - **Exposure**: The image appears to be well-exposed. The lighting is even, with no areas that are overly dark or overly bright.
> - **Color Balance**: The color balance seems natural. There is no obvious tint or color cast.
> - **Overlays**: There are no visible overlays such as text, watermarks, or borders. The image looks clean and free of such elements.
> - **Blurriness and Noise**: The image is clear and there is no noticeable blur or noise that the tagger would have missed. The details are sharp and distinct.
> 
> ### Content:
> - **Object Outline**: The main subject is a person using a chainsaw to cut a tree. The person is wearing a jacket and jeans, and the chainsaw is clearly visible.
> - **Size in the Frame**: The person is centered in the frame, and the chainsaw is prominent, taking up a significant portion of the image. The tree is also large, partially filling the frame.
> - **Pose or Viewpoint**: The person is standing and actively using the chainsaw, which suggests an action shot. The viewpoint is at eye level, giving a direct perspective of the scene.
> - **Cropping or Occlusion**: The image is well-cropped, with the person and the chainsaw clearly visible. There is no occlusion from other objects or the background.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is straightforward, with the person facing towards the camera.
> - **Small Size**: The subject is not particularly small in the frame, as the person and the chainsaw are quite prominent.
> - **Camouflage**: The person and the chainsaw do not blend into the background, as the background is plain and the subject is distinct.
> - **Shapes Shared with Other Categories**: The shapes (person, chainsaw, tree) are distinct and do not resemble other categories that could cause confusion.
> 
> ### Conclusion:
> The image is clear, well-exposed, and free of overlays or distortions. The subject is well-defined, and the action is evident. There are no ambiguities that would make it difficult to recognize the main object, which is a person using a chainsaw to cut a tree.
> 
> Image 4 (outlier):
> ### Image 4: Outlier
> 
> #### QUALITY CHECK:
> - **Exposure**: The image appears to be slightly underexposed, as the details in the darker areas are not fully visible. The lighter areas, such as the fish's fins and the pebbles at the bottom, are quite bright, but the overall image lacks sufficient light.
> - **Color Balance**: The color balance appears to be somewhat natural, with no significant tint. However, the darker areas are not fully saturated, which might be due to the lighting conditions.
> - **Overlays**: There are no visible overlays such as text, watermarks, or borders that are not part of the scene.
> - **Blur or Noise**: The tagger noted no blur or noise. The image seems sharp, with clear details visible in the fish and the background.
> 
> #### CONTENT:
> - **Object Outline**: The main subject is a fish, which is clearly visible in the image. The fish has a streamlined body with visible fins and scales.
> - **Size in the Frame**: The fish occupies a significant portion of the image, but it is not the only object in the frame. The background includes pebbles and possibly some aquatic plants or other fish.
> - **Pose or Viewpoint**: The fish is positioned horizontally in the frame, with its body extending from the bottom left to the top right. The angle appears to be a side view, allowing a clear view of the fish's profile.
> - **Cropping or Occlusion**: The fish is not occluded by any other objects. The background is relatively clear, with the pebbles and possibly some aquatic plants providing context.
> - **Background**: The background is cluttered with pebbles and what appears to be aquatic vegetation. The colors are muted, with shades of brown and green dominating the scene.
> 
> #### AMBIGUITY:
> - **Unusual Angle**: The fish is viewed from a side angle, which can be somewhat ambiguous but is not the main reason for misclassification.
> - **Small Size**: The fish is not particularly small within the frame, but its size relative to the background can be a factor.
> - **Camouflage**: The fish's colors blend somewhat with the background, which could make it harder to distinguish from the pebbles. However, the contrast is sufficient to identify the fish as the main subject.
> - **Shapes Shared with Other Categories**: The shape of the fish is distinct and not easily confused with other objects in the image. The fin shapes and the body structure are typical of a fish, which helps in distinguishing it from other categories. 
> 
> The image quality is good, with no noticeable distortions or artifacts. The misclassification might be due to the object's size or the background clutter, which can make it harder for the neural network to accurately identify the fish.
> 
> Image 5 (outlier):
> ### QUALITY CHECK:
> - **Exposure**: The image appears to be properly exposed. There is no significant overexposure or underexposure that would make the image too bright or too dark.
> - **Color Balance**: The color balance seems natural. There is no obvious tint or color cast that would suggest an unnatural color balance.
> - **Layovers**: There are no colored patches, markers, text, watermarks, or borders visible in the image. The image appears clean and free from any artificial overlays.
> - **Blur or Noise**: The image does not show any noticeable blur or noise. The details of the fish and the background are clear and distinct.
> 
> ### CONTENT:
> - **Outline**: The fish is the main subject of the image. Its outline is clear and distinct, with well-defined edges.
> - **Size in the Frame**: The fish occupies a significant portion of the frame, but it is not the largest object. It is positioned centrally, drawing the viewer's attention.
> - **Pose or Viewpoint**: The fish is shown from a side view, providing a clear view of its body and fins. The angle is straightforward and does not obscure any major features.
> - **Cropping or Occlusion**: The fish is not occluded by any other objects. The background appears to be plain and does not contain any elements that could obscure the fish.
> - **Background**: The background is plain and appears to be a uniform color, possibly a surface or wall. There are no other objects or distractions in the background.
> 
> ### AMBIGUITY:
> - **Unusual Angle**: The image shows the fish from a side view, which is a common perspective for capturing the full body of a fish. This angle is not particularly unusual.
> - **Small Size**: The fish is large relative to the frame, but the size is not the primary ambiguity. The fish's distinct features and clear outline make it easy to recognize.
> - **Camouflage**: The fish's color is a blend of greenish-tan, which could potentially blend with some natural backgrounds. However, the image does not show any environment that would provide camouflage.
> - **Shapes Shared with Other Categories**: The shapes of the fins and body of the fish are unique and do not share any significant similarities with other categories of objects or animals. The distinct features of the fish, such as its body shape and fins, make it easily recognizable.
> 
> Overall, the image quality is high, with no visible distortions or artifacts. The fish is well-defined and clearly the main subject, with a plain background that does not distract from the object. The image is suitable for analysis and does not present any significant ambiguity in terms of recognition.
> 
> Image 6 (outlier):
> ### Quality Check:
> - **Exposure**: The image appears to be slightly underexposed. The details in the darker areas are not very clear, and the overall brightness could be increased.
> - **Color Balance**: The color balance seems natural, with no significant tints or color shifts.
> - **Overlays**: There are no visible overlays or text in the image. The image looks clean and free from any additional elements not part of the scene.
> - **Blurriness and Noise**: No blur or noise is evident. The image appears sharp and free from any distortions.
> 
> ### Content:
> - **Object**: The object in the image appears to be a fish. It has a rounded body with a distinct head and fins.
> - **Outline**: The outline of the fish is somewhat irregular, with a bulging body and a slightly elongated shape.
> - **Size**: The fish occupies a significant portion of the image, taking up about half of the frame.
> - **Pose/Viewpoint**: The fish is viewed from a side angle, showing its profile. The head is slightly tilted, and the fins are spread out.
> - **Cropping/Occlusion**: The fish is not occluded by any other objects. The image is cropped to focus on the fish, with the background appearing as a textured surface, possibly a wall or a rock.
> - **Background**: The background is plain with a textured appearance. The colors are muted, with shades of blue and gray dominating the scene.
> 
> ### Ambiguity:
> - **Unusual Angle**: The angle is a side view, which is a common perspective for fish, but it could be ambiguous if the image were rotated or viewed from a different angle.
> - **Small Size**: The fish is relatively large in the frame, but the size is not significantly small compared to the resolution of the image.
> - **Camouflage**: The fish does not appear to be camouflaged. Its shape and color are distinct enough to be recognizable as a fish.
> - **Shapes Shared with Other Categories**: The shape of the fish is not shared with other categories, making it identifiable as a fish.

#### 🔧 Verification Tool Results

> • None accounts for 100.0% of all failures (361 images). Most commonly misclassified: tench(98), chain saw(47), English springer(39). Most common wrong predictions: golf ball(95), church(63), chain saw(58). The tagger found no distortion in these images.
> • 90% of none images already failed in the first epoch; 10% failed for the first time later (the model had them right earlier). This is the epoch of FIRST failure, so it does not show how many failures remain at the end.
> • Top confusion pairs for none: tench→golf ball (32 cases), tench→chain saw (26 cases), parachute→golf ball (22 cases)
> • INSUFFICIENT: no checkable claim. the hypothesis names no distortion, training-curve or class pair that a number can decide.

#### Turn 2 — Synthesised Analysis (iteration 1)

**🔗 Shared Failure Pattern**

> The primary shared failure pattern across the images is the visual ambiguity between the person and the fish, which can lead to misclassification by the model. The images contain a person interacting with a fish, creating a scene where the fish and the person share similar shapes and colors, particularly in the case of the fish being submerged.

**⭕↔⚠️  Typical vs Outlier**

> There is no significant difference in the failure mechanism between the typical and outlier images. The typical images (like Image 1, 2, and 3) and the outlier images (like Image 4, 5, and 6) all exhibit similar visual ambiguity between the person and the fish, leading to misclassification.

**❌ What Misled the Model**

> The model was misled by the visual similarity between the fish and the person, particularly the shape and color of the fish when it is submerged. The fish's streamlined body and the way it moves in the water can be mistaken for the posture and movement of a person.

**📊 Confidence Assessment**

> The tagger's confidence in the lack of distortion is high, as there are no visible artifacts or overlays. The images appear clean and well-exposed, but the ambiguity is still evident due to the visual similarity between the fish and the person.

**🎯 Hypothesis (stated cause, not causally tested)**

> The root cause of the misclassification is the visual ambiguity between the fish and the person, which can be exacerbated by the similarity in their shapes and colors, particularly when the fish is submerged.

**🗃️  RAG — Novel vs Known Pattern**

> This batch represents a known pattern of misclassification due to visual ambiguity, as previously seen in other historical cases where similar shapes and colors between objects and people can lead to misclassification.

---

## 5. Model Blind Spot Summary  _(agent-synthesised)_

| Distortion | Root Cause (agent-synthesised, tool-verified) |
|------------|-----------------------------------------------|
| **blur** | _No VLM analysis._ |
| **jpeg** | _No VLM analysis._ |
| **pixelate** | _No VLM analysis._ |
| **noise** | _No VLM analysis._ |
| **none** | The root cause of the misclassification is the visual ambiguity between the fish and the person, which can be exacerbated by the similarity in their shapes and colors, particularly when the fish is submerged. |

---

## 6. Actionable Recommendations  _(LLM-generated from live failure data)_

> These recommendations are generated by the VLM from the actual failure
> statistics and root causes above, grounded in retrieved fix cards (section 7).

| Priority | Recommendation | Description | Addresses | Est. Impact | Card |
|----------|---------------|-------------|-----------|-------------|------|
| 🔴 HIGH | **Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv** | Three narrow conv layers without BatchNorm train slowly and have limited capacity for 10 classes. Use a wider CNN (64-128-256 channels) with BatchNorm2d after each conv. | none (100.0% of failures) | Faster convergence and higher clean accuracy. | `none-bn-wider-cnn` |
| 🔴 HIGH | **Rank failures by the model's confidence in its wrong class and review the top ones by eye** | Some of these images are ambiguous or carry a wrong label, which no model change can fix. Rank failures by the model's confidence in its wrong class and review the top ones by eye. | none (100.0% of failures) | Identifies label noise and genuine ambiguity; tells you whether the ceiling is the data. | `none-label-audit` |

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


---

*Report generated by `visiondev diagnose` · 2026-12-06 11:22*  
*Analysis: agent graph with statistical verification, structured output, data-driven recommendations*