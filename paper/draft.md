# VisionDev: Diagnosing Image-Classifier Failures with a Distortion Tagger and a Vision-Language Agent, and Turning the Diagnosis into an Architecture Change

**Pre-draft v0.1. Not for circulation.** Numbers come from the repository's `results/` folder. Items marked **[TODO]** are missing experiments or claims that need checking before submission (collected in Section 9).

---

## Abstract

When an image classifier underperforms, practitioners usually inspect misclassified images by hand and guess a fix. We present VisionDev, an open-source package that automates this loop for PyTorch Lightning models. A callback records every validation failure and labels it with a small YOLO-based distortion tagger (blur, noise, pixelation, JPEG, or none). The failures are grouped, embedded, and sampled (typical and outlier images per group). A vision-language model (VLM) agent then describes each group, checks its hypotheses against failure statistics through tool calls, and a retrieval step maps the findings and the training curve to a knowledge base of 21 fault-to-fix cards. A final step applies the retrieved cards to the user's own CNN: it widens every convolution, adds BatchNorm, and changes the training recipe, then trains the original and improved models side by side. On CIFAR-10, the diagnosis of a 3-epoch SimpleCNN showed that 96.2% of its 5,108 failed images carry no injected-distortion tag, which pointed to under-training and capacity rather than data corruption. The retrieved cards raised test accuracy from 71.6% to 81.5% (SimpleCNN) and from 61.3% to 85.5% (a VGG-style CNN) in single runs. A separate ablation shows that a large part of the gain comes from the training recipe and part from the architecture. We report limits plainly: single seeds, CIFAR-10 only, and a rule-based change that is not new in itself. The contribution is the end-to-end, inspectable pipeline and the honest measurement of what each stage adds.

## 1. Introduction

Debugging a trained classifier is mostly manual. Aggregate accuracy hides *where* the model fails and *why*. Existing tools address pieces of this: slice-discovery methods find coherent subsets with high error [3], label-error detectors find mislabeled examples [4, 5], corruption benchmarks test robustness [6], and language models can describe differences between image sets [7]. None of them takes the last step: turning the findings into a concrete change to the model and measuring whether the change helped.

We build that loop as a package a practitioner can attach to an existing training run with one callback. Our design choices are driven by a finding that shaped the whole system: on natural CIFAR-10 failures, a distortion tagger that is accurate on injected faults labels almost nothing (96.2% "none"). A diagnosis tool that only looked for blur or noise would report nothing useful, so the "none" bucket is treated as a first-class case with its own prompts and its own fixes (training length, capacity, label audit).

**Contributions.**

1. A distortion tagger for 32x32 images (YOLO11n, retrained) with measured recall on injected faults and an explicit negative result: on clean data, tagged failures are not more common than tagged correct images.
2. A diagnosis pipeline (grouping, typical/outlier selection, per-image VLM observation, tool-verified hypotheses, structured conclusions) with a knowledge base of 21 fix cards carrying evidence levels (literature, standard, hypothesis).
3. A retrieval rule that combines the failure bucket, card specificity, evidence level, word overlap with the VLM's root cause, and three training-curve signals (undertrained, overfitting, low accuracy), and a deterministic grounding step so priorities and failure shares come from the data rather than from the model.
4. `improve`: an architecture-agnostic transform for plain CNNs (widen every convolution, rebuild the layers that read it, add BatchNorm, checked by a dummy forward pass) plus recipe changes, with an ablation that separates recipe from architecture.
5. An honest evaluation, including a measurement of which retrieved cards did *not* help.

## 2. Related Work

**Slice discovery and error analysis.** Domino finds coherent slices of validation data with high error using cross-modal (image-text) embeddings and an error-aware mixture model, and names the slices in natural language [3]. DrML uses the shared embedding space of CLIP-style models to find high-error slices, identify influential attributes, and then continue training on text-generated inputs for the failing slices [8]. These methods find *where* a model fails. They stop at the slice description and do not choose or apply an architectural change.

**Describing failures with language models.** VisDiff proposes natural-language differences between two image sets with a language-model proposer over generated captions and a CLIP ranker, and applies this to comparing models and datasets [7]. VisionDev uses a VLM differently: it looks at selected failed images one at a time, then checks its own claims against statistics (confusion pairs, epoch of first failure, bucket sizes) through tools.

**Data-centric debugging and label noise.** Confident learning estimates label noise from predicted probabilities and flags likely label errors [4]. Applied to ten benchmark test sets, it found label errors averaging about 3.3%, which can change model rankings when label noise rises [5]. This matters for our results: a share of the "none" failures on CIFAR-10 is plausibly label error or genuine ambiguity, and our knowledge base contains a label-audit card for that reason. We do not run a label-error detector ourselves **[TODO: run cleanlab on the failure set to quantify this]**.

**Robustness to corruptions.** ImageNet-C measures classifier robustness to 15 common corruption types at five severities [6]. Our tagger covers four of these families (blur, noise, pixelation, JPEG), chosen because they can be injected faithfully at 32x32 and are visible in failure images. Tagger recall is measured on injected faults only; real-world corruptions are untested.

**Architecture and training-recipe adaptation.** Several results motivate the changes `improve` applies:

- *Width.* Wide ResNets show that widening and shallowing a residual network can match far deeper, thinner ones on CIFAR-10 at lower training cost [9]. EfficientNet scales depth, width, and resolution together with fixed ratios [10]. Net2Net initializes a wider network to compute the same function as a smaller trained one, so training can continue rather than restart [11]. VisionDev widens by a fixed factor but, unlike Net2Net, trains from fresh weights (Section 8).
- *Normalization.* BatchNorm normalizes layer inputs per mini-batch, tolerating higher learning rates and less careful initialization [12].
- *Schedule and loss.* Cosine annealing with restarts reduces the epochs needed for comparable accuracy [13]; label smoothing regularizes the classifier layer [14].
- *Architecture search.* Reinforcement-learning NAS trains a controller to generate architectures and uses validation accuracy as reward [15]. This explores a huge space at great cost. VisionDev instead applies a small, diagnosis-conditioned set of edits.

**Agents for machine-learning engineering and retrieval.** AIDE frames ML engineering as code optimization with tree search, and reports state-of-the-art results on Kaggle-style tasks and MLE-Bench [16]. Retrieval-augmented generation grounds a generator in a non-parametric memory [17]. VisionDev's fix cards are a small non-parametric memory of this kind. Unlike a search agent, retrieval here is rule-ranked and the applied change is deterministic, which makes each run inspectable and cheap, at the cost of a narrow action space.

**Positioning.**

| | finds failing slices | explains failures in language | uses training-curve signals | proposes a fix | applies and measures the fix |
|---|---|---|---|---|---|
| Domino [3] | yes | partly (names) | no | no | no |
| DrML [8] | yes | partly | no | continues training on text-made inputs | yes (slices) |
| VisDiff [7] | between sets | yes | no | no | no |
| NAS [15] / AIDE [16] | no | no | via search | via search | yes (by search) |
| **VisionDev** | by tag + cluster | yes (VLM, tool-checked) | yes (3 signals) | retrieved cards | yes (any plain CNN) |

*[TODO: verify each cell of this table against the cited papers' full text before submission; it is based on abstracts and summaries.]*

## 3. System Architecture

```
 STAGE 1  TRAIN + TAG         callback.py, tagger/
   Lightning model -> DebugLogger callback (every validation batch)
     metrics, per-class precision/recall, grad norm, LR
     each misclassified image -> YOLO11n tagger: blur | noise | pixelate | jpeg | none
     saved: training log, failure list, images grouped by tag
                                  |
 STAGE 2  SELECT              selection/archetypes.py
     per tag: ResNet18 features -> PCA(50) -> t-SNE -> 3 typical + 3 outlier images
                                  |
 STAGE 3  DIAGNOSE (per tag)  diagnosis/
     observe     one VLM call per image, labels hidden, 224 px nearest-neighbour upscale
     hypothesise labels revealed + failure statistics
     verify      agent calls statistics tools (bucket stats, confusion pairs, epoch of first failure)
     conclude    structured output: root cause, shared pattern, what misled the model
                                  |
 STAGE 4  RETRIEVE FIXES      diagnosis/fixkb.py, knowledge/fix_cards.jsonl
     21 cards (symptom, cause, fix, code, expected effect, evidence level, trigger signals, apply)
     rank: tag fit, specificity, evidence level, word overlap with root cause, training signal
     deterministic grounding of recommendation priority and share
                                  |   report.md, recommendations.json
 STAGE 5  APPLY + MEASURE     improve.py
     improve_architecture(): widen every Conv2d, rebuild consumers, add BatchNorm; recipe changes
     train original / original + recipe / improved, same seed -> improvement.md and demo.html
```

### 3.1 Stage 1: tagging

The callback (a PyTorch Lightning callback [20]) runs on validation batches, keeps per-epoch metrics, and tags each misclassified image with a YOLO11n detector [19] retrained for 32x32 inputs. The detector was trained from scratch on 24,000 CIFAR-10 training images with 0 to 3 injected faults each (global or local), 25% clean images with empty labels, signed-arithmetic noise with clipping, and geometric augmentation disabled so faults are not resampled away. This replaced an earlier tagger trained on 512 px DIV2K crops, whose noise injection had an integer wrap-around bug and which detected almost nothing at CIFAR scale.

### 3.2 Stages 2-3: selection and diagnosis

Failures of each tag are embedded with ResNet18, reduced with PCA (50 dimensions) and t-SNE, and three images nearest the centroid (typical) and three furthest (outlier) are selected. The VLM (Qwen2.5-VL 7B [18], served through an OpenAI-compatible endpoint) is called once per image. We moved from one call with six images to one call per image after observing that the six-image calls produced near-identical copied descriptions and invented "mosaic" structure. Hidden labels in the first pass reduce anchoring; labels and statistics are revealed in the hypothesis step. A verification step lets the agent call statistics tools and revise.

### 3.3 Stage 4: fix cards and retrieval

The knowledge base has 21 cards. Each card has a symptom, cause, fix, code sketch, expected effect, and an evidence level: `literature` (source checked), `standard` (common practice), or `hypothesis` (our reasoning). Cards for the `none` bucket (crop-flip, longer cosine training, label smoothing, label audit, confusion-pair weighting, wider BatchNorm CNN) were added after the tagger result in Section 5.1. Some cards carry an `apply` field, a trainable change that Stage 5 can run.

Score for a card given a failure bucket: 1.5 if its trigger signals intersect the observed signals, plus 0.5 times an evidence weight, plus word overlap with the VLM root cause, plus 1.0 times specificity (1 divided by the number of distortions the card lists). Three training signals are computed from the log: *undertrained* (accuracy still rising by at least 1 point at the last epoch, or fewer than 5 epochs), *overfitting* (validation loss above 1.3 times training loss with flat accuracy), *low accuracy* (best accuracy below 80%). We raised specificity above evidence level after an early run recommended generic BlurPool and AugMix for a blur bucket.

Recommendations are grounded deterministically: the card ID is matched by word overlap, priority and share of failures come from the real counts, and recommendation text and impact come from the card, not from the VLM. This was added because the VLM ordered small buckets first and invented impact numbers.

### 3.4 Stage 5: apply and measure

`improve_architecture(model, width, batchnorm)` works on any CNN written as torch modules:

1. every `Conv2d` gets `width` times the channels;
2. the layers that read a widened tensor (next convolution, BatchNorm, the first `Linear` after the convolutions) are rebuilt to match;
3. a `BatchNorm2d` is added after each convolution that lacks one;
4. a dummy forward pass checks the result; if it fails (skip connections as in ResNet [2], grouped convolutions), widening is reverted and the reason is recorded.

The recipe changes come from the applied cards (here: 15 epochs with cosine learning rate). The improved model starts from fresh weights. The command `visiondev demo --model file.py:Class` runs the whole pipeline on a user CNN and writes `demo.html`, including an ablation (the original architecture with the improved recipe) and the change in the top confusion pairs.

## 4. Experimental Setup

- **Data.** CIFAR-10 [1]; training set for training, the 10,000-image test set as the validation set used by the callback and for all reported accuracies. No separate held-out test set was used. **[TODO: report on a split not used for any card selection.]**
- **Models.** SimpleCNN (3 convolutions, 620k parameters), VGGStyleCNN (6 convolutions in 3 stages, global average pooling, 77k parameters).
- **Training.** Adam, learning rate 1e-3, batch size 32. Original: 3 epochs. Improved: 15 epochs with cosine learning rate, 2x width, BatchNorm. Same seed within a pair.
- **Hardware.** Apple-silicon laptop (MPS); VLM on a remote GPU server.
- **VLM.** Qwen2.5-VL 7B through Ollama behind an OpenAI-style proxy.

## 5. Results

### 5.1 Tagger

On 1,000 held-out CIFAR-10 test images with the v2 injection recipe, recall is 91.0% (blur), 94.1% (noise), 90.1% (pixelate), 95.4% (JPEG) at confidence 0.25; clean images are left untagged 97.6% of the time. With a different, global PIL-based recipe, recall at severity 3 and above is 100% for all four faults, but at severity 1 it is 19.5% (blur), 91.5% (noise), 28.5% (pixelate), 42.5% (JPEG). The previous tagger had 0 to 3% recall on injected faults at CIFAR scale. Mixed-fault images are the weak spot (73.2% exact tag-set match, versus 97.3% for single-fault images).

**Negative result.** On clean CIFAR-10 (1,500 failed and 1,500 correct images), tag rates are about equal: blur 1.9% vs 2.3% (p = 0.52), noise 0.4% vs 0.4%, pixelate 0.0% vs 0.1%, JPEG 1.0% vs 2.1% (p = 0.019). So on clean data the four distortions do not explain failures; the tagger's value on natural CIFAR-10 is mostly in ruling them out.

### 5.2 Diagnosis of a 3-epoch SimpleCNN

The model reached about 71% test accuracy. It had 5,108 unique failed images (10,776 counting every epoch). Tag shares: none 96.2%, blur 2.1%, JPEG 1.3%, noise 0.4%, pixelate 0.0%. The top confusions were cat to dog, truck to automobile, and deer to horse. The training curve was still rising at the last epoch, so the *undertrained* signal fired. Retrieval ranked longer cosine training and a wider BatchNorm network first for the `none` bucket.

Report quality improved over four versions (`results/diagnosis_reports/`): real confusion pairs in place of an invented count, neutral prompts, safe parsing of recommendations, 224 px upscaling, per-image VLM calls, then retrieval-grounded recommendations. We have no quantitative metric for report quality **[TODO: define one, for example expert rating of a sample of reports, or agreement of the root cause with a known injected fault]**.

### 5.3 Do the retrieved cards help? (SimpleCNN)

Cards were retrained and scored one at a time (3-epoch runs use two seeds, 15-epoch runs one).

| card | epochs | test accuracy | vs baseline |
|---|---|---|---|
| baseline | 3 | 72.2% (71.96, 72.46) | |
| label smoothing | 3 | 72.6% (72.50, 72.65) | +0.4 (within seed noise) |
| crop and flip augmentation | 3 | 67.8% (66.89, 68.68) | -4.4 |
| longer training with cosine LR | 15 | 78.6% | +6.4 |
| longer cosine + crop-flip | 15 | 78.6% | +6.4 (no added gain) |

The card the VLM favored (label smoothing) had no measurable effect; training longer was the main lever. Crop-flip hurt at 3 epochs and did not help at 15. Cards for the four distortion buckets were not scored, because those buckets hold about 4% of failures.

### 5.4 Applying the cards to two architectures

| model | parameters | original (3 epochs) | improved (15 epochs, cosine, 2x width, BatchNorm) | change |
|---|---|---|---|---|
| SimpleCNN | 620k to 1.42M | 71.59% | 81.54% | +10.0 points |
| VGGStyleCNN | 77k to 297k | 61.31% | 85.45% | +24.1 points |

A hand-written version of the improved SimpleCNN (a Lightning model with the callback attached) reaches 82.84% in 15 epochs.

### 5.5 Recipe versus architecture (ablation)

The comparison in 5.4 changes recipe and architecture together, which overstates what the architecture does. The demo adds a third run: the *original* architecture with the *improved* recipe. In one quick run (VGGStyleCNN, 10,000 training images, 2 epochs for the baseline, 6 for the others):

| model | parameters | test accuracy |
|---|---|---|
| original architecture, original recipe (2 epochs) | 76,890 | 32.03% |
| original architecture, improved recipe (6 epochs, cosine) | 76,890 | 39.26% (+7.2) |
| improved architecture, improved recipe | 296,810 | 66.94% (+27.7 more) |

In the same run, the top confusions shrank (ship to airplane 457 to 74, frog to deer 359 to 56, cat to dog 339 to 224). This quick run is a demonstration, not a result: it uses a subset and short schedules **[TODO: repeat at full size, 5 seeds, both models]**.

## 6. Discussion

**What the pipeline contributes.** Most of the measured gain on CIFAR-10 comes from two well-known changes, a longer cosine schedule and a larger BatchNorm network. A practitioner familiar with them might apply them without a tool. The value claimed is different: the tool reached that conclusion from the model's own failures and training curve, rejected the distortion hypotheses with data (Section 5.1), says which card did and did not help (Section 5.3), and applies the change to a user-supplied CNN without hand-editing it.

**The "none" bucket.** That 96% of natural failures are untagged shapes the design. The VLM's root causes for this bucket are generic (ambiguous pose, crop, similar classes). The statistics and the training curve carry more information than its text; the retrieval signals use them for that reason.

**Reproducibility.** Everything runs from `visiondev demo`; `demo.html` shows each stage.

## 7. Limitations and Threats to Validity

- **Single seeds and large baseline variance.** The 3-epoch SimpleCNN baseline varied between 70.6% and 72.8% across reruns. The VGG-style baseline varied far more: 61.3% in one run and 55.9% in another with the same configuration. Reported gains of 10 and 24 points are large relative to SimpleCNN noise but the VGG baseline noise (about 5 points) is a reminder that we need multiple seeds before quoting any difference under a few points.
- **Under-trained baselines.** The baseline is 3 epochs. A fair "improved recipe only" comparison at full size is still missing.
- **Evaluation on the data used to select cards.** Test accuracy is used for the per-epoch curves and for deciding which cards to keep. No separate held-out set.
- **CIFAR-10 and small CNNs only.** `improve` trains only on CIFAR-10; ResNet-style models (skip connections) and grouped convolutions are detected and not widened.
- **Fresh-weight start.** The improved network is trained from scratch, not initialized from the old weights, unlike function-preserving approaches [11]. The comparison is therefore about "train this architecture with this recipe", not about editing a trained model.
- **Retrieval is lexical.** Ranking uses tags, evidence levels, word overlap, and three heuristics, not learned embeddings. Most cards are standard techniques whose effect on a given model was not measured; only the `none` cards in Section 5.3 were scored.
- **VLM limits.** Qwen2.5-VL 7B gives generic root causes for the `none` bucket and sometimes names the object class despite instructions. No quantitative evaluation of the explanations exists yet.
- **Tagger.** Trained on synthetic faults only; real camera blur, sensor noise, and recompression are untested; mixed faults and mild severities are weak.
- **Cross-run memory.** The optional cross-run failure memory (`--memory`) is implemented but untested.

## 8. Future Work

1. Function-preserving widening (initialize from the trained network) so improvement is an edit of the trained model, not a retrain [11].
2. Larger action space: depth, residual connections, input resolution, learned retrieval over cards.
3. Close the loop: re-diagnose the improved model and iterate until the failure mix stops changing.
4. Other datasets, including a domain with real corruptions.
5. Quantitative evaluation of the VLM explanations, for example against planted faults with known causes.

## 9. Before Submission Checklist

- [ ] Run SimpleCNN and VGGStyleCNN, full size, 5 seeds each, three-way comparison (original, original + recipe, improved + recipe); report mean and standard deviation.
- [ ] Add a ResNet-style model to show the guard and the training-only path.
- [ ] Add a held-out split not used for card or epoch selection.
- [ ] Quantify label noise in the `none` bucket (confident learning [4, 5]).
- [ ] Define and measure report/explanation quality.
- [ ] Verify the positioning table in Section 2 against the full text of each cited paper.
- [ ] Verify the reference details (Appendix B) and add venue and year in the target style.
- [ ] Decide the venue; a workshop on data-centric ML or ML tooling is the closest fit for the current evidence.

## References

[1] A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, Technical report, University of Toronto, 2009.
[2] K. He, X. Zhang, S. Ren, J. Sun, *Deep Residual Learning for Image Recognition*, CVPR 2016, arXiv:1512.03385.
[3] S. Eyuboglu, M. Varma, K. Saab, J.-B. Delbrouck, C. Lee-Messer, J. Dunnmon, J. Zou, C. Ré, *Domino: Discovering Systematic Errors with Cross-Modal Embeddings*, ICLR 2022, arXiv:2203.14960.
[4] C. G. Northcutt, L. Jiang, I. L. Chuang, *Confident Learning: Estimating Uncertainty in Dataset Labels*, JAIR 70, 2021, arXiv:1911.00068.
[5] C. G. Northcutt, A. Athalye, J. Mueller, *Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks*, NeurIPS 2021 Datasets and Benchmarks, arXiv:2103.14749.
[6] D. Hendrycks, T. Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR 2019, arXiv:1903.12261.
[7] L. Dunlap, Y. Zhang, X. Wang, R. Zhong, T. Darrell, J. Steinhardt, J. E. Gonzalez, S. Yeung-Levy, *Describing Differences in Image Sets with Natural Language*, CVPR 2024, arXiv:2312.02974.
[8] Y. Zhang, J. HaoChen, S.-C. Huang, K.-C. Wang, J. Zou, S. Yeung, *Diagnosing and Rectifying Vision Models using Language*, ICLR 2023, arXiv:2302.04269.
[9] S. Zagoruyko, N. Komodakis, *Wide Residual Networks*, BMVC 2016, arXiv:1605.07146.
[10] M. Tan, Q. V. Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*, ICML 2019, arXiv:1905.11946.
[11] T. Chen, I. Goodfellow, J. Shlens, *Net2Net: Accelerating Learning via Knowledge Transfer*, ICLR 2016, arXiv:1511.05641.
[12] S. Ioffe, C. Szegedy, *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*, ICML 2015, arXiv:1502.03167.
[13] I. Loshchilov, F. Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts*, ICLR 2017, arXiv:1608.03983.
[14] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, Z. Wojna, *Rethinking the Inception Architecture for Computer Vision*, CVPR 2016, arXiv:1512.00567. (Label smoothing, Section 7.)
[15] B. Zoph, Q. V. Le, *Neural Architecture Search with Reinforcement Learning*, ICLR 2017, arXiv:1611.01578.
[16] Weco AI authors, *AIDE: AI-Driven Exploration in the Space of Code*, arXiv:2502.13138, 2025. **[TODO: fill in the author list; only the arXiv listing and the Weco AI affiliation were confirmed.]**
[17] P. Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020, arXiv:2005.11401.
[18] S. Bai et al. (Qwen Team), *Qwen2.5-VL Technical Report*, arXiv:2502.13923, 2025.
[19] G. Jocher, J. Qiu (Ultralytics), *YOLO11*, software, 2024. https://github.com/ultralytics/ultralytics (tagger architecture).
[20] W. Falcon et al., *PyTorch Lightning*, software. https://github.com/Lightning-AI/pytorch-lightning

## Appendix A. Reproduction

```bash
pip install -e ".[diagnosis]"
visiondev demo --model examples/cifar10_vgg_style.py:VGGStyleCNN --cifar-root ./data           # full run
visiondev demo --model examples/cifar10_vgg_style.py:VGGStyleCNN --quick --no-open             # demo size
visiondev diagnose <run_dir> --rag          # re-run the diagnosis on a finished run
visiondev improve  <run_dir> --model examples/cifar10_simplecnn.py:SimpleCNN --cifar-root ./data
```

Result files: `results/tagger/`, `results/diagnosis_reports/`, `results/rag/`, `results/improvement/`, `results/demo/`.

## Appendix B. How the references were checked

References [3] to [18] were looked up on their arXiv listings or publisher pages while writing this draft (title, authors, venue, identifier). The details of [1], [2], [19], and [20] were written from memory and are **not yet verified**. The descriptions of what each paper does come from abstracts and search summaries, not from reading the full papers.
