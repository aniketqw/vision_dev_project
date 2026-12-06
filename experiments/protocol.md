# Pre-registered protocol

Written before any confirmatory run. Thresholds are frozen here; a result that misses them is reported as a miss.

## Data and evaluation
- CIFAR-10 train 50,000 split once with seed 1234 into **train 45,000 / dev 5,000** (indices hashed, `visiondev.protocol`).
- Dev accuracy gives per-epoch feedback and any selection. The CIFAR-10 **test set is scored once per run, after the
  last epoch**, and never feeds back. Earlier results in this repository used the test set for feedback and are not
  comparable.
- Adam, lr 1e-3, batch size 32, seeds 0, 1, 2 (paired: the same seed gives every arm the same initial weights of the
  original model and the same data order). Deterministic algorithms where PyTorch allows; every run stores its config,
  split hash, checkpoint hash, dev curve, test logits and timings.
- Report mean and standard deviation over seeds and the paired difference per seed. With 3 seeds this is a screening
  result, not a power guarantee.

## E1: what produced the gain (SimpleCNN, VGGStyleCNN)
Arms: a0 original 3 epochs; a1 original 15 epochs constant LR; a2 original 15 epochs cosine; a3 widened 2x, 15 epochs
cosine; a4 BatchNorm only, 15 epochs cosine; a5 widened + BatchNorm, 15 epochs cosine. 2 models x 6 arms x 3 seeds = 36 runs.
Decomposition: duration = a1 - a0, schedule = a2 - a1, widening = a3 - a2, BatchNorm = a4 - a2, both = a5 - a2.
Hypothesis: most of the earlier gain is duration and schedule. No claim of "Copilot effect" is made from E1.

## E2: one distortion-specific repair
Scenario: a classifier deployed on blurred inputs. 1,000 test source images, each as clean and under the four
corruptions at five severities (21,000 predictions per checkpoint), 3 baseline and 3 repaired checkpoints.
Success: repaired model gains at least +1.0 point of accuracy on the predefined corrupted set with at most 0.5 point
loss on clean images, paired seeds, uncertainty reported. A failure to reach it is reported as such.

## E3: does the VLM policy choose better than rules
6 predefined cases (undertrained, overfit, blur shift, noise shift, JPEG shift, label noise), 3 policies (rules, VLM,
fixed recipe) on the same evidence, the same action library and the same run budget. First log whether rules and VLM
choose different actions; if they never do, E3 is reported as "no difference observed" and not run further.

## E4: experiment efficiency
Both policies target the same dev accuracy, set per case before the run. N = training runs until the target is
reached (failures to reach it within the budget are counted and reported).
Reduction = 100 x (N_baseline - N_copilot) / N_baseline. GPU time, wall time and failed attempts reported separately.
The original objective of at least 30% fewer experiments is stated as a target, not a result.

## E5: tagger reporting
Precision, recall and exact-set accuracy per fault and severity, kept separate. A "none" tag means no detection crossed
the threshold; it does not show that an image is clean or that capacity caused a failure.

## E3/E4 shared design (frozen before the runs)
Both need to know what each card would have achieved, so one table is trained first: 6 cases x (baseline + 8 executable
cards) x 3 seeds, SimpleCNN, each case with its injected fault (scripts/make_cases.py), scored on the case's dev set
(corrupted at severity 3 for the blur, noise and JPEG cases). Policies are then replayed over the table:
- E3 outcome: dev accuracy gain of the action each policy chose first (rules, VLM, fixed recipe).
- E4: target per case = baseline dev accuracy + 2.0 points. Copilot order = the recommendation order from diagnose
  (selected action first, then the remaining retrieved cards, then the rest of the library). Baseline order = the fixed
  sweep crop-flip, label smoothing, train longer + cosine, BatchNorm + wider, blur, noise, JPEG, pixelate.
  N = runs until the seed-mean dev gain reaches the target; budget 8; not reaching it is counted as failed.

# Addendum 2 (written 2026-12-06, before any run below): strengthening the weak results
The first round left four weaknesses: E3/E4 had one run on six cases and no intervals; the blur repair cost 2.8-3.8 clean
points (E2 criterion missed); everything was CIFAR-10; the VLM was not better than rules. Nothing below changes the E1-E5
thresholds above, which stay as reported. Everything here is a new, separately labelled experiment.

## E3b/E4b: the same questions with intervals
- Cases: 6 fault types x 3 instances = 18 cases. Instance 0 is the existing case. Instances 1 and 2 use training seed r, a
  different training subset (offset r x n in the 45k train split) and, for label noise, a different flipped set.
- Outcome table: 18 cases x (baseline + 8 executable cards) x 3 seeds = 486 runs, same recipe, SimpleCNN, same dev scoring
  as the first table. Instance 0 reuses the first table unchanged.
- Policies: rules (deterministic), VLM (Qwen2.5-VL 7B, 3 independent runs per case at temperature 0.5; the single
  temperature-0.1 runs from E3 are kept as supplementary), fixed recipe (crop-flip). VLM numbers are the mean over its 3 runs.
- Primary E3b statistic: mean over cases of (VLM first-choice gain - rules first-choice gain), 95% bootstrap CI over cases
  (10,000 resamples). "VLM better than rules" is claimed only if the CI lies above 0; "not distinguishable" if it spans 0;
  "worse" if below. Same for rules vs fixed and VLM vs fixed. Also reported: how often VLM differs from rules.
- Primary E4b statistic: reduction = 100 x (N_sweep - N_copilot)/N_sweep summed over the 18 cases, bootstrap CI over cases,
  target +2.0 dev points, budget 8, as before. The 30% target is a target, not a result; it counts as met only if the
  point estimate reaches 30% and the CI lower bound is above 0.

## E2b: a blur repair with a smaller clean cost
Same scenario, metric and 21,000-prediction evaluation as E2, SimpleCNN, 3 seeds. The E2 repair is blur applied with p=0.5
at severity 1-5. New arms, each trained from the same baseline recipe: (m1) p=0.25, severity 1-5; (m2) p=0.5, severity 1-3;
(m3) p=0.25, severity 1-3. The arm is chosen on the dev set only (highest dev gain on the blurred dev set subject to a clean dev loss
<= 0.5), test is scored once for the chosen arm. Success = at least +10.0 points on the blurred test set and at most 0.5 point loss on
clean test images, paired seeds. If no arm meets the clean-loss condition on dev, E2b is reported as "no arm qualified" and
the paper states that the cost is not removed by lowering the dose. This is a post-hoc response to the E2 miss, which the paper says.

## E6: does the attribution hold on a second dataset
CIFAR-100 (100 classes, 45k/5k/10k split with the same split-seed rule), SimpleCNN, the six E1 arms, 3 seeds = 18 runs. Hypothesis
(from E1): duration is the largest single step; BatchNorm is positive; widening alone is small. Reported as holds / does not hold
per step with the paired seed differences. Test set scored once. This also checks that the class map comes from the run, not from CIFAR-10.

# Addendum 3 (written 2026-12-06, before any run below): a higher-resolution dataset and faults the VLM can see
Motivation: at 32x32 a VLM sees little, and for blur, noise, JPEG and undertraining the tag or the training curve already
decide the card, so rules and VLM agree (E3: VLM - rules not distinguishable). This addendum tests the VLM where pictures
are legible and where the cause is visible but not tagged.

## Data and model
- Imagenette (fast.ai, 10 ImageNet classes), 160 px release, resized so the short side is 128 and centre-cropped to 128x128.
  Train 9,469 images -> 8,469 train / 1,000 dev (fixed seed 1234, hashed). The official 3,925-image validation set is the TEST
  set, scored once per run. Models are trained from scratch (no pretrained weights).
- Model: SmallCNN-128, four 3x3 convolutions (32-64-128-256) with max-pooling, global average pooling, two linear layers,
  no BatchNorm, so the architecture cards remain applicable. Adam 1e-3, batch 64. Baseline recipe is 12 epochs, constant LR.

## Cases (9 fault types x 2 instances = 18; instance r uses seed r, training subset offset, different flips/patch assignment)
undertrained (3 epochs); overfit (1,500 images, 25 epochs); label_noise (30% labels replaced); blur, noise, jpeg (trained clean,
dev set corrupted at severity 3, severities scaled to 128 px); and three visual faults the tagger does not know:
patch (class-correlated coloured 24x24 square in the TRAINING images only; the dev images carry a random class's colour),
dark (dev images darkened, brightness x0.35), cast (dev images with a colour cast, channel gains 0.7/0.9/1.3).
Each case's dev set is its own shifted dev set; the test set is scored once for every run.

## Library and arms
The eight cards of the first rounds plus three new executable cards: random erasing (patch), brightness/contrast jitter
(dark), colour jitter with random grayscale (cast). Arms = baseline + 11 cards (the BatchNorm/widening card is kept; on this
architecture it is applicable). 2 seeds per arm, 18 cases x 12 arms x 2 seeds = 432 runs.

## Hypotheses (H1 is the primary one)
H1: on the three visual-fault types (6 cases) the VLM first-choice gain exceeds the rule first-choice gain: paired mean difference with a
95% bootstrap CI over cases above 0. H2: on the corruption, undertrained, overfit and label-noise cases (12 cases) the VLM is not
distinguishable from rules. Overall (18 cases) and by fault type are also reported. Rules = the deterministic ranking with no
model call, exactly as in E3 (it does not use image content). The VLM is Qwen2.5-VL 7B, 3 runs per case at temperature 0.5, mean of the three.
Because the visual faults and their cards were written by us after the CIFAR result, the corruption cases are kept in the same
comparison, the card text is written in the same neutral style as the existing cards, and a rule policy that DOES read the
batch input statistics is added as a stronger baseline ("rules+stats": dark and cast are visible in the logged input mean).
Efficiency (E4): target +2.0 dev points; budget = 11 (the library). Primary sweep order: crop-flip, label smoothing,
train longer + cosine, BatchNorm + wider, erasing, brightness, colour jitter, blur, noise, JPEG, pixelate; secondary: the mean of
1,000 random sweep orders (so the result does not depend on where the new cards sit). Reduction with a bootstrap CI over cases.

## Tagger at this resolution
The 32 px tagger is not applicable. A YOLO11n tagger (same architecture and recipe, faults scaled to 128 px, imgsz 128) is trained
from Imagenette TRAIN images only and checked on held-out validation-set images (precision/recall, clean specificity). If it cannot be
trained, the three corruption fault types are dropped from this addendum and that is reported.

## Addendum 3b (written 2026-12-06, after the main Imagenette policy run, before the run it describes): prompt v2, post hoc
The main run (shipped prompts, "v1") finished first: the VLM never chose a visual-fault card on the dark, patch and cast cases, and
it described a dark image as clean. Reading the prompts showed two things we had not intended: they say "CIFAR-10 images, 32x32
pixels", and the step-2 list of candidate causes (ambiguity, pose, clutter, wrong label, capacity) never mentions exposure,
colour or overlays. A second run uses prompt v2 (VISIONDEV_PROMPT_VERSION=v2): dataset-neutral wording and a general image-quality
checklist (exposure, colour balance, anything overlaid on the picture, blur, noise) in the observation step, and the same
categories in the step-2 list. It is run on all 18 cases (3 VLM runs each, temperature 0.5) with the same outcome table. v1 remains the
pre-registered result and is reported first; v2 is a post-hoc sensitivity analysis and is labelled as such, including the fact that
its checklist names categories that overlap with the injected faults.

## Addendum 3c (written 2026-12-06, before the run it describes): visual signals in retrieval, post hoc
With prompt v2 the VLM states, for the dark images, that they are underexposed, but the retrieved candidate set did not change:
retrieval ranks cards mostly by training-curve signals (+1.5 for a matching `when` tag), evidence level and word overlap (at most
+1.0), so no wording of the VLM's text can lift a card without a signal tag into the top three. A third variant ("v3": prompt v2
plus visual signals) lets the VLM's stated conclusion (root cause, shared pattern, what misled the model) count as a signal when it
positively names an exposure problem, a colour cast or an overlay, using a small lexicon of photographic terms with a negation
guard (`visiondev.diagnosis.fixkb.visual_signals`, tested). The three new cards carry the matching `when` tags; the training-curve
signals and every other card are unchanged, so v1 results are not affected. Same 18 cases, same outcome table, 3 VLM runs per case at
temperature 0.5. v1 stays the pre-registered result; v2 (prompt only) isolates the prompt; v3 is a post-hoc design change made after
seeing v1 and v2, and says so.
