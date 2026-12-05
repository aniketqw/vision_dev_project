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
