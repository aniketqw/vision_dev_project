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
