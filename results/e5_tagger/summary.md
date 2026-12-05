## E5: tagger reporting (CIFAR-10 test images, held-out injection recipe n=1000, dose-response n=200 per level)

Precision, recall and exact-set match are reported separately; none is a single accuracy figure.

| fault | precision | recall |
|---|---|---|
| blur | 0.960 | 0.907 |
| noise | 0.980 | 0.941 |
| pixelate | 0.975 | 0.901 |
| JPEG | 0.985 | 0.954 |

- Clean images with no detection: 0.972 (n=252).
- Exact-set match: 0.973 on single-fault images (n=446), 0.732 on mixed-fault images (n=302).
- Weakest at the mildest level (dose-response, level 1 of 5, recall): blur 0.19, JPEG 0.43, pixelate 0.28, noise 0.91. From level 2 up recall is 0.97-1.00, except pixelate at level 2 (0.965).
- A "none" tag means no detection crossed the threshold. It does not show that an image is clean, and it does not show that capacity caused a failure.
- These are synthetic injections of the tagger's own training recipe family (held-out samples, plus a different PIL recipe for the dose-response); they say nothing about natural CIFAR-10 failures.
