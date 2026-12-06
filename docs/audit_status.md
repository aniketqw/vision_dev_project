# Audit response: status

Findings of the external audit (snapshot of 2026-12-01), the fix, and the test that guards it. Updated as work lands.

| # | Finding | Status | Fix | Test |
|---|---|---|---|---|
| D1 | Failure report kept errors from every epoch | fixed | diagnosis reads the final model's errors; all-epoch history is `failure_history_*.json` | `tests/test_callback.py` |
| D2 | Validation loss not weighted by batch size | fixed | summed loss / sample count (32 x loss 1 + 1 x loss 3 now gives 1.0606) | `test_val_loss_is_sample_weighted` |
| D3 | Runner merged every retrieved card, not the selected recommendation | fixed | proposals from selected recommendations, hash-bound approval, `improve` runs exactly the approved ids | `tests/test_approval.py` |
| D4 | Revision condition never fired | fixed | typed verdicts (`supported`/`contradicted`/`insufficient`), contradicted triggers one revision | `tests/test_verification.py` |
| D5 | CIFAR-10 class names hard-coded | fixed | class map read from the run | `test_custom_class_names_come_from_the_run` |
| D6 | Zero or few failures crashed the report | fixed | no clustering below 5 images; empty set gives a valid report | `test_full_statistics_report_with_few_failures` |
| D7 | Run discovery not recursive | fixed | `rglob` | `test_discovery_is_recursive` |
| D8 | No tests, CI, lock file, provenance, approval, rollback, dev split | fixed in code | tests, CPU CI, `uv.lock`, `run_manifest.json`, approval, `accept`/`rollback`; `visiondev/protocol.py` (train/dev/test split, test scored once, seeded runs, per-run records), `scripts/run_grid.py`, `experiments/protocol.md` | `tests/test_protocol.py` |
| D9 | Only 4 executable cards, none for distortions | fixed | 11 executable cards (four tag-matched augmentations, three visual-fault cards added for E7); repair measured in E2 (gain large, clean-accuracy threshold missed) | `tests/test_corruptions.py`, `results/e2_repair` |
| D10 | Paper claims | fixed | rewritten from `results/` by `scripts/make_figures.py`; HiBug2, AutoML-Agent, MLAgentBench added; crop-flip disclosed; "root cause" now "hypothesis"; Fig 5 and Fig 6 removed in favour of E1; evidence-level table | `paper/main.tex` |

The numbers in `paper/main.tex` now come from `results/e1_attribution`, `e2_repair`, `e2b_repair`, `e3b_policy`, `e3b_summary`, `e4_table`, `e5_tagger` and `e6_cifar100`, produced under the dev/test protocol. Older results (`results/improvement`, `results/rag`, `results/diagnosis_reports`) predate the fixes (old collector, test-set feedback) and are kept for the record only.

Open items: GitHub CI (CPU tests) passes on every push to this branch; the tagger weights are published as the release asset `tagger-v2` (the file in git is an LFS pointer). E3/E4 now use 18 constructed cases (six fault types x three instances) with bootstrap intervals; the instances of a fault type share their construction, and the VLM is a 7B model sampled at temperature 0.5. The E1 recipe does not transfer to CIFAR-100 (BatchNorm hurts), and E2b did not remove the clean-accuracy cost of the blur repair.

E7 (Imagenette 128 px, 18 cases, 432 runs): the VLM policy is not distinguishable from rules (all cases -0.1 points, interval -0.6 to +0.3; visual cases +0.4, interval -0.0 to +0.9). The VLM recommendation step fell back to rules in 18 to 34 of 54 diagnoses per run set despite retries and lenient parsing; earlier rounds are kept in `results/first_run_without_retry` and `results/second_run_strict_parser`. The 128-pixel tagger is the release asset `tagger_in128.pt` (sha256 08a0cbca97734fd93fbcba9a45215abae06f7ead75afe95f985a6fb3cc3130bc).
