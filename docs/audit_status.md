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
| D9 | Only 4 executable cards, none for distortions | open | Phase 3 (E2) | |
| D10 | Paper claims | open | Phase 4 | |

Numbers in `paper/main.tex` and `results/` predate these fixes. They were produced with the old collector (every
retrieved card could be merged) and with test-set feedback, and will be regenerated under the pre-registered protocol.
