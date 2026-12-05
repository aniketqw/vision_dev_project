# Run records

Every stage writes a plain file next to the run, so a result can be checked without re-running anything.

| file | written by | content |
|---|---|---|
| `training_log_<ts>.json` | callback | per-epoch accuracy, train and validation loss (validation loss is weighted by sample count) |
| `misclassified_<ts>.json` | callback | the errors of the **final** validation pass only: images, tags, `count`, `epochs_failed`, `first_failed_epoch`, `evaluated_epoch`, `classes` |
| `failure_history_<ts>.json` | callback | errors of every epoch, kept for the epoch-trend tool |
| `run_manifest.json` | callback | `run_id`, `checkpoint_sha256`, `predictions_file`, `classes`, `validation_split`, `seed`, `git_commit`, library versions, training seconds |
| `model_final.pt`, `predictions_<ts>.npz` | callback | the checkpoint the failures belong to, and its logits, labels and predictions |
| `report.md`, `recommendations.json` | `diagnose` | the diagnosis, typed verdicts (`supported`, `contradicted`, `insufficient`) and the retrieved cards |
| `experiments/proposal_<id>.json` | `propose` | `content` (action ids, the single change set, budget, baseline run id, `bundle` flag) and `proposal_id`, the sha256 of the content |
| (same file, after `approve`) | `approve` | `approval`: who, when, whether automatic (`demo --yes`), bound to the proposal id; editing `content` voids it |
| `experiments/history.jsonl` | `improve`, `accept`, `rollback` | one line per proposal outcome: executed, failed, rejected, accepted, rolled back |

`improve` refuses an unapproved or edited proposal and executes exactly the approved action ids. `rollback` checks the
baseline checkpoint against `checkpoint_sha256` before restoring it.

Experiment results (`scripts/run_grid.py` and the E-scripts) write `result.json` per run: config, seed, split hash,
checkpoint hash, per-epoch dev accuracy, final test accuracy (scored once), timings, git commit and library versions.
