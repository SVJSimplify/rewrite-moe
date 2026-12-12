# Changelog

## 0.4.0 — Task 4 fix and confirmatory Split-MNIST

- Root cause of the v0.3 Task 4 collapse: one guard transaction spanned a whole epoch; the replay-loss budget (0.02) forced backtracking to 1/8–1/16 of the update, which kept 0% on the new task although the candidate reached 98.8%. Fixed with `guard_interval_steps` (10 steps per transaction, same budget). Regression tests in `tests/test_task4_regression.py`.
- Per-transaction guard diagnostics: replay loss before/candidate/kept, current-task probe accuracy before/after the guard.
- Fresh-process persistence check (`src/verify_restart.py`) after the final task; optimizer-state bytes recorded.
- Writable data root: falls back to `/kaggle/working/data` when the given root is read-only.
- Confirmatory run: 10 methods × 5 seeds; figures (`src/figures.py`), static dashboard (`src/build_dashboard.py`, `dashboard/`), technical report (`paper/`).

## 0.3.0 - transactional guard diagnostics

- Replaced all-or-nothing guarded epoch rejection with replay-budget backtracking over progressively smaller parameter updates.
- Added accepted update scales, candidate/final replay losses, and guard-reason diagnostics to benchmark rows.
- Added nonnegative forgetting and backward-transfer metrics while retaining the legacy signed forgetting field.
- Extended aggregation to summarize and compare the additional metrics.
- Added regression tests for partial-update acceptance and metric semantics.

This is an implementation revision, not evidence that the scientific hypothesis is supported. The real Split-MNIST pilot must be rerun with this version.

## 0.3.1 — task-local diagnostics

- Added pre-replay/pre-allocation task diagnostics: train/test accuracy and loss, prediction and target histograms, per-class accuracy, and expert routing counts.
- Diagnostics are recorded in metrics.csv for each task to localize failures such as the Split-MNIST Task 4 collapse.
