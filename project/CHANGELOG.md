# Changelog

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
