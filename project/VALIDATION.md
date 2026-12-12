# Validation record for 0.3.0

- Unit tests: 14 passed in the local review environment (PyTorch 2.10.0 CPU).
- Python compile check: passed.
- Offline synthetic five-task smoke run: completed; all five task accuracies were 1.00 and checkpoint reload max-logit error was 0.0.
- The synthetic run is a software smoke test only. It is not a real-dataset benchmark and does not validate the research hypothesis.
- Required next experiment: rerun the real Split-MNIST seed-17 pilot on Kaggle with this version, inspect accepted backtracking scales and task accuracy, then decide whether to proceed to multi-seed ablations.


## v0.3.1 diagnostic fields

The benchmark records `prebuffer_train_*` and `prebuffer_test_*` fields immediately after task optimization and before replay-buffer insertion and expert reallocation. These are diagnostic measurements, not additional training or a change to the learning algorithm.


# Validation record for 0.4.0

- Unit tests: 18 passed (PyTorch 2.15 CPU), including the real-MNIST Task 4 regression test.
- Confirmatory Split-MNIST: 10 methods × 5 seeds (17, 23, 41, 59, 71) completed, 250 task rows; every in-process and all 50 fresh-process reloads gave max |Δlogit| = 0.
- Raw outputs: `results/split_mnist_v04/{primary,baselines}/metrics.csv` and `run_metadata.json`.
