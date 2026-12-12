# REWRITE-MoE

**Research code status: implemented experimental system; scientific hypothesis unvalidated.** This repository tests whether a fixed-parameter Mixture of Experts can learn sequential tasks while autonomously reallocating a fixed pool of low-rank plasticity slots, protecting stored examples with a transactional update guard, and persisting the learned state across process restarts.

## v0.4.0 results (Split-MNIST, 5 seeds, real data)

| Method | Final avg. accuracy | Forgetting |
|---|---:|---:|
| moe_replay (matched baseline) | 91.28 ± 0.84% | 9.73 ± 1.10 pp |
| rewrite_moe (proposed) | 90.97 ± 1.09% | 10.05 ± 1.30 pp |
| moe_guard | 91.25 ± 0.63% | 9.69 ± 0.76 pp |
| moe_allocate | 90.97 ± 0.95% | 10.10 ± 1.31 pp |
| DER++ | 94.59 ± 0.33% | 4.37 ± 0.50 pp |

The primary hypothesis is **not supported** on Split-MNIST: rewrite_moe is −0.32 pp vs moe_replay (sd 0.85, better on 3/5 seeds). Capacity stays fixed and all 50 fresh-process reloads reproduce logits exactly. Full write-up: [`paper/REWRITE-MoE_technical_report.md`](paper/REWRITE-MoE_technical_report.md). Interactive results: open [`dashboard/index.html`](dashboard/index.html) in a browser (no server needed). Figures: `results/figures/`.

### Reproduce

```bash
pip install -r requirements.txt && python -m pytest -q
python -m src.benchmark --methods moe_replay,rewrite_moe,moe_guard,moe_allocate,frozen \
  --seeds 17,23,41,59,71 --out-dir results/split_mnist_v04/primary
python -m src.benchmark --methods finetune,replay,ewc,moe,derpp \
  --seeds 17,23,41,59,71 --out-dir results/split_mnist_v04/baselines
python -m src.figures results/split_mnist_v04/*/metrics.csv --out results/figures
python -m src.build_dashboard results/figures/results.json
```

About 20 minutes on a 4-core CPU; no GPU needed. On Kaggle, data goes to `/kaggle/working/data` automatically (`/kaggle/input` is read-only).

### Results schema

`results/figures/results.json` (`schema: rewrite-moe-results/1`) holds `summary` (per method: mean, sd and per-seed values of final metrics), `rows` (one row per method × seed × task, copied from `metrics.csv`) and `runs` (`run_metadata.json` of each run). JSON-encoded columns: `per_task_accuracy`, `expert_capacity`, `expert_route_counts`, `accepted_scales`, `guard_reasons`, `epoch_*` (one value per guard transaction).

## Research hypothesis

Can a fixed-capacity MoE improve the accuracy/forgetting trade-off in sequential learning by reallocating a fixed pool of expert-specific low-rank update slots according to routing demand and gradient signal, while rejecting reallocations that damage a finite replay-memory probe?

This is deliberately narrower and testable. Do not describe the implementation as an unrestricted self-modifying neural network or claim novelty before a literature review.

## Implemented mechanisms

1. **Sparse top-k routing:** learned router chooses top-k experts per example. This reference implementation evaluates all experts before combining selected outputs, so routing is sparse but expert computation is not yet sparse-compute efficient.
2. **Fixed plasticity pool:** `RewriteMoE` owns one global pool of low-rank A/B slots. Each slot has one expert owner. The number of slots and model parameter count remain constant when ownership changes.
3. **Capacity allocator:** at task boundaries, estimates expert scores from routing demand and first-layer gradient norms, then proposes moving one slot from a low-score donor to a high-score receiver. Each expert retains at least `min_rank_per_expert` slots.
4. **Transactional protection:** an update epoch or slot move is accepted only if loss on the finite replay-memory probe does not worsen beyond `rewrite_tolerance`; otherwise model (and, for training epochs, optimizer) state is restored.
5. **Persistence check:** after each task, save a checkpoint, instantiate a fresh model, reload it, and compare logits on a fixed probe batch.
6. **Baselines and ablations:** frozen MLP, sequential fine-tuning MLP, MLP + reservoir replay, EWC MLP, standard MoE, static adapter MoE + replay (`moe_replay`), static adapter MoE + guarded epochs (`moe_guard`), adaptive allocation without guards (`moe_allocate`), and the full guarded adaptive method (`rewrite_moe`), plus MoE + DER++-style supervised/logit replay.
7. **Datasets:** Split-MNIST and Split-Fashion-MNIST (class incremental), Permuted-MNIST (domain incremental), Split-CIFAR-100 (10 class-incremental tasks with a compact CNN), and synthetic offline smoke-test data.

### Fair primary comparison

All four adapter-MoE variants instantiate the **same model architecture, parameter shapes, adapter pool size, replay capacity, optimizer, task order, and training schedule**. `moe_replay` keeps ownership fixed and has no guard; `moe_guard` adds the epoch-level replay-loss guard but keeps ownership fixed; `moe_allocate` reallocates slots without either guard; `rewrite_moe` combines guarded updates and guarded reallocation. This ablation structure separates the value of each mechanism.

## Limitations and claim discipline

- Replay memory is finite and stores training examples. This is not memory-free continual learning.
- The update guard is evaluated on replay memory, not an independent validation set. It can overfit the stored probe and does not guarantee retention on the full old-task distribution.
- The capacity controller moves low-rank adapter slots between experts; it does not grow or prune the base expert networks.
- The current Split-MNIST, Fashion-MNIST, and CIFAR-100 benchmarks use known task boundaries for training. Permuted-MNIST is also delivered as sequential task datasets; fully boundary-free online learning is not yet implemented.
- The `frozen` MLP is trained on the first task only and is a lower-bound reference, not a competitive continual-learning method.
- The MoE reference evaluates every expert before top-k combination. Do not claim sparse FLOP/latency savings.
- `synthetic` is only a software smoke test. It is intentionally easy and is not scientific evidence.
- The repository has not run the real MNIST benchmark in the build environment because dataset download was unavailable. Kaggle execution is required for real benchmark evidence.
- CUDA determinism varies by device, driver, and library. Record the generated `run_metadata.json` and report mean ± standard deviation across seeds.

## Setup

Use Python 3.10+ and install a PyTorch/torchvision pair appropriate for your environment. Then:

```bash
pip install -r requirements.txt
python -m pytest -q
```

## Offline smoke test

```bash
python -m src.benchmark --dataset synthetic \
  --methods rewrite_moe,moe_replay,ewc,derpp --seeds 17 \
  --config configs/split_mnist.json --out-dir results/smoke
python -m src.aggregate results/smoke/metrics.csv
```

All synthetic classes are intentionally easy; a score near 100% only validates the pipeline.

## Real Kaggle experiment

1. Upload the repository ZIP as a Kaggle Dataset.
2. Create a Notebook, attach that Dataset, enable Internet for the first torchvision download, and select a GPU if available.
3. Extract and install:

```python
!unzip -q /kaggle/input/<your-dataset-name>/rewrite-moe.zip -d /kaggle/working/
%cd /kaggle/working/rewrite-moe
!pip install -r requirements.txt
!python -m pytest -q
```

4. Run the primary architecture-matched comparison first:

```python
!python -m src.benchmark --dataset split_mnist \
  --methods moe_replay,rewrite_moe --seeds 17 \
  --config configs/split_mnist.json \
  --out-dir /kaggle/working/results/primary_pilot
```

5. If the pilot completes, run all baselines and at least five seeds:

```python
!python -m src.benchmark --dataset split_mnist \
  --methods frozen,finetune,replay,ewc,moe,moe_replay,moe_guard,moe_allocate,derpp,rewrite_moe \
  --seeds 17,23,41,59,71 --config configs/split_mnist.json \
  --out-dir /kaggle/working/results/split_mnist_final
!python -m src.aggregate /kaggle/working/results/split_mnist_final/metrics.csv
!python -m src.plot_results /kaggle/working/results/split_mnist_final/metrics.csv \
  --metric average_accuracy --out /kaggle/working/results/accuracy.png
```

6. Run additional datasets independently:

```python
!python -m src.benchmark --dataset split_fashion_mnist --methods moe_replay,rewrite_moe --seeds 17,23,41,59,71 --out-dir /kaggle/working/results/fashion
!python -m src.benchmark --dataset permuted_mnist --methods moe_replay,rewrite_moe --seeds 17,23,41,59,71 --out-dir /kaggle/working/results/permuted
!python -m src.benchmark --dataset split_cifar100 --methods moe_replay,rewrite_moe --seeds 17,23,41 --config configs/split_cifar100.json --out-dir /kaggle/working/results/cifar100
```

7. If Kaggle interrupts the run, repeat the exact command with `--resume`, keeping the same output directory and configuration. The runner resumes from the last completed task checkpoint for each method/seed. Use a new output directory to start a clean run.
8. Download `metrics.csv`, `metrics_summary.csv`, `run_metadata.json`, plots, and checkpoints. Preserve the notebook and exact configuration with the results.

## Reproducibility

- Fixed seeds are set for Python, NumPy, CPU PyTorch, and CUDA PyTorch.
- Deterministic cuDNN settings and `torch.use_deterministic_algorithms(..., warn_only=True)` are enabled by default.
- Each row records method, dataset, seed, task index, accuracy, forgetting, timing, parameter count, parameter bytes, replay memory bytes, allocation decisions, expert capacities, and checkpoint reload error.
- `run_metadata.json` records package/runtime/device/config/command details.
- `src.aggregate` emits `metrics_summary.csv` and paired comparisons against `moe_replay` in `metrics_paired_comparisons.csv`, including paired bootstrap 95% intervals and sign-flip permutation p-values.
- Final results must use multiple seeds and report mean ± standard deviation. Do not select the best seed.

## Predeclared ablations

```bash
python scripts/run_ablations.py --dataset split_mnist --seeds 17,23,41,59,71
```

The script tests rank budgets 8/16/32, replay capacities 250/1000/2000, and guard tolerances 0/0.02/0.05 across all four adapter-MoE variants. This separates fixed allocation, guarded updates, unguarded allocation, and the complete method. Run pilot ablations before committing to a full multi-seed sweep if Kaggle compute is limited.

## Metrics

- `task_accuracy`: accuracy on the current task.
- `average_accuracy`: mean accuracy over all tasks seen so far.
- `forgetting`: mean maximum historical accuracy minus current accuracy on earlier tasks.
- `parameter_count`: actual model parameter count; should remain constant across REWRITE-MoE tasks.
- `expert_capacity`: rank-slot count per expert; its sum must equal `rank_budget`.
- `allocation_moved` / `allocation_accepted`: proposed and accepted slot reassignments.
- `accepted_epochs` / `rolled_back_epochs`: transactional training outcomes.
- `replay_buffer_bytes`: stored input/label/logit bytes (does not include Python object overhead).
- `restart_max_logit_error`: maximum logit difference after checkpoint reload; expected 0 or floating-point tolerance.
- `algorithm_seconds`: training + replay-memory update + capacity-allocation time; evaluation time is excluded.

## Repository layout

```text
configs/          MNIST and CIFAR-100 experiment configurations
src/data.py       Split, Fashion, Permuted, CIFAR-100 and synthetic task streams
src/models.py     MLP, sparse MoE, fixed-pool RewriteMoE
src/replay.py     reservoir replay
src/regularizers.py EWC and DER++-style logit replay memory
src/train.py      training, guarded updates, capacity allocation
src/metrics.py    accuracy and continual-learning metrics
src/benchmark.py  multi-method, multi-seed benchmark runner
src/aggregate.py  mean/std aggregation
src/plot_results.py benchmark plots
RESEARCH_PROTOCOL.md preregistered hypotheses and acceptance criteria
scripts/          smoke, benchmark and ablation runners
tests/            unit and mechanism tests
```

## Research success criteria

Do not call the hypothesis successful merely because the code runs. A credible result requires REWRITE-MoE to improve the accuracy–forgetting trade-off over the architecture-matched `moe_replay` baseline across multiple seeds, with fixed parameter count and fully reported replay memory and compute. Include ablations showing that allocation and the guard each contribute. If it does not outperform the baseline, report that honestly and revise the hypothesis.
