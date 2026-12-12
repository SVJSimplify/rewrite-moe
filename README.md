# REWRITE-MoE

> v0.4.0: Task 4 fix, 5-seed Split-MNIST results, figures, dashboard and technical report live under [`project/`](project/README.md).

**Research code status: experimental implementation; scientific hypothesis not yet validated.**

REWRITE-MoE tests whether a fixed-capacity Mixture of Experts (MoE) can learn sequential tasks while reallocating a fixed pool of low-rank plasticity slots, protecting previous capabilities with a transactional update guard, and persisting learned parameters across process restarts.

## Research question

Can a fixed-capacity MoE improve the accuracy/forgetting trade-off in sequential learning by reallocating expert-specific low-rank update slots according to routing demand and gradient signal, while rejecting changes that damage a finite replay-memory probe?

This is deliberately narrower and testable. Do not describe the implementation as an unrestricted self-modifying neural network or claim novelty before a literature review.

## Intended mechanisms

1. **Top-k expert routing.** A learned router selects experts for each example. The reference implementation evaluates all experts before combining selected outputs; routing is sparse, but expert computation is not yet sparse-compute efficient.
2. **Fixed plasticity pool.** A global pool of low-rank A/B slots has expert ownership. Ownership can change without increasing slot count or model parameter count.
3. **Capacity allocator.** At task boundaries, routing demand and gradient norms inform a proposed slot transfer. Each expert retains a minimum capacity.
4. **Transactional guard.** Updates and reallocations are accepted only when loss on a finite replay-memory probe remains within a configured tolerance; otherwise state is restored.
5. **Persistence check.** Checkpoints are reloaded into a fresh model and compared on a fixed probe batch.
6. **Baselines and ablations.** Frozen and fine-tuned MLPs, replay, EWC, standard MoE, guarded and unguarded adapter-MoE variants, and DER++-style replay.
7. **Task streams.** Split-MNIST, Split-Fashion-MNIST, Permuted-MNIST, Split-CIFAR-100, and synthetic smoke-test data.

## Research discipline

- Replay memory is finite and stores training examples. This is not memory-free continual learning.
- The guard checks replay memory, not an independent validation distribution; it cannot guarantee retention across the full old-task distribution.
- Task boundaries are supplied during training. The current protocol is not boundary-free online learning.
- The MoE reference evaluates all experts; do not claim sparse FLOP or latency savings.
- Synthetic smoke tests validate software behavior, not research claims.
- No real-dataset result should be reported until the Kaggle benchmarks have completed. Report all seeds, mean ± standard deviation, wall time, parameter bytes, replay-buffer bytes, and checkpoint size.

## Local setup

Use Python 3.10+ and install a PyTorch/torchvision pair appropriate for your environment:

```bash
pip install -r requirements.txt
python -m pytest -q
```

## Kaggle experiment outline

1. Upload the project source package as a Kaggle Dataset, attach it to a Notebook, enable Internet for the initial torchvision dataset download, and select a GPU if available.
2. Extract the package, install dependencies, and run `python -m pytest -q`.
3. Start with the architecture-matched pilot (`moe_replay` vs `rewrite_moe`) on Split-MNIST and one seed.
4. Only after the pilot completes, run all baselines with seeds `17,23,41,59,71`.
5. Aggregate metrics and preserve `metrics.csv`, `metrics_summary.csv`, `run_metadata.json`, plots, checkpoints, notebook, and exact configuration.

Example full comparison command:

```bash
python -m src.benchmark --dataset split_mnist \
  --methods frozen,finetune,replay,ewc,moe,moe_replay,moe_guard,moe_allocate,derpp,rewrite_moe \
  --seeds 17,23,41,59,71 --config configs/split_mnist.json \
  --out-dir results/split_mnist_final
python -m src.aggregate results/split_mnist_final/metrics.csv
python -m src.plot_results results/split_mnist_final/metrics.csv \
  --metric average_accuracy --out results/accuracy.png
```

For an interrupted run, repeat the exact benchmark command with `--resume` and the same output directory. Use a new output directory for a clean run.

## Success criteria

The hypothesis is not successful merely because the code runs. A credible result requires an improved accuracy–forgetting trade-off over the architecture-matched `moe_replay` baseline across multiple seeds, fixed parameter count, transparent replay and compute costs, and ablations showing that both allocation and guarding contribute. Negative results must be reported honestly.

See [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md) for the predeclared comparison and acceptance criteria.
