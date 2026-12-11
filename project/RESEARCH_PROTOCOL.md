# REWRITE-MoE experimental protocol

## Primary hypothesis

Under a fixed model parameter count and identical replay memory, optimizer, task stream, and training schedule, the full REWRITE-MoE controller (`rewrite_moe`) improves the final average accuracy / forgetting trade-off over the static adapter-MoE replay baseline (`moe_replay`).

## Confirmatory comparison

- Primary pair: `rewrite_moe` vs `moe_replay`.
- Mechanism ablations: `moe_guard` (guard only) and `moe_allocate` (allocator without guards).
- Additional baselines: fine-tuning, replay, EWC, standard MoE, DER++-style replay, frozen lower bound.
- All four adapter-MoE variants use identical model shapes, parameter counts, replay capacity, task order, optimizer, and number of epochs.
- Use the same five seeds: 17, 23, 41, 59, 71 for confirmatory runs. Pilot runs may use one seed but must not be presented as confirmatory evidence.

## Primary and secondary outcomes

1. Primary: final average accuracy across all tasks.
2. Secondary: final average forgetting (signed legacy definition), nonnegative forgetting, and backward transfer (final task accuracy minus accuracy immediately after first learning that task). Report all three; negative signed forgetting indicates positive backward transfer and must not be silently clipped.
3. Efficiency: algorithm wall time, parameter bytes, replay-buffer bytes, and checkpoint bytes.
4. Mechanism: accepted/rejected epochs, accepted/rejected slot reallocations, and per-expert capacity histories.
5. Persistence: maximum logit difference after loading the saved checkpoint into a fresh model.

Report all seeds, mean ± standard deviation, and paired per-seed differences. `src.aggregate` additionally computes paired bootstrap 95% confidence intervals and paired sign-flip permutation p-values against `moe_replay`. Treat these inferential statistics cautiously with only five seeds; effect sizes and consistency matter more than a threshold p-value.

## Data and task protocol

- Split-MNIST: five class-incremental tasks, two classes per task, global 10-way labels.
- Split-Fashion-MNIST: same protocol with Fashion-MNIST.
- Permuted-MNIST: five domain-incremental tasks with independent pixel permutations and all ten classes in every task.
- Split-CIFAR-100: ten class-incremental tasks, ten classes per task, global 100-way labels.
- Task boundaries are supplied to the training protocol for these experiments. No task ID is provided to the model at inference. Do not describe this as boundary-free continual learning.

## Acceptance criteria

The project has not established scientific success until:

- The full method beats the static adapter baseline on the primary metric or demonstrates a meaningful accuracy/forgetting trade-off across seeds.
- Parameter count is constant over the task stream and equal across adapter-MoE variants.
- All replay memory and compute overheads are reported.
- The allocator and guard each show a measurable contribution in ablations.
- Checkpoint reload succeeds for every task and seed.
- Results replicate on at least two real datasets; Split-CIFAR-100 is the harder follow-up benchmark.

If the primary hypothesis fails, report the negative result and revise the mechanism. Do not tune on final test data or discard failed seeds.
