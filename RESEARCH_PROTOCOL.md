# REWRITE-MoE experimental protocol

## Primary hypothesis

Under a fixed model parameter count and identical replay memory, optimizer, task stream, and training schedule, the full REWRITE-MoE controller (`rewrite_moe`) improves the final average accuracy / forgetting trade-off over the static adapter-MoE replay baseline (`moe_replay`).

## Confirmatory comparison

- Primary pair: `rewrite_moe` vs `moe_replay`.
- Mechanism ablations: `moe_guard` (guard only) and `moe_allocate` (allocator without guards).
- Additional baselines: fine-tuning, replay, EWC, standard MoE, DER++-style replay, frozen lower bound.
- The four adapter-MoE variants must use identical model shapes, parameter counts, replay capacity, task order, optimizer, and epoch count.
- Confirmatory seeds: 17, 23, 41, 59, 71. A one-seed pilot is not confirmatory evidence.

## Outcomes

1. Primary: final average accuracy across all tasks.
2. Secondary: final average forgetting.
3. Efficiency: algorithm wall time, parameter bytes, replay-buffer bytes, checkpoint bytes.
4. Mechanism: accepted/rejected epochs, accepted/rejected slot reallocations, expert capacity histories.
5. Persistence: maximum logit difference after loading a checkpoint into a fresh model.

Report all seeds, mean ± standard deviation, and paired per-seed differences. With only five seeds, interpret inferential statistics cautiously; effect sizes and consistency matter more than a threshold p-value.

## Data protocol

- Split-MNIST: five class-incremental tasks, two classes per task, global 10-way labels.
- Split-Fashion-MNIST: same protocol with Fashion-MNIST.
- Permuted-MNIST: five domain-incremental tasks with independent pixel permutations and all ten classes per task.
- Split-CIFAR-100: ten class-incremental tasks, ten classes per task, global 100-way labels.
- Task boundaries are supplied to training. No task ID is supplied to the model at inference. This is not boundary-free continual learning.

## Acceptance criteria

Scientific success requires:
- Improvement over the static adapter baseline on the primary metric or a meaningful accuracy/forgetting trade-off across seeds.
- Constant parameter count over the task stream and equality across adapter-MoE variants.
- Transparent reporting of replay-memory and compute overheads.
- Measurable contribution from both allocator and guard in ablations.
- Successful checkpoint reload for every task and seed.
- Replication on at least two real datasets; Split-CIFAR-100 is the harder follow-up.

If the primary hypothesis fails, report the negative result and revise the mechanism. Do not tune on final test data or discard failed seeds.
