# Results report template

Do not fill this with illustrative or synthetic numbers. Use only outputs from real dataset benchmarks; synthetic smoke-test values are not research results.

## Experimental setup
- Repository commit:
- Kaggle GPU / CPU:
- Python / PyTorch / torchvision versions:
- Configuration file and hash:
- Seeds:
- Dataset, task protocol, and task-order seed:

## Main results
Report mean ± standard deviation across seeds for final average accuracy, forgetting, and wall-clock training time. Include per-task accuracy curves.

## Persistence
Report maximum restart logit error and post-reload task accuracies.

## Capacity and memory
Report parameter count, checkpoint bytes, replay-buffer examples, and replay-buffer bytes. Do not conflate fixed parameter count with fixed total memory.

## Ablations
- Fixed allocation (`moe_replay`):
- Guard only (`moe_guard`):
- Allocation without guards (`moe_allocate`):
- Full method (`rewrite_moe`):
- Rank budgets:
- Replay capacities:
- Guard tolerances:
- Expert counts / top-k:

## Limitations
Describe negative results, failed seeds, hardware differences, and any deviations from the preregistered protocol.
