# REWRITE-MoE: Bounded, Self-Allocated Plasticity in a Mixture of Experts for Continual Learning

*Technical report, v0.4.0. Every number below comes from `results/split_mnist_v04/*/metrics.csv` (git commit recorded in `run_metadata.json`). Nothing is simulated.*

## Abstract

We study whether a Mixture of Experts (MoE) with a fixed pool of low-rank update slots can manage its own learning capacity during class-incremental learning. REWRITE-MoE combines top-k routing, 16 low-rank slots that the model reassigns between experts after each task, a transactional guard that backtracks updates that raise replay loss by more than 0.02 nats, and checkpoint persistence verified by reloading in a separate process. On Split-MNIST (5 tasks, 5 seeds), the full system reaches 90.97 ± 1.09% final average accuracy against 91.28 ± 0.84% for an architecture-matched replay baseline (paired difference −0.32 pp, sd 0.85, better on 3/5 seeds). Ablations show no measurable benefit from either allocation or the guard at this scale. Capacity stays fixed (1,194,924 parameters, 16 slots) and all 50 fresh-process reloads reproduce logits exactly. We also identify and fix a failure in v0.3, where an epoch-long guard transaction erased learning of an entire task. The central hypothesis, that self-managed capacity improves retention, is **not supported** by this evidence.

## 1. Introduction

Sequential training overwrites earlier knowledge (catastrophic forgetting). REWRITE-MoE asks whether a network with a fixed learning budget can decide *where* to spend it and *when* to refuse an update, and whether that self-management helps retention. We report the mechanism, a controlled comparison against matched baselines, and the failure analysis that preceded it.

## 2. Related work

Every component has substantial prior work; the contribution here is the combination and its measurement, not any single mechanism.

- **Sparse MoE.** Top-k gated experts (Shazeer et al., 2017; Fedus et al., 2021, Switch Transformer). Our implementation computes every expert, so it inherits routing behaviour but not the compute savings.
- **Low-rank adaptation.** LoRA (Hu et al., 2021) adds trainable low-rank residuals; AdaLoRA (Zhang et al., 2023) reallocates rank budget across weight matrices by importance. Our slot reallocation is a coarse, expert-level analogue of budgeted rank allocation.
- **Replay.** Experience replay with small episodic memories (Rolnick et al., 2019; Chaudhry et al., 2019) and Dark Experience Replay, DER++ (Buzzega et al., 2020).
- **Constrained updates.** GEM (Lopez-Paz & Ranzato, 2017) and A-GEM (Chaudhry et al., 2019) constrain updates so loss on episodic memory does not increase. Our guard enforces a similar constraint after the fact, by backtracking line search on the parameter displacement instead of gradient projection.
- **Regularisation and isolation.** EWC (Kirkpatrick et al., 2017); parameter isolation and expansion (Progressive Networks, Rusu et al., 2016; PackNet, Mallya & Lazebnik, 2018; Expert Gate, Aljundi et al., 2017).
- **Evaluation.** We follow the class-incremental Split-MNIST scenario (van de Ven & Tolias, 2019; Hsu et al., 2018): no task identity at test time, global 10-way labels.

A full literature search has not been done; claims of novelty should wait for one.

## 3. Problem formulation

A learner sees tasks T1…T5 in order, each with two MNIST digit classes (order for task seed 17: {7,3}, {0,5}, {1,9}, {2,4}, {6,8}). After task *t* it is evaluated on all seen tasks, giving matrix *a*<sub>t,j</sub>. We report final average accuracy (mean of *a*<sub>5,j</sub>), forgetting (mean over *j*<5 of max<sub>k</sub> *a*<sub>k,j</sub> − *a*<sub>5,j</sub>, clipped at 0) and backward transfer (*a*<sub>5,j</sub> − *a*<sub>j,j</sub>). The trainable parameter count must not grow.

## 4. Architecture (as implemented)

- **Router**: 784→128→4 MLP, softmax, top-2, renormalised weights; load-balance auxiliary loss (0.01).
- **Experts**: four 784→256→256→10 GELU MLPs. All are evaluated per input.
- **Slots**: matrices A (16×784) and B (16×256); slot *s* owned by expert *o(s)* adds (A<sub>s</sub>·x)B<sub>s</sub> to that expert's first hidden layer.
- **Allocation** (after each task from T2): score = 0.5·routing share + 0.5·normalised first-layer gradient norm over 8 batches; move one slot from the lowest-scoring expert with >1 slot to the highest-scoring one. The moved slot keeps its trained values. In `rewrite_moe` the move is undone if replay loss rises >0.02.
- **Guard** (v0.4): every 10 optimiser steps, if replay loss exceeds its pre-transaction value + 0.02, try scales ½…1/256 of the displacement and keep the largest within budget; else restore model and optimiser.
- **Persistence**: after every task, atomic checkpoint (model, optimiser, replay buffer, RNG), reload into a fresh instance and compare logits (fail above 1e-6); after the final task, also reload in a separate Python process.

Figure 1: `results/figures/fig1_architecture.png`.

## 5. Methodology: diagnosing the v0.3 Task 4 collapse

The v0.3 pilot showed 0% accuracy on Task 4 for `rewrite_moe` although the guard "accepted" every epoch. Per-transaction diagnostics added in v0.4 (candidate vs kept accuracy on a fixed 512-image probe of the current task; replay loss before, candidate and kept) showed, for seed 17:

| Task 4, epoch | Replay loss before | Candidate | Kept scale | Current-task acc., candidate → kept |
|---|---:|---:|---:|---:|
| 1 | 0.0086 | 0.0464 | 1/8 | 98.8% → 0.0% |
| 2 | 0.0238 | 0.0666 | 1/16 | 98.8% → 0.2% |

The candidate had learned the task; the guard kept only a small fraction of a ~93-step displacement, which in weight space does not move the new-class logits enough to win any argmax. "Accepted" therefore hid a near-total rejection. Task 4 data then entered the replay buffer and was learned during Task 5, which is why the v0.3 final average still looked normal. Bounding each transaction to 10 steps, with the same 0.02 budget, restores Task 4 to 98.9% while the guard still backtracks 40% of transactions (156/390 across seeds). Regression tests: `tests/test_task4_regression.py`.

## 6. Experimental protocol

Split-MNIST, seeds 17, 23, 41, 59, 71; 2 epochs per task, batch 128, AdamW (lr 1e-3, wd 1e-4), replay capacity 1000 with 64 replay examples per batch, `configs/split_mnist.json`. The four adapter-MoE variants share architecture, parameter count, optimiser, replay and schedule and differ only in guard and allocation. CPU (4 cores; two runs in parallel), PyTorch 2.15.

## 7. Results

| Method | Final avg. acc. (%) | Forgetting (pp) | Time (s) | Params |
|---|---:|---:|---:|---:|
| moe_replay (baseline) | 91.28 ± 0.84 | 9.73 ± 1.10 | 24.7 | 1,194,924 |
| **rewrite_moe** | 90.97 ± 1.09 | 10.05 ± 1.30 | 33.3 | 1,194,924 |
| moe_guard | 91.25 ± 0.63 | 9.69 ± 0.76 | 32.4 | 1,194,924 |
| moe_allocate | 90.97 ± 0.95 | 10.10 ± 1.31 | 25.0 | 1,194,924 |
| replay (MLP) | 91.23 ± 0.49 | 9.51 ± 0.61 | 14.1 | 269,322 |
| DER++ (MoE, no slots) | **94.59 ± 0.33** | **4.37 ± 0.50** | 22.8 | 1,178,284 |
| EWC | 19.83 ± 0.02 | 99.26 ± 0.05 | 14.2 | 269,322 |
| MoE, no replay | 19.88 ± 0.02 | 99.37 ± 0.10 | 15.5 | 1,178,284 |
| fine-tune | 19.82 ± 0.01 | 99.28 ± 0.07 | 9.6 | 269,322 |

Per-seed final accuracy (rewrite_moe / moe_replay): 17: 90.47/91.83 · 23: 91.30/91.02 · 41: 89.65/90.76 · 59: 92.59/92.44 · 71: 90.82/90.36.

Accuracy matrices, progression and forgetting: Figures 3–5. Storage per run (rewrite_moe): parameters 4.78 MB, optimiser state 9.56 MB, replay buffer 3.14 MB, checkpoint 17.83 MB. Persistence: 250 in-process and 50 fresh-process reloads, maximum |Δlogit| = 0 (Figure 8).

## 8. Ablations

- **Allocation** (rewrite_moe − moe_guard): −0.28 pp (sd 0.64). All 20 proposed moves were made and kept in both allocation variants; no accuracy benefit.
- **Guard** (moe_guard − moe_replay forgetting): −0.03 pp (sd 0.44). The guard is active (162/390 transactions backtracked, none rejected) but does not change outcomes measurably, at +31% algorithm time.

## 9. Limitations

- One dataset; the protocol requires a second real benchmark before any general claim.
- Dense compute: no sparse-compute efficiency can be claimed.
- The guard protects a ≤1000-example replay sample, not all past data; it is not a retention guarantee.
- Moved slots carry trained weights into a new expert; a fresh or zero-initialised slot is an untested alternative.
- EWC at strength 100 performs like fine-tuning, consistent with EWC's known weakness in class-incremental settings; it was not tuned.
- Fixed trainable capacity is not fixed storage: replay, optimiser state and checkpoints are reported separately.
- Five seeds give little statistical power; differences under ~1 pp are not distinguishable here.

## 10. Discussion

At this scale the replay buffer does nearly all the work: a plain MLP with replay matches every adapter-MoE variant with 4.4× fewer parameters, and logit-distillation replay (DER++) beats them all by ~3.3 pp. The guard's budget is rarely the binding constraint once transactions are short, and one-slot-per-task reallocation is too small a change to matter. Directions with a plausible mechanism: guard budgets defined relative to per-class replay loss, allocation that initialises moved slots, combining the slot pool with DER++-style logit replay, and harder benchmarks (Split-CIFAR-100) where capacity is actually scarce.

## 11. Conclusion

REWRITE-MoE keeps its trainable capacity fixed and its learned state exactly reproducible across process restarts (H1, H5 supported). On Split-MNIST it does not improve accuracy or forgetting over a matched replay baseline, and neither allocation nor the guard shows a measurable contribution (primary hypothesis, H2–H4 not supported at this scale). The most useful finding is diagnostic: an update guard that judges long transactions can silently block all learning of a task while reporting acceptance.

## References

Aljundi, Chakravarty & Tuytelaars (2017). Expert Gate. CVPR. · Buzzega et al. (2020). Dark Experience for General Continual Learning. NeurIPS. · Chaudhry et al. (2019). Efficient Lifelong Learning with A-GEM. ICLR. · Chaudhry et al. (2019). On Tiny Episodic Memories in Continual Learning. arXiv:1902.10486. · Fedus, Zoph & Shazeer (2021). Switch Transformers. arXiv:2101.03961. · Hsu et al. (2018). Re-evaluating Continual Learning Scenarios. arXiv:1810.12488. · Hu et al. (2021). LoRA. arXiv:2106.09685. · Kirkpatrick et al. (2017). Overcoming catastrophic forgetting in neural networks. PNAS. · Lopez-Paz & Ranzato (2017). Gradient Episodic Memory. NeurIPS. · Mallya & Lazebnik (2018). PackNet. CVPR. · Rolnick et al. (2019). Experience Replay for Continual Learning. NeurIPS. · Rusu et al. (2016). Progressive Neural Networks. arXiv:1606.04671. · Shazeer et al. (2017). Outrageously Large Neural Networks. ICLR. · van de Ven & Tolias (2019). Three scenarios for continual learning. arXiv:1904.07734. · Zhang et al. (2023). AdaLoRA. ICLR.
