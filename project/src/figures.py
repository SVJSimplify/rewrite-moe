"""Publication figures and dashboard data from benchmark metrics.csv files.

Usage: python -m src.figures RESULTS_CSV [RESULTS_CSV ...] --out results/figures
Every plotted number is read from the given CSVs; nothing is simulated.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BG, PANEL, GRID, FG, MUTED = "#0e1013", "#15181d", "#262b33", "#f2f4f7", "#8b93a1"
CYAN, TEAL, AMBER, RED = "#22d3ee", "#14b8a6", "#f5b84a", "#f06470"
METHOD_COLORS = {"moe_replay": MUTED, "rewrite_moe": CYAN, "moe_guard": TEAL, "moe_allocate": AMBER,
                 "replay": "#5b6472", "derpp": "#7d8796", "ewc": "#4a525e", "finetune": RED,
                 "moe": "#3b424d", "frozen": "#2f353e"}
PRIMARY = ["moe_replay", "rewrite_moe", "moe_guard", "moe_allocate"]


def style():
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
        "axes.edgecolor": GRID, "axes.labelcolor": FG, "axes.titlecolor": FG, "text.color": FG,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.grid": True, "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.titleweight": "bold", "legend.frameon": False, "axes.spines.top": False,
        "axes.spines.right": False})


def save(fig, out, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df["per_task"] = df["per_task_accuracy"].apply(json.loads)
    for col in ("fresh_process_max_logit_error", "optimizer_state_bytes"):
        if col not in df:
            df[col] = np.nan
    return df


def acc_matrix(df, method, seed=None):
    sub = df[df.method == method]
    seeds = [seed] if seed is not None else sorted(sub.seed.unique())
    mats = []
    for s in seeds:
        rows = sub[sub.seed == s].sort_values("task_index")
        n = len(rows)
        m = np.full((n, n), np.nan)
        for i, accs in enumerate(rows.per_task):
            m[i, :len(accs)] = accs
        mats.append(m)
    return np.nanmean(mats, axis=0), len(seeds)


def final_table(df):
    fin = df.sort_values("task_index").groupby(["method", "seed"]).tail(1)
    return fin


def fig_architecture(out):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.7); ax.axis("off")
    def box(x, y, w, h, label, sub="", color=FG, edge=GRID):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=PANEL, ec=edge, lw=1.2))
        ax.text(x + w / 2, y + h / 2 + (0.12 if sub else 0), label, ha="center", va="center", color=color, fontsize=10, weight="bold")
        if sub:
            ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", color=MUTED, fontsize=7.5)
    def arrow(a, b, color=MUTED, style="-|>", ls="-"):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle=style, color=color, lw=1.1, ls=ls))
    box(0.2, 2.0, 1.2, 0.8, "Input", "28x28 image")
    box(1.9, 2.0, 1.4, 0.8, "Router", "softmax, top-k=2", CYAN, CYAN)
    for i in range(4):
        box(3.9, 0.95 + i * 0.75, 1.6, 0.6, f"Expert {i+1}", "784-256-256-10")
    box(3.3, 0.05, 2.8, 0.6, "Update slots", "16 low-rank A/B pairs, 1 owner each", TEAL, TEAL)
    box(6.5, 0.05, 2.4, 0.6, "Allocation controller", "routing + gradient demand", AMBER, AMBER)
    box(8.5, 2.0, 1.2, 0.8, "Output", "weighted top-k")
    box(8.2, 3.45, 2.6, 0.7, "Transactional guard", "replay-loss budget 0.02", CYAN, CYAN)
    box(8.2, 0.85, 2.6, 0.7, "Replay memory", "reservoir, 1000 examples")
    box(0.2, 0.35, 2.6, 0.7, "Checkpoint + fresh reload", "max |logit diff| measured")
    arrow((1.4, 2.4), (1.9, 2.4))
    for i in range(4):
        y = 1.25 + i * 0.75
        arrow((3.3, 2.4), (3.9, y))
        arrow((5.5, y), (8.5, 2.4))
    arrow((4.7, 0.65), (4.7, 0.95), TEAL)
    arrow((6.5, 0.35), (6.1, 0.35), AMBER, ls="--")
    arrow((10.4, 1.55), (10.4, 3.45), MUTED, ls="--")
    arrow((8.2, 3.8), (5.6, 3.6), CYAN, ls="--")
    ax.text(5.9, 3.85, "accept / backtrack / reject", color=CYAN, fontsize=7.5)
    ax.text(0.2, 4.4, "REWRITE-MoE", fontsize=15, weight="bold", color=FG)
    ax.text(0.2, 4.12, "All experts are evaluated each forward pass; routing is sparse, compute is not.", fontsize=8, color=MUTED)
    save(fig, out, "fig1_architecture")


def fig_timeline(df, out, method="rewrite_moe"):
    m, n_seeds = acc_matrix(df, method)
    n = m.shape[0]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for j in range(n):
        xs = np.arange(j, n); ys = m[j:, j]
        ax.plot(xs + 1, ys * 100, "-o", color=plt.cm.cool(j / max(1, n - 1)), lw=1.6, ms=4, label=f"Task {j+1}")
    for k in range(1, n + 1):
        ax.axvline(k, color=GRID, lw=0.8)
    ax.set_xticks(range(1, n + 1), [f"after T{k}" for k in range(1, n + 1)])
    ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(0, 102)
    ax.set_title(f"Sequential learning timeline · {method} · mean of {n_seeds} seeds")
    ax.legend(ncol=n, loc="lower left", fontsize=8)
    save(fig, out, "fig2_timeline")


def fig_matrices(df, out):
    methods = [m for m in ["moe_replay", "rewrite_moe"] if m in set(df.method)]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("rw", ["#1b2028", "#155e75", CYAN, "#e6fbff"])
    fig, axes = plt.subplots(1, len(methods), figsize=(5.2 * len(methods), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, method in zip(axes, methods):
        m, ns = acc_matrix(df, method)
        im = ax.imshow(m * 100, cmap=cmap, vmin=80, vmax=100)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if not np.isnan(m[i, j]):
                    ax.text(j, i, f"{m[i, j]*100:.1f}", ha="center", va="center", fontsize=8,
                            color=BG if m[i, j] > 0.95 else FG)
        ax.set_xticks(range(m.shape[1]), [f"T{j+1}" for j in range(m.shape[1])])
        ax.set_yticks(range(m.shape[0]), [f"after T{i+1}" for i in range(m.shape[0])])
        ax.set_xlabel("Evaluated task"); ax.grid(False)
        ax.set_title(f"{method} · mean of {ns} seeds")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Accuracy (%) · scale 80–100, lower values clipped")
    save(fig, out, "fig3_accuracy_matrices")


def fig_progression(df, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    for method in [m for m in PRIMARY if m in set(df.method)]:
        g = df[df.method == method].groupby("task_index")["average_accuracy"]
        mu, sd = g.mean() * 100, g.std().fillna(0) * 100
        ax.plot(mu.index + 1, mu, "-o", color=METHOD_COLORS[method], label=method, lw=1.8, ms=4)
        ax.fill_between(mu.index + 1, mu - sd, mu + sd, color=METHOD_COLORS[method], alpha=0.15, lw=0)
    ax.set_xlabel("Tasks learned"); ax.set_ylabel("Average accuracy on seen tasks (%)")
    ax.set_title("Average accuracy progression (mean ± sd)"); ax.legend()
    save(fig, out, "fig4_accuracy_progression")


def fig_forgetting(df, out):
    fin = final_table(df)
    methods = [m for m in PRIMARY + ["replay", "derpp", "ewc", "moe", "finetune"] if m in set(fin.method)]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for i, method in enumerate(methods):
        vals = fin[fin.method == method]["forgetting_nonnegative"] * 100
        ax.bar(i, vals.mean(), color=METHOD_COLORS[method], alpha=0.85, width=0.6)
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.15, 0.15, len(vals)), vals, color=FG, s=12, zorder=3)
    ax.set_xticks(range(len(methods)), methods, rotation=25, ha="right")
    ax.set_ylabel("Average forgetting (pp, lower is better)")
    ax.set_title("Final forgetting · bars = mean, dots = individual seeds")
    save(fig, out, "fig5_forgetting")


def fig_allocation(df, out, method="rewrite_moe"):
    sub = df[df.method == method]
    if sub.empty:
        return
    seeds = sorted(sub.seed.unique())
    fig, axes = plt.subplots(1, len(seeds), figsize=(2.6 * len(seeds), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, seeds):
        rows = sub[sub.seed == s].sort_values("task_index")
        caps = np.array([json.loads(c) for c in rows.expert_capacity])
        x = rows.task_index.values + 1
        ax.stackplot(x, caps.T, colors=[CYAN, TEAL, AMBER, MUTED], alpha=0.85,
                     labels=[f"E{i+1}" for i in range(caps.shape[1])])
        ax.axhline(caps.sum(1)[0], color=FG, lw=0.8, ls="--")
        ax.set_title(f"seed {s}", fontsize=9); ax.set_xticks(x)
    axes[0].set_ylabel("Slots owned (budget = dashed)")
    axes[-1].legend(loc="lower right", fontsize=7)
    fig.suptitle(f"Fixed slot pool allocation over tasks · {method}", color=FG, weight="bold")
    save(fig, out, "fig6_allocation")


def fig_guard(df, out, method="rewrite_moe", seed=None):
    sub = df[df.method == method]
    if sub.empty:
        return
    seed = seed if seed is not None else sorted(sub.seed.unique())[0]
    rows = sub[sub.seed == seed].sort_values("task_index")
    before, cand, final, scale, task = [], [], [], [], []
    for _, r in rows.iterrows():
        b, c, f, s = (json.loads(r[k]) for k in ["epoch_buffer_loss_before", "epoch_candidate_buffer_loss",
                                                  "epoch_final_buffer_loss", "accepted_scales"])
        before += b; cand += c; final += f; scale += s; task += [r.task_index + 1] * len(s)
    if not scale:
        return
    tol = 0.02
    x = np.arange(len(scale))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    a1.plot(x, cand, color=AMBER, lw=1, label="candidate replay loss")
    a1.plot(x, final, color=CYAN, lw=1.4, label="kept replay loss")
    a1.plot(x, np.array(before) + tol, color=FG, lw=0.8, ls="--", label="budget (before + 0.02)")
    a1.set_ylabel("Replay loss (nats)"); a1.legend(fontsize=8)
    colors = [CYAN if s == 1.0 else (AMBER if s > 0 else RED) for s in scale]
    a2.bar(x, scale, color=colors, width=0.9)
    a2.set_ylabel("Kept scale"); a2.set_xlabel("Guard transaction (10 steps each)")
    for t in sorted(set(task)):
        a2.axvline(task.index(t) - 0.5, color=GRID, lw=1)
        a1.text(task.index(t), a1.get_ylim()[1] * 0.95, f"T{t}", color=MUTED, fontsize=8)
    a1.set_title(f"Transactional guard decisions · {method} · seed {seed} (cyan full, amber backtracked, red rejected)")
    save(fig, out, "fig7_guard")


def fig_persistence(df, out):
    fin = final_table(df)
    methods = [m for m in PRIMARY if m in set(fin.method)]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, method in enumerate(methods):
        inproc = df[df.method == method]["restart_max_logit_error"]
        fresh = fin[fin.method == method]["fresh_process_max_logit_error"].dropna()
        ax.scatter(np.full(len(inproc), i - 0.12), inproc.clip(lower=1e-12), color=MUTED, s=14, label="in-process reload" if i == 0 else None)
        ax.scatter(np.full(len(fresh), i + 0.12), fresh.clip(lower=1e-12), color=CYAN, s=18, label="fresh-process reload" if i == 0 else None)
    ax.set_yscale("log"); ax.set_ylim(1e-13, 1e-3)
    ax.set_xticks(range(len(methods)), methods)
    ax.set_ylabel("Max |logit difference| (log)"); ax.legend(fontsize=8)
    ax.set_title("Persistence verification (0 plotted at 1e-12)")
    save(fig, out, "fig8_persistence")


def fig_resources(df, out):
    fin = final_table(df)
    methods = [m for m in PRIMARY if m in set(fin.method)]
    g = fin[fin.method.isin(methods)].groupby("method").mean(numeric_only=True).reindex(methods)
    cols = [("model_parameter_bytes", "Parameters (MB)", 1e6), ("optimizer_state_bytes", "Optimizer state (MB)", 1e6),
            ("replay_buffer_bytes", "Replay memory (MB)", 1e6), ("checkpoint_bytes", "Checkpoint (MB)", 1e6),
            ("cumulative_train_seconds", "Algorithm time (s)", 1)]
    cols = [c for c in cols if c[0] in g]
    fig, axes = plt.subplots(1, len(cols), figsize=(3 * len(cols), 3.2))
    for ax, (c, label, div) in zip(axes, cols):
        ax.bar(range(len(methods)), g[c] / div, color=[METHOD_COLORS[m] for m in methods])
        ax.set_xticks(range(len(methods)), methods, rotation=40, ha="right", fontsize=8)
        ax.set_title(label, fontsize=9)
    fig.suptitle("Capacity, storage and time (mean over seeds, CPU)", color=FG, weight="bold")
    save(fig, out, "fig9_resources")


def summary(df):
    fin = final_table(df)
    out = {}
    for method, g in fin.groupby("method"):
        out[method] = {k: {"mean": float(g[k].mean()), "sd": float(g[k].std(ddof=1)) if len(g) > 1 else 0.0,
                           "seeds": {int(s): float(v) for s, v in zip(g.seed, g[k])}}
                       for k in ["average_accuracy", "forgetting", "forgetting_nonnegative", "backward_transfer",
                                 "cumulative_train_seconds", "checkpoint_bytes", "replay_buffer_bytes",
                                 "model_parameter_bytes", "parameter_count"] if k in g}
    return out


def export_dashboard(df, out, metadata_paths):
    keep = ["method", "seed", "task_index", "task_classes", "per_task_accuracy", "average_accuracy", "forgetting",
            "forgetting_nonnegative", "backward_transfer", "expert_capacity", "expert_route_counts", "accepted_scales",
            "guard_reasons", "epoch_buffer_loss_before", "epoch_candidate_buffer_loss", "epoch_final_buffer_loss",
            "epoch_candidate_task_accuracy", "epoch_kept_task_accuracy", "allocation_moved", "allocation_accepted",
            "restart_max_logit_error", "fresh_process_max_logit_error", "checkpoint_bytes", "replay_buffer_bytes",
            "model_parameter_bytes", "optimizer_state_bytes", "parameter_count", "cumulative_train_seconds",
            "prebuffer_test_accuracy"]
    rows = df[[c for c in keep if c in df]].replace({np.nan: None}).to_dict("records")
    meta = [json.load(open(p)) for p in metadata_paths if os.path.exists(p)]
    payload = {"schema": "rewrite-moe-results/1", "summary": summary(df), "rows": rows, "runs": meta}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(payload, f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+")
    p.add_argument("--out", default="results/figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    df = load(a.csv)
    fig_architecture(a.out); fig_timeline(df, a.out); fig_matrices(df, a.out); fig_progression(df, a.out)
    fig_forgetting(df, a.out); fig_allocation(df, a.out); fig_guard(df, a.out); fig_persistence(df, a.out)
    fig_resources(df, a.out)
    export_dashboard(df, a.out, [os.path.join(os.path.dirname(c), "run_metadata.json") for c in a.csv])
    print(json.dumps({m: round(v["average_accuracy"]["mean"] * 100, 2) for m, v in summary(df).items()}))


if __name__ == "__main__":
    main()
