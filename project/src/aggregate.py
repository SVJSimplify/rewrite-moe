from __future__ import annotations
import argparse
import itertools
import numpy as np
import pandas as pd


def paired_statistics(values, seed=12345, bootstrap_samples=10000):
    """Paired bootstrap CI and exact/Monte-Carlo sign-flip test for mean difference."""
    values=np.asarray(values,dtype=float)
    values=values[np.isfinite(values)]
    n=len(values)
    if n == 0:
        return {"n_pairs":0,"mean_delta":np.nan,"ci95_low":np.nan,"ci95_high":np.nan,"permutation_p":np.nan}
    observed=float(values.mean())
    rng=np.random.default_rng(seed)
    samples=rng.choice(values,size=(bootstrap_samples,n),replace=True).mean(axis=1)
    low,high=np.quantile(samples,[0.025,0.975])
    if n <= 16:
        signs=np.asarray(list(itertools.product([-1.0,1.0],repeat=n)))
        null=(signs*values).mean(axis=1)
    else:
        signs=rng.choice([-1.0,1.0],size=(bootstrap_samples,n))
        null=(signs*values).mean(axis=1)
    p=(np.count_nonzero(np.abs(null)>=abs(observed))+1)/(len(null)+1)
    return {"n_pairs":n,"mean_delta":observed,"ci95_low":float(low),"ci95_high":float(high),"permutation_p":float(p)}


def main():
    p=argparse.ArgumentParser(description="Aggregate and compare continual-learning results")
    p.add_argument("csv",nargs="?",default="results/run/metrics.csv")
    args=p.parse_args()
    df=pd.read_csv(args.csv)
    required={"method","seed","task_index","average_accuracy","forgetting"}
    missing=required-set(df.columns)
    if missing: raise ValueError(f"Missing required columns: {sorted(missing)}")
    final=df.sort_values("task_index").groupby(["method","seed"],as_index=False).tail(1)
    aggregation = {
        "seeds": ("seed", "nunique"),
        "average_accuracy_mean": ("average_accuracy", "mean"),
        "average_accuracy_std": ("average_accuracy", "std"),
        "forgetting_mean": ("forgetting", "mean"),
        "forgetting_std": ("forgetting", "std"),
        "train_seconds_mean": ("cumulative_train_seconds", "mean"),
        "parameter_count_mean": ("parameter_count", "mean"),
        "parameter_count_std": ("parameter_count", "std"),
        "replay_buffer_bytes_mean": ("replay_buffer_bytes", "mean"),
        "restart_error_max": ("restart_max_logit_error", "max"),
    }
    if "forgetting_nonnegative" in final.columns:
        aggregation["forgetting_nonnegative_mean"] = ("forgetting_nonnegative", "mean")
    if "backward_transfer" in final.columns:
        aggregation["backward_transfer_mean"] = ("backward_transfer", "mean")
    agg=final.groupby("method").agg(**aggregation).reset_index()
    agg=agg.fillna({"average_accuracy_std":0.0,"forgetting_std":0.0,
                    "parameter_count_std":0.0})
    out=args.csv.replace(".csv","_summary.csv")
    agg.to_csv(out,index=False)
    print(agg.to_string(index=False))
    print(f"\nSaved: {out}")

    if "moe_replay" in set(final.method):
        baseline=final[final.method=="moe_replay"].set_index("seed")
        comparisons=[]
        for method in sorted(set(final.method)-{"moe_replay"}):
            candidate=final[final.method==method].set_index("seed")
            common=baseline.index.intersection(candidate.index)
            if len(common)==0: continue
            metrics_to_compare = ["average_accuracy", "forgetting"]
            for optional_metric in ("forgetting_nonnegative", "backward_transfer"):
                if optional_metric in final.columns:
                    metrics_to_compare.append(optional_metric)
            for metric in metrics_to_compare:
                delta=(candidate.loc[common,metric]-baseline.loc[common,metric]).to_numpy()
                stats=paired_statistics(delta,seed=12345)
                comparisons.append({"method":method,"baseline":"moe_replay","metric":metric,
                                    "interpretation":("positive_is_better" if metric in {"average_accuracy", "backward_transfer"}
                                                      else "negative_is_better" if metric == "forgetting"
                                                      else "lower_is_better"),
                                    **stats})
        if comparisons:
            comp_path=args.csv.replace(".csv","_paired_comparisons.csv")
            pd.DataFrame(comparisons).to_csv(comp_path,index=False)
            print(f"\nPaired comparisons vs moe_replay:\n{pd.DataFrame(comparisons).to_string(index=False)}")
            print(f"\nSaved: {comp_path}")

if __name__ == "__main__": main()
