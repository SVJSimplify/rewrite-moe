from __future__ import annotations
import argparse
import pandas as pd
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description="Plot mean continual-learning curves")
    p.add_argument("csv", nargs="?", default="results/run/metrics.csv")
    p.add_argument("--metric", choices=["average_accuracy","forgetting","task_accuracy"], default="average_accuracy")
    p.add_argument("--out", default="learning_curve.png")
    args=p.parse_args()
    df=pd.read_csv(args.csv)
    grouped=df.groupby(["method","task_index"])[args.metric].agg(["mean","std"]).reset_index()
    fig,ax=plt.subplots(figsize=(9,5))
    for method, group in grouped.groupby("method"):
        x=group.task_index+1; y=group["mean"]; sd=group["std"].fillna(0)
        ax.plot(x,y,marker="o",label=method)
        ax.fill_between(x,y-sd,y+sd,alpha=.15)
    ax.set_xlabel("Sequential task")
    ax.set_ylabel(args.metric.replace("_"," ").title())
    ax.set_title(f"REWRITE-MoE benchmark: {args.metric}")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(args.out,dpi=180)
    print(f"Saved plot: {args.out}")

if __name__ == "__main__": main()
