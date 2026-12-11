"""Run a small, predeclared REWRITE-MoE ablation grid.

Example: python scripts/run_ablations.py --dataset split_mnist --seeds 17,23
"""
from __future__ import annotations
import argparse, copy, json, os, subprocess, sys


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",default="split_mnist")
    p.add_argument("--seeds",default="17,23,41")
    p.add_argument("--base-config",default="configs/split_mnist.json")
    p.add_argument("--out-dir",default="results/ablations")
    args=p.parse_args()
    with open(args.base_config) as f: base=json.load(f)
    experiments=[]
    for rank in (8,16,32):
        c=copy.deepcopy(base); c["rank_budget"]=rank
        experiments.append((f"rank_{rank}",c))
    for tol in (0.0,0.02,0.05):
        c=copy.deepcopy(base); c["rewrite_tolerance"]=tol
        experiments.append((f"tolerance_{tol}",c))
    for cap in (250,1000,2000):
        c=copy.deepcopy(base); c["replay_capacity"]=cap
        experiments.append((f"replay_{cap}",c))
    os.makedirs(args.out_dir,exist_ok=True)
    for name,cfg in experiments:
        cfg_path=os.path.join(args.out_dir,f"{name}.json")
        with open(cfg_path,"w") as f: json.dump(cfg,f,indent=2)
        out=os.path.join(args.out_dir,name)
        cmd=[sys.executable,"-m","src.benchmark","--dataset",args.dataset,
             "--methods","moe_replay,moe_guard,moe_allocate,rewrite_moe","--seeds",args.seeds,
             "--config",cfg_path,"--out-dir",out]
        print("RUN:"," ".join(cmd),flush=True)
        subprocess.run(cmd,check=True)

if __name__ == "__main__": main()
