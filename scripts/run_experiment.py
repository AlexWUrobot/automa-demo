"""Design modules -> label demos with the VLM -> train AutoMA and baselines -> evaluate.

    python scripts/run_experiment.py                      # default comparison (~15 min on CPU)
    python scripts/run_experiment.py --demos 20 --epochs 10 --eval 10   # quick smoke run
    python scripts/run_experiment.py --design claude      # let Claude design the modules
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from automa.data import collect  # noqa: E402
from automa.design import describe, design_modules  # noqa: E402
from automa.env import TASKS  # noqa: E402
from automa.train import VARIANTS, evaluate, probe, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="offline", choices=["offline", "claude"])
    ap.add_argument("--demos", type=int, default=50, help="demonstrations per task")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--eval", type=int, default=50, help="evaluation episodes per task")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    print("1) module design (" + args.design + ")")
    design = design_modules(args.design)
    print(describe(design))
    with open(os.path.join(args.out, "design.json"), "w") as f:
        json.dump(design, f, indent=2)

    print(f"\n2) {args.demos} demos per task, labelled by the (mock) VLM")
    data = collect(design, args.demos, seed=0)
    held = collect(design, 10, seed=777)
    print(f"   {len(data['img'])} training frames")

    res_path = os.path.join(args.out, "results.json")
    results = {}
    if os.path.exists(res_path):                     # merge with variants run earlier
        results = json.load(open(res_path))["results"]
    for variant in args.variants:
        for seed in args.seeds:
            print(f"\n3) train {variant} (seed {seed})")
            t = time.time()
            model = train(design, data, variant, epochs=args.epochs, seed=seed)
            torch.save(model.state_dict(), os.path.join(args.out, f"{variant}_s{seed}.pt"))
            ev = evaluate(model, args.eval)
            pr = probe(model, held)
            runs = [r for r in results.get(variant, []) if r.get("seed") != seed]
            runs.append({"seed": seed, "success": ev, "probe": pr, "train_s": time.time() - t})
            results[variant] = runs
            with open(res_path, "w") as f:
                json.dump({"args": vars(args), "results": results}, f, indent=2)
            print("   success:", {k: round(v, 2) for k, v in ev.items()})
            print("   attention on labelled keys:",
                  {k: round(v["attn_on_target"], 2) for k, v in pr.items()})


    print("\n| variant | " + " | ".join(TASKS) + " | mean |")
    print("|---" * (len(TASKS) + 2) + "|")
    for variant, runs in results.items():
        cells = []
        for k in list(TASKS) + ["mean"]:
            vals = [r["success"][k] for r in runs]
            m = sum(vals) / len(vals)
            cells.append(f"{100 * m:.0f}%")
        print(f"| {variant} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
