"""Manual operations on the behavioral experiment. No job submission."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from application.behavioral_trials import catalog, describe, diagnose, protocol
from core.configuration import PROJECT_ROOT
from hierarchical.behavioral import BACKBONES, load_bank, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=["preview", "inspect", "diagnose", "assemble", "validate", "evaluate", "aggregate", "adapter-report", "paper-report", "status"],
    )
    parser.add_argument("--base", type=Path, default=PROJECT_ROOT / "outputs/ppo-behavioral-v4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--group", nargs="+", choices=list("ABCDEF"))
    parser.add_argument("--backbone", choices=BACKBONES)
    parser.add_argument("--traces", action="store_true")
    parser.add_argument("--routing-rep", type=int, default=0)
    parser.add_argument("--wandb", action="store_true", help="Log one aggregate summary")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--split", choices=["train", "selection"], default="train")
    args = parser.parse_args()
    base = args.base.resolve()
    if args.smoke != ("smoke" in base.name):
        parser.error("Smoke tests require both --smoke and a separate base named with 'smoke'")
    import torch

    torch.set_num_threads(1)
    op = args.operation
    root = base / f"seed-{args.seed}"
    path = base / "protocol.json"
    backbone = args.backbone or "P0"
    banks = [args.backbone] if args.backbone else BACKBONES
    if op == "diagnose":
        return diagnose(args.split)
    if op == "preview":
        return describe(protocol(args.smoke))
    if op == "inspect":
        return load_bank(root / f"bank-{backbone}/manifest.json", args.seed)
    if op == "status":
        status = {}
        stages = [f"{s}-{b}" for b in banks for s in ("L1", "L2", "L3", "L4", "L5", "H1")]
        for name in ["P0", "P1", "P2", *stages]:
            summary = root / name / "train/run_summary.json"
            status[name] = json.loads(summary.read_text())["environment_steps"] if summary.exists() else None
        status["banks"] = {b: (root / f"bank-{b}/manifest.json").exists() for b in banks}
        status["episodes"] = {f.stem: len(f.read_text().splitlines()) for f in (root / "evaluation").glob("*.jsonl")}
        return status
    if op in ("assemble", "validate"):
        return prepare(
            root,
            args.seed,
            catalog(),
            validate=op == "validate",
            smoke=args.smoke,
            backbone=backbone,
        )
    if op == "evaluate" and not args.group:
        parser.error("Choose at least one evaluation group")
    if args.routing_rep and args.group != ["D"]:
        parser.error("Routing repeats require group D alone")
    # Generate one panel per invocation, or reuse a historical panel.
    p = json.loads(path.read_text())["protocol"] if path.exists() else protocol(args.smoke)
    if p["smoke"] != args.smoke:
        raise ValueError("Smoke and full evaluation panels cannot be mixed")
    if op == "evaluate":
        from application.behavioral_eval import FLAT_GROUPS, evaluate

        results = [
            evaluate(root, p, group, args.seed, backbone=b, traces=args.traces, routing_rep=args.routing_rep)
            for group in args.group
            for b in ([None] if group in FLAT_GROUPS else banks)
        ]
        return results[0] if len(results) == 1 else results
    if op == "paper-report":
        from marl_race.analysis.behavioral import paper_report

        return str(paper_report(base, args.seeds or [args.seed], p))
    if op == "adapter-report":
        from marl_race.analysis.behavioral import adapter_report

        return str(adapter_report(root, args.seed, p))
    from marl_race.analysis.behavioral import aggregate

    return str(aggregate(base, args.seeds or [args.seed], p, wandb=args.wandb))


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
