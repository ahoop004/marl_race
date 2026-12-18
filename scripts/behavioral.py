"""Manual operations on the behavioral experiment. No job submission."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from application.behavioral_trials import DESIGN_V1, catalog, describe, diagnose, protocol, verify_protocol
from core.configuration import PROJECT_ROOT
from core.provenance import source_revision
from hierarchical.behavioral import load_bank, prepare
from hierarchical.behavioral_selector import Thresholds
from utils.artifacts import atomic_json, json_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=["preview", "verify", "freeze", "inspect", "diagnose", "assemble", "validate", "evaluate", "aggregate", "status"],
    )
    parser.add_argument("--expected-digest", help="Reviewed exact preview SHA-256 for production freeze")
    parser.add_argument("--base", type=Path, default=PROJECT_ROOT / "outputs/ppo-behavioral-v1")
    parser.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    parser.add_argument("--seeds", type=int, choices=[42, 43, 44], nargs="+")
    parser.add_argument("--group", choices=list("ABCD"))
    parser.add_argument("--extended", nargs="+", choices=["L1", "L2", "L3", "L4", "L5"])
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
    bank = root / "bank/manifest.json"
    if op == "diagnose":
        return diagnose(args.split)
    if args.expected_digest and op != "freeze":
        parser.error("--expected-digest only applies to freeze")
    if op in ("preview", "freeze"):
        if op == "freeze" and path.exists():
            raise FileExistsError(path)
        revision = source_revision(PROJECT_ROOT, require_clean=not args.smoke)
        p = protocol(args.smoke)
        receipt = describe(p)
        if not args.smoke and receipt["design"] != DESIGN_V1:
            raise ValueError(f"Unexpected behavioral trial design: {receipt['design']}")
        if op == "preview":
            return receipt
        if (not args.smoke or args.expected_digest) and receipt["digest"] != args.expected_digest:
            raise ValueError("Run preview and supply its reviewed --expected-digest. No protocol published.")
        base.mkdir(parents=True, exist_ok=True)
        atomic_json(path, {"commit": revision["commit"], "digest": json_digest(p), "protocol": p}, freeze=True)
        return receipt
    if op == "inspect":
        return load_bank(bank, args.seed)
    if op == "status":
        status = {}
        for name in ["P0", "P1", "L1", "L2", "L3", "L4", "L5", "H1"]:
            summary = root / name / "train/run_summary.json"
            status[name] = json.loads(summary.read_text())["environment_steps"] if summary.exists() else None
        status["bank"] = bank.exists()
        status["episodes"] = {
            f.stem: len(f.read_text().splitlines()) for f in (root / "evaluation").glob("*.jsonl")
        }
        return status
    record = json.loads(path.read_text())
    p = record["protocol"]
    if (
        json_digest(p) != record["digest"]
        or p["smoke"] != args.smoke
        or p["g1"] != asdict(Thresholds())
        or record["commit"] != source_revision(PROJECT_ROOT, require_clean=not args.smoke)["commit"]
        or catalog().digest != p["inventory"]
    ):
        raise ValueError("Frozen protocol, revision or inventory mismatch")
    if op == "verify":
        verify_protocol(p, protocol(args.smoke))
        return describe(p)
    if op in ("assemble", "validate"):
        return prepare(
            root,
            args.seed,
            catalog(),
            validate=op == "validate",
            smoke=args.smoke,
            extended=args.extended or (),
        )
    if op == "evaluate":
        from application.behavioral_eval import evaluate

        if not args.group:
            parser.error("Choose an evaluation group")
        return evaluate(root, p, args.group, args.seed, traces=args.traces, routing_rep=args.routing_rep)
    from marl_race.analysis.behavioral import aggregate

    return str(aggregate(base, args.seeds or [args.seed], p, wandb=args.wandb))


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
