"""Local matched summaries. Resample whole maps with all seeds and starts retained."""

import json
from itertools import combinations

import numpy as np
import pandas as pd

from application.behavioral_eval import POLICIES, expected, read_rows
from hierarchical.behavioral import BACKBONES, NAMES
from utils.artifacts import json_digest


def comparisons(laps):
    for dataset, rows in laps.groupby("label"):
        keys = ["training_seed", "map", "trial"]
        success = rows.pivot(index=keys, columns="policy", values="success").astype(float)
        times = rows.pivot(index=keys, columns="policy", values="time").astype(float)
        if success.isna().any().any():
            raise ValueError("Unpaired outcomes")
        for a, b in combinations(success.columns, 2):
            paired = 100 * (success[a] - success[b])
            maps = paired.groupby(level=[0, 1]).mean()
            seeds = maps.groupby(level=0).mean()
            sample = maps.groupby(level=1).mean().to_numpy()
            rng = np.random.default_rng(42)
            lo, hi = np.quantile(rng.choice(sample, (10000, len(sample))).mean(axis=1), [0.025, 0.975])
            relative = 100 * (times[a] / times[b] - 1).dropna()
            yield {
                "dataset": dataset,
                "a": a,
                "b": b,
                "difference_pp": seeds.mean(),
                "seed_sd_pp": seeds.std(),
                "maps": len(sample),
                "seeds": len(seeds),
                "map_lower_pp": lo,
                "map_upper_pp": hi,
                "paired_successes": len(relative),
                "relative_time_pct": relative.mean(),
            }


def continuation(rows):
    for (pair, policy), block in rows.groupby(["label", "policy"]):
        reached = block[block.reached.eq(True)]
        yield dict(
            pair=pair,
            policy=policy,
            trials=len(block),
            first=block["first"].mean(),
            reached=len(reached),
            second=block.second.mean(),
            joint=block.success.mean(),
            conditional=reached.success.mean(),
            stage1=block.failure.eq(1).sum(),
            stage2=block.failure.eq(2).sum(),
            **{
                f"valid_{v}_success_{s}": (reached.valid.eq(v) & reached.success.eq(s)).sum()
                for v in (0, 1)
                for s in (0, 1)
            },
        )


def routing(laps):
    for (label, policy), rows in laps.dropna(subset=["counts"]).groupby(["label", "policy"]):
        categories = sorted(set().union(*rows.exposure))
        for family in ["all", *categories]:
            counts = np.sum(
                list(rows.counts) if family == "all" else [e.get(family, [0] * 6) for e in rows.exposure],
                axis=0,
            )
            yield dict(
                dataset=label,
                policy=policy,
                family=family,
                steps=counts.sum(),
                switches_per_100m=100 * rows.switches.sum() / rows.distance.sum()
                if family == "all" and rows.distance.sum() > 0
                else None,
                **dict(zip(NAMES, counts / counts.sum())),
            )


def report(frame, out):
    out.mkdir(parents=True, exist_ok=True)
    sections = frame[frame.suite == "A"]
    sections.groupby(["policy", "label"]).agg(
        handoff_success_rate=("success", "mean"),
        section_completion_rate=("completed", "mean"),
        successful_traversal_time_s=("traversal_s", "mean"),
        normalized_progress=("progress", "mean"),
    ).to_csv(out / "sections.csv")
    pairs = frame[frame.suite == "B"]
    if not pairs.empty:
        pd.DataFrame(continuation(pairs)).to_csv(out / "continuation.csv", index=False)

    laps = frame[frame.suite == "C"].copy()
    laps[["time", "pace"]] = laps[["time", "pace"]].astype(float)
    pd.DataFrame(comparisons(laps)).to_csv(out / "comparisons.csv", index=False)
    laps.groupby(["label", "policy"]).agg(
        clean_completion_rate=("success", "mean"),
        earned_normalized_progress=("progress", "mean"),
        successes=("time", "count"),
        successful_lap_time_s=("time", "mean"),
        reference_relative_pace=("pace", "mean"),
        collision_rate=("collision", "mean"),
    ).to_csv(out / "laps.csv")
    pd.DataFrame(routing(laps)).to_csv(out / "routing.csv", index=False)


def costs(root, out):
    """Charge each dependency once, using actual decisions through the end of training."""
    rows = {}

    def add(name, dependencies=(), target=False):
        run = root / name / "train"
        summary = json.loads((run / "run_summary.json").read_text())
        p = json.loads((run / "config_snapshot.json").read_text())["provenance"]["parameter_counts"]
        steps = summary["environment_steps"]
        seconds = summary.get("training_elapsed_seconds", summary["perf/elapsed_seconds"])
        rows[name] = {
            "steps": steps,
            "target_domain_steps": steps if target else 0,
            "cumulative_steps": steps + sum(rows[d]["steps"] for d in dependencies),
            "seconds": seconds,
            "cumulative_seconds": seconds + sum(rows[d]["seconds"] for d in dependencies),
            "trainable": p["learner_trainable"],
            "frozen": p["learner_frozen"] + p.get("frozen_skill_bank_total", 0),
        }

    for base in BACKBONES:
        add(base)
        specialists = [f"L{i}-{base}" for i in range(1, 6)]
        for name in specialists:
            add(name, [base])
        hierarchy = f"H1-{base}"
        add(hierarchy, [base, *specialists], target=True)
        for router in ("G0", "G1"):
            row = rows[hierarchy]
            rows[f"{router}-{base}"] = {
                "steps": 0,
                "target_domain_steps": 0,
                "cumulative_steps": row["cumulative_steps"] - row["steps"],
                "seconds": 0,
                "cumulative_seconds": row["cumulative_seconds"] - row["seconds"],
                "trainable": 0,
                "frozen": row["frozen"],
            }
    add("P2", target=True)
    add("P3", ["P1"], target=True)
    pd.DataFrame.from_dict(rows, orient="index").to_csv(out / "cost.csv", index_label="policy")


def aggregate(base, seeds, protocol, *, wandb=False):
    frames = []
    for seed in seeds:
        root = base / f"seed-{seed}"
        folder = root / "evaluation"
        records = []
        for group in POLICIES:
            banks = [None] if group == "C" else BACKBONES
            for backbone in banks:
                name = f"{group}-{backbone}" if backbone else group
                meta = folder / f"{name}.json"
                if group == "B" and not meta.exists():
                    continue
                info = json.loads(meta.read_text())
                if info["protocol"] != json_digest(protocol) or info["group"] != name or info["seed"] != seed:
                    raise ValueError(f"Incompatible group {name}")
                rows = read_rows(meta.with_suffix(".jsonl"), expected(protocol, group), info)
                for row in rows.values():
                    if backbone:
                        policy = row["policy"]
                        row["policy"] = backbone if policy == "base" else f"{policy}-{backbone}"
                    records.append(row)
        data = pd.DataFrame(records)
        out = root / "analysis"
        report(data, out)
        costs(root, out)
        frames.append(data)
    if len(frames) > 1:
        out = base / ("analysis-" + "-".join(map(str, seeds)))
        report(pd.concat(frames, ignore_index=True), out)
    if wandb:
        import yaml

        from core.configuration import PROJECT_ROOT
        from loggers.wandb_logger import WandbLogger

        tracking = yaml.safe_load((PROJECT_ROOT / "configs/training/behavioral.yaml").read_text())["wandb"]

        logger = WandbLogger(
            project=tracking["project"],
            group=tracking["group"],
            job_type="final",
            config={"seeds": seeds, "protocol": json_digest(protocol)},
            logging_config={"metrics": ["eval/*"]},
        )
        try:
            completion = pd.concat(frames).query("suite == 'C'").groupby(["label", "policy"]).success.mean()
            logger.log_metrics(
                {f"eval/{label}/{name}/clean_completion": rate for (label, name), rate in completion.items()}
            )
        finally:
            logger.finish()
    return out
