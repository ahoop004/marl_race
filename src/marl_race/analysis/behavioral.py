"""Local matched summaries. Resample whole maps with all seeds and starts retained."""

import json
from itertools import combinations

import numpy as np
import pandas as pd

from application.behavioral_eval import FLAT_GROUPS, MATCHED_STEPS, POLICIES, completed_group
from hierarchical.behavioral import BACKBONES, NAMES
from utils.artifacts import json_digest


def comparisons(laps):
    for dataset, rows in laps.groupby("label"):
        keys = ["training_seed", "map", "trial", "initial"]
        success = rows.pivot(index=keys, columns="policy", values="success").astype(float)
        times = rows.pivot(index=keys, columns="policy", values="time").astype(float)
        if success.isna().any().any():
            raise ValueError("Unpaired outcomes")
        # Keep pairwise contrasts, with P2 always in the denominator.
        for a, b in combinations([*success.columns.drop("P2"), "P2"], 2):
            paired = 100 * (success[a] - success[b])
            maps = paired.groupby(level=[0, 1]).mean()
            seeds = maps.groupby(level=0).mean()
            sample = maps.groupby(level=1).mean().to_numpy()
            rng = np.random.default_rng(42)
            lo, hi = np.quantile(rng.choice(sample, (10000, len(sample))).mean(axis=1), [0.025, 0.975])
            matched = success[a].eq(1) & success[b].eq(1)
            relative = 100 * (times.loc[matched, a] / times.loc[matched, b] - 1).dropna()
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
                "improvement_vs_p2_pct": -relative.mean() if b == "P2" else None,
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
    lap_report(laps, out)
    pd.DataFrame(routing(laps)).to_csv(out / "routing.csv", index=False)


def lap_report(laps, out):
    laps[["time", "pace"]] = laps[["time", "pace"]].astype(float)
    pd.DataFrame(comparisons(laps)).to_csv(out / "comparisons.csv", index=False)
    laps.groupby(["label", "policy"]).agg(
        clean_completion_rate=("success", "mean"),
        earned_normalized_progress=("progress", "mean"),
        successes=("time", "count"),
        successful_lap_time_s=("time", "mean"),
        reference_relative_pace=("pace", "mean"),
        collision_rate=("collision", "mean"),
        timeout_rate=("timeout", "mean"),
    ).to_csv(out / "laps.csv")


def costs(root, out):
    """Charge each dependency once, using actual decisions through the end of training."""
    rows = {}

    def add(name, dependencies=(), target=False):
        run = root / name / "train"
        summary = json.loads((run / "run_summary.json").read_text())
        p = json.loads((run / "config_snapshot.json").read_text())["provenance"]["parameter_counts"]
        steps = summary["environment_steps"]
        seconds = summary["training_elapsed_seconds"]
        rows[name] = {
            "steps": steps,
            **{key: summary[key] for key in ("allocated_steps", "early_stopping_reason", "unused_steps",
                                             "unused_specialist_steps", "transferred_h1_steps")},
            "target_domain_steps": steps if target else 0,
            "cumulative_steps": steps + sum(rows[d]["steps"] for d in dependencies),
            "seconds": seconds,
            "cumulative_seconds": seconds + sum(rows[d]["seconds"] for d in dependencies),
            "trainable": p["learner_trainable"],
            "frozen": p["learner_frozen"] + p.get("frozen_skill_bank_total", 0),
        }

    for base in BACKBONES:
        add(base)
        bank = json.loads((root / f"bank-{base}/manifest.json").read_text())
        short = f"{base}-short"
        steps = bank["skills"][0]["consumed_steps"]
        seconds = bank["backbone_seconds"]
        rows[short] = dict(rows[base], steps=steps, allocated_steps=steps, cumulative_steps=steps,
                           seconds=seconds, cumulative_seconds=seconds)
        specialists = [f"L{i}-{base}" for i in range(1, 6)]
        for name in specialists:
            add(name, [short])
        hierarchy = f"H1-{base}"
        add(hierarchy, [short, *specialists], target=True)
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
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("policy")
    table.to_csv(out / "cost.csv")
    return table


def results(root, seed, protocol, groups):
    records = []
    for group in groups:
        for backbone in ([None] if group in FLAT_GROUPS else BACKBONES):
            rows = completed_group(root, protocol, group, seed, backbone)
            for row in rows.values():
                if backbone:
                    policy = row["policy"]
                    row["policy"] = f"{backbone}-short" if policy == "base" else f"{policy}-{backbone}"
                records.append(row)
    return pd.DataFrame(records)


def adapter_report(root, seed, protocol):
    laps = results(root, seed, protocol, "CDE")
    out = root / "adapter-analysis"
    out.mkdir(exist_ok=True)
    lap_report(laps, out)
    laps.groupby(["label", "map", "policy"]).agg(
        starts=("trial", "size"), successes=("success", "sum"), progress=("progress", "mean"),
        successful_lap_time_s=("time", "mean"),
    ).to_csv(out / "by_map.csv")
    return out


def paper_report(base, seeds, protocol):
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate training seed")
    out = base / ("paper-" + "-".join(map(str, seeds)))
    frames, budgets, per_seed = [], {}, []
    for seed in seeds:
        root = base / f"seed-{seed}"
        frame = results(root, seed, protocol, "ABCDEF")
        folder = out / f"seed-{seed}"
        report(frame, folder)
        frames.append(frame)
        per_seed.append(pd.read_csv(folder / "laps.csv").assign(training_seed=seed))
        table = costs(root, folder)
        for policy in POLICIES["F"]:
            source = table.loc[policy.removesuffix("-matched")]
            table.loc[policy, ["steps", "allocated_steps", "cumulative_steps", "target_domain_steps",
                               "trainable", "frozen"]] = [
                MATCHED_STEPS, MATCHED_STEPS, MATCHED_STEPS,
                MATCHED_STEPS if policy == "P2-matched" else 0, source.trainable, source.frozen,
            ]
        table.to_csv(folder / "cost.csv")
        budgets[seed] = table
    report(pd.concat(frames, ignore_index=True), out)
    pd.concat(budgets, names=["seed"]).to_csv(out / "cost.csv")
    pd.concat(per_seed, ignore_index=True).to_csv(out / "laps_by_seed.csv", index=False)
    return out


def aggregate(base, seeds, protocol, *, wandb=False):
    frames, training = [], {}
    for seed in seeds:
        root = base / f"seed-{seed}"
        data = results(root, seed, protocol, "ABCD")
        out = root / "analysis"
        report(data, out)
        training[seed] = costs(root, out)
        frames.append(data)
    if len(frames) > 1:
        out = base / ("analysis-" + "-".join(map(str, seeds)))
        report(pd.concat(frames, ignore_index=True), out)
        pd.concat(training, names=["seed"]).to_csv(out / "cost.csv")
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
            metrics = {}
            for seed, table in training.items():
                for policy, row in table.iterrows():
                    for key, value in row.dropna().items():
                        metrics[f"eval/seed-{seed}/{policy}/{key}"] = value
            for report_name, label in (("laps", "label"), ("sections", "label"),
                                       ("continuation", "pair"), ("routing", "dataset")):
                table = pd.read_csv(out / f"{report_name}.csv")
                if report_name == "routing":
                    table = table[table.family == "all"].drop(columns="family")
                for (panel, policy), row in table.set_index([label, "policy"]).iterrows():
                    for key, value in row.dropna().items():
                        metrics[f"eval/{panel}/{policy}/{key}"] = value
            for row in pd.read_csv(out / "comparisons.csv").query("b == 'P2'").itertuples():
                prefix = f"eval/{row.dataset}/{row.a}"
                metrics[f"{prefix}/paired_successes"] = row.paired_successes
                if pd.notna(row.improvement_vs_p2_pct):
                    metrics[f"{prefix}/improvement_vs_p2_pct"] = row.improvement_vs_p2_pct
            logger.log_metrics(metrics)
        finally:
            logger.finish()
    return out
