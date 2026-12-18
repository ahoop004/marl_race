"""Local matched summaries. Resample whole maps with all seeds and starts retained."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from application.behavioral_eval import POLICIES, expected, read_rows
from hierarchical.behavioral import NAMES, SKILLS, load_bank
from utils.artifacts import atomic_json, json_digest

PAIRS = [("H1", "P1-37M"), ("H1", "G1"), ("H1", "G0"), ("G1", "G0"), ("G1", "P0"), ("H1", "P1-18M")]


def comparisons(laps):
    for dataset, rows in laps.groupby("label"):
        keys = ["training_seed", "map", "trial"]
        success = rows.pivot(index=keys, columns="policy", values="success").astype(float)
        times = rows.pivot(index=keys, columns="policy", values="time").astype(float)
        if success.isna().any().any():
            raise ValueError("Unpaired outcomes")
        for a, b in PAIRS:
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
                "primary": dataset == "balanced" and (a, b) in PAIRS[:2],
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


def save_figure(fig, frame, path):
    if frame["smoke"].any():
        fig.suptitle("CPU smoke test · reduced budgets · integration checks only")
    fig.savefig(path)


def report(frame, out):
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    sections = frame[frame.suite == "A"]
    matrix = sections.groupby(["policy", "label"])[["success", "completed", "progress"]].mean()
    matrix.to_csv(out / "sections.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, key, title in zip(axes, ["success", "completed"], ["Valid handoff", "Core completion"]):
        grid = matrix[key].astype(float).unstack().loc[POLICIES["A"], list(SKILLS)]
        grid.to_csv(out / f"{key}.csv")
        delta = (grid.iloc[1:] - grid.iloc[0]) * 100
        delta.to_csv(out / f"{key}_pp.csv")
        bound = max(1, abs(delta.values).max())
        image = ax.imshow(delta, cmap="RdBu", vmin=-bound, vmax=bound)
        for (i, j), v in np.ndenumerate(delta.values):
            ax.text(
                j, i, f"{v:+.1f}", ha="center", va="center", color="white" if abs(v) > 0.6 * bound else "black"
            )
        ax.set(xticks=range(5), xticklabels=list(SKILLS), yticks=range(5), yticklabels=delta.index, title=title)
        fig.colorbar(image, ax=ax, label="Change from P0 (pp)")
    save_figure(fig, frame, out / "specialists.pdf")
    cont = pd.DataFrame(continuation(frame[frame.suite == "B"]))
    cont.to_csv(out / "continuation.csv", index=False)
    joint = cont.pivot(index="pair", columns="policy", values="joint")
    joint["improvement_pp"] = 100 * (joint["pair"] - joint["P0"])
    joint.to_csv(out / "joint.csv")
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), layout="constrained")
    for key, ax in zip(["joint", "conditional"], axes):
        cont.pivot(index="pair", columns="policy", values=key).plot.bar(
            ax=ax, rot=0, ylim=(0, 1), ylabel=key.capitalize()
        )
    save_figure(fig, frame, out / "continuation.pdf")
    laps = frame[frame.suite == "C"].copy()
    laps["time"] = laps["time"].astype(float)
    pd.DataFrame(comparisons(laps)).to_csv(out / "comparisons.csv", index=False)
    summary = laps.groupby(["label", "policy", "training_seed", "map"]).agg(
        completion=("success", "mean"),
        progress=("progress", "mean"),
        successful=("time", "count"),
        time_s=("time", "mean"),
    )
    summary.to_csv(out / "maps.csv")
    per_seed = summary.groupby(level=[0, 1, 2])[["completion", "progress"]].mean()
    per_seed.to_csv(out / "seeds.csv")
    totals = per_seed.groupby(level=[0, 1]).agg(["mean", "std"])
    totals.columns = ["_".join(c) for c in totals.columns]
    totals = totals.join(
        laps.groupby(["label", "policy"]).time.agg(successes="count", successful_seconds="mean")
    )
    for label in laps.label.unique():
        totals.loc[label].to_csv(out / f"{label}.csv")
    rates = pd.DataFrame(routing(laps))
    rates.to_csv(out / "routing.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    rates[rates.dataset == "balanced"].set_index(["family", "policy"]).sort_index()[list(NAMES)].plot.bar(
        stacked=True, ax=ax, ylim=(0, 1), ylabel="Fraction of executed controls"
    )
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save_figure(fig, frame, out / "routing.pdf")
    plt.close("all")


def costs(root, seed, out, frame, bank):
    import matplotlib.pyplot as plt

    costs = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name in ["P0", "P1", "L1", "L2", "L3", "L4", "L5", "H1"]:
        run = root / name / "train"
        previous = []
        seconds = 0
        if name.startswith("L"):
            entry = bank["skills"][int(name[1])]
            selected = Path(entry["checkpoint"]).parent
            if selected != run.resolve():
                previous = [
                    json.loads(line) for line in (run / "evaluation_history.jsonl").read_text().splitlines()
                ]
                seconds = json.loads((run / "run_summary.json").read_text())["perf/elapsed_seconds"]
                run = selected
        p = json.loads((run / "config_snapshot.json").read_text())["provenance"]
        if p["seed"] != seed or p["git"]["commit"] != bank["commit"]:
            raise ValueError(f"{name} costs from different seed or revision")
        summary = json.loads((run / "run_summary.json").read_text())
        costs.append(
            dict(
                policy=name,
                steps=summary["environment_steps"],
                seconds=seconds + summary["perf/elapsed_seconds"],
                samples=summary["agent_steps"],
                optimizer_steps=summary["optimizer_steps"],
                **p["parameter_counts"],
            )
        )
        history = previous + [
            json.loads(line) for line in (run / "evaluation_history.jsonl").read_text().splitlines()
        ]
        key = "handoff_success_rate" if name.startswith("L") else "earned_normalized_progress"
        ax = axes[int(name.startswith("L"))]
        ax.plot([r["environment_steps"] for r in history], [r[key] for r in history], ".-", label=name)
        ax.set(xlabel="Low-level decisions", ylabel=key.replace("_", " "))
        ax.legend()
    save_figure(fig, frame, out / "validation.pdf")
    table = pd.DataFrame(costs).set_index("policy")
    table.to_csv(out / "cost.csv")
    total = int(table.steps.sum() - table.steps["P1"])
    atomic_json(
        out / "experience.json",
        {
            "seed": seed,
            "hierarchy": total,
            "p1": int(table.steps["P1"]),
            "difference": total - int(table.steps["P1"]),
        },
    )
    plt.close(fig)
    if "trace" not in frame:
        return
    for trial, rows in frame.dropna(subset=["trace"]).groupby("trial"):
        fig, axes = plt.subplots(1, len(rows), figsize=(4 * len(rows), 4), squeeze=False, layout="constrained")
        for ax, r in zip(axes[0], rows.itertuples()):
            _n, x, y, _v, skill = np.load(root / "evaluation" / r.trace)["trajectory"].T
            if r.policy == "P1-37M":
                ax.plot(x, y)
            else:
                for i, name in enumerate(NAMES):
                    ax.scatter(x[skill == i], y[skill == i], s=5, label=name)
                ax.legend(fontsize=7)
            ax.set(aspect="equal", title=r.policy, xlabel="x (m)", ylabel="y (m)")
        save_figure(fig, frame, out / f"{trial}.pdf")
    plt.close("all")


def aggregate(base, seeds, protocol, *, wandb=False):
    frames = []
    revisions = set()
    banks = {}
    for seed in seeds:
        root = base / f"seed-{seed}"
        folder = root / "evaluation"
        bank = load_bank(root / "bank/manifest.json", seed)
        if bank["inventory"] != protocol["inventory"] or bank["smoke"] != protocol["smoke"]:
            raise ValueError("Protocol incompatible with bank")
        revisions.add(bank["commit"])
        banks[seed] = bank["digest"]
        records = []
        for group in POLICIES:
            info = json.loads((folder / f"{group}.json").read_text())
            if (
                info["protocol"] != json_digest(protocol)
                or info["revision"] != bank["commit"]
                or info["bank"] != bank["digest"]
                or info["group"] != group
                or info["seed"] != seed
            ):
                raise ValueError(f"Incompatible group {group}")
            records.extend(read_rows(folder / f"{group}.jsonl", expected(protocol, group), info).values())
        data = pd.DataFrame(records)
        data["smoke"] = protocol["smoke"]
        # Avoid rounding 64-bit integer seeds in nullable tabular columns.
        data["routing_seed"] = pd.array([r.get("routing_seed") for r in records], dtype="UInt64")
        out = root / "analysis"
        report(data, out)
        costs(root, seed, out, data, bank)
        atomic_json(
            out / "identity.json",
            {"bank": bank["digest"], "revision": bank["commit"], "protocol": json_digest(protocol)},
        )
        try:
            data.to_parquet(out / "episodes.parquet", index=False, compression="zstd")
        except ImportError:
            pass  # The four compact journals remain the authoritative rows.
        frames.append(data)
    if len(revisions) != 1 or len(set(banks.values())) != len(seeds):
        raise ValueError("Mixed revisions or duplicate replication")
    if len(frames) > 1:
        out = base / ("analysis-" + "-".join(map(str, seeds)))
        report(pd.concat(frames, ignore_index=True), out)
    atomic_json(
        out / "identity.json",
        {
            "banks": banks,
            "revision": revisions.pop(),
            "protocol": json_digest(protocol),
            "smoke": protocol["smoke"],
        },
    )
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
