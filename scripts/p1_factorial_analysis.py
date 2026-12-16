"""Descriptive factorial comparisons on common validation budgets."""
from collections import Counter, defaultdict
import csv
import json
import math
from statistics import mean, stdev

from p1_sweep_analysis import collect, rank, score, history, table, UNREACHED

FACTORS = ("reward_variant", "learning_rate", "gae_lambda", "batch_size", "initial_action_std")
PAIRS = (("reward_variant", "initial_action_std"), ("reward_variant", "learning_rate"),
         ("learning_rate", "batch_size"), ("learning_rate", "gae_lambda"),
         ("gae_lambda", "initial_action_std"))
METRICS = ("completion_auc", "progress_auc", "last_three", "final_completion", "final_progress",
           "degradation", "sustained95", "final_lap_s", "collision_rate", "timeout_rate",
           "no_progress_rate", "first_success", "steps_50", "steps_80", "steps_95", "steps_100")


def describe(group, metrics=METRICS):
    stats = {"n": len(group)}
    for key in metrics:
        values = [r[key] for r in group if r[key] not in (None, UNREACHED)]
        stats[key] = mean(values) if values else None
        stats[key + "_sd"] = stdev(values) if len(values) > 1 else None
        stats[key + "_n"] = len(values)
    return stats


def grouped(rows, keys, metrics=METRICS):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return [dict(zip(keys, key)) | describe(group, metrics) for key, group in sorted(groups.items())]


def training(out, budget):
    path = out / "update_metrics.csv"
    if not path.exists():
        return None
    # Resume can repeat a previously logged update. Count each update once.
    updates = {}
    with path.open() as stream:
        for r in csv.DictReader(stream):
            step = int(r["train/environment_steps"])
            if step <= budget:
                updates[step] = r
    count = sum(int(r.get("train/episodes/count") or 0) for r in updates.values())
    if count:
        return sum(int(r.get("train/episodes/count") or 0) *
                   float(r.get("train/episodes/no_progress_termination_rate") or 0)
                   for r in updates.values()) / count


def results(directory, plan, through=None):
    rows = plan["trials"]
    if through is None:
        trials, curves, statuses = collect(directory, plan)
    else:
        if not 0 < through <= rows[0]["budget"] or through % plan["interval"]:
            raise ValueError("Choose a positive scheduled evaluation step")
        trials, curves, statuses = [], [], []
        for row in rows:
            out = directory / row["path"]
            path = out.with_suffix(".json")
            state = json.loads(path.read_text()) if path.exists() else {}
            ident = {k: row[k] for k in ("index", "configuration_id", "profile", "seed", "run_id")}
            status = dict(**ident, status=state.get("status", "missing"), reason=state.get("reason", ""))
            statuses.append(status)
            if status["status"] not in ("running", "completed"):
                continue
            try:
                if state["trial"] != row:
                    raise ValueError("Trial metadata mismatch")
                points = history(out, row, plan["interval"], through=through)
                trials.append(dict(**ident, **score(points, through), environment_steps=through,
                                   steps_per_s=None, elapsed_s=None, cpu=None, gpu=None))
                curves.extend({**ident, **p} for p in points)
            except (ValueError, TypeError, KeyError, OSError) as error:
                status.update(status="incomplete", reason=str(error))
    for trial in trials:
        row = rows[trial["index"]]
        points = [p for p in curves if p["index"] == row["index"]]
        trial.update({key: row[key] for key in (*FACTORS[:-1], "log_std_init", "evaluation_workers")})
        trial.update(initial_action_std=math.exp(row["log_std_init"]),
                     first_success=next((p["environment_steps"] for p in points
                                         if p["clean_completion_rate"] > 0), UNREACHED),
                     no_progress_rate=training(directory / row["path"], trial["environment_steps"]),
                     eval_steps_per_s=sum(p["evaluation_steps"] for p in points) /
                                      sum(p["evaluation_seconds"] for p in points),
                     blocked_fraction=points[-1]["evaluation_blocked_fraction"],
                     blocked_s=sum(p["evaluation_blocked_seconds"] for p in points),
                     queue_wait_s=sum(p["evaluation_queue_wait_seconds"] for p in points),
                     max_imbalance=max(p["evaluation_imbalance"] for p in points))
    ranked = rank(trials, FACTORS)
    for i, entry in enumerate(ranked, 1):
        group = [r for r in trials if r["configuration_id"] == entry["configuration_id"]]
        entry.update(rank=i, seeds=",".join(str(r["seed"]) for r in group))
        for key, value in describe(group).items():
            entry.setdefault(key, value)
    return ranked, trials, curves, statuses


def matched(trials):
    pairs = defaultdict(dict)
    for r in trials:
        pairs[tuple(r[k] for k in (*FACTORS[1:], "seed", "profile"))][r["reward_variant"]] = r
    for pair in pairs.values():
        if len(pair) == 2:
            left, right = pair["R1"], pair["R3"]
            yield dict(R1=left["run_id"], R3=right["run_id"], profile=left["profile"],
                       **{k: right[k] - left[k] if all(v[k] not in (None, UNREACHED) for v in pair.values())
                          else None for k in METRICS})


def analyze(directory, plan, through=None):
    ranked, trials, curves, statuses = results(directory, plan, through)
    out = directory / ("analysis" if through is None else f"intermediate-{through}")
    out.mkdir(exist_ok=True)
    counts = Counter(r["status"] for r in statuses)
    print(out, dict(counts), "scored", len(trials))
    effects = [dict(factor=k, level=r.pop(k), **r) for k in FACTORS for r in grouped(trials, [k])]
    interactions = [dict(x=x, group=y, level=r.pop(x), series=r.pop(y), **r)
                    for x, y in PAIRS for r in grouped(trials, (x, y))]
    hardware = grouped(trials, ("profile", "cpu", "gpu", "evaluation_workers"),
                       (*METRICS, "steps_per_s", "eval_steps_per_s", "blocked_fraction", "elapsed_s"))
    tables = dict(status=statuses, ranked=ranked, trials=trials, curves=curves, main_effects=effects,
                  interactions=interactions, hardware=hardware, matched_R3_minus_R1=list(matched(trials)),
                  counts=[dict(status=k, count=v) for k, v in counts.items()])
    for name, records in tables.items():
        table(out / f"{name}.csv", records)
    plot(out, tables)


def plot(out, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        for ext in ("png", "svg"):
            fig.savefig(out / f"{name}.{ext}")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    ax.bar([r["status"] for r in data["counts"]], [r["count"] for r in data["counts"]])
    ax.set_ylabel("Trials")
    save(fig, "status")
    if not data["trials"]:
        return
    fig, axes = plt.subplots(3, 2, figsize=(15, 12), layout="constrained")
    completion, progress, sustained, efficiency, laps, blocking = axes.flat
    colors = {"R1": "#23689b", "R3": "#c65320"}
    for r in data["trials"]:
        color = colors[r["reward_variant"]]
        points = [p for p in data["curves"] if p["index"] == r["index"]]
        for ax, key in ((completion, "clean_completion_rate"), (progress, "earned_normalized_progress")):
            ax.plot([p["environment_steps"]/1e6 for p in points], [p[key] for p in points], color=color, alpha=.45)
        if r["sustained95"] != UNREACHED:
            sustained.scatter(r["index"], r["sustained95"]/1e6, color=color)
        for n in (50, 80, 95, 100):
            if r[f"steps_{n}"] != UNREACHED:
                efficiency.scatter(n, r[f"steps_{n}"]/1e6, color=color, alpha=.5)
        if r["final_lap_s"] is not None:
            laps.scatter(r["final_completion"], r["final_lap_s"], color=color)
        blocking.scatter(r["eval_steps_per_s"], r["blocked_fraction"], color=color)
    for ax, (label, title) in zip(axes.flat, [
            ("Million decisions", "Clean completion"), ("Million decisions", "Earned normalized progress"),
            ("Trial", "Sustained 95% (million decisions, reached only)"),
            ("Completion threshold (%)", "Million decisions to threshold (reached only)"),
            ("Final completion", "Successful lap time (s)"), ("Evaluation physics steps/s", "Learner blocked fraction")]):
        ax.set(xlabel=label, title=title)
        ax.grid(alpha=.2)
    fig.suptitle("R1 in blue, R3 in orange")
    save(fig, "performance")
    fig, ax = plt.subplots(figsize=(10, max(3, len(data["ranked"])*.27)), layout="constrained")
    for r in data["ranked"]:
        ax.barh(r["configuration_id"], r["completion_auc"], color=colors[r["reward_variant"]])
    ax.invert_yaxis()
    ax.set_xlabel("Mean clean completion AUC by rank")
    save(fig, "ranked")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for ax, key in zip(axes.flat, FACTORS):
        rows = [r for r in data["main_effects"] if r["factor"] == key]
        ax.bar([str(round(r["level"], 6)) if isinstance(r["level"], float) else r["level"] for r in rows],
               [r["completion_auc"] for r in rows])
        ax.set(title=key, ylabel="Mean completion AUC")
    ax = axes.flat[-1]
    for profile in sorted({r["profile"] for r in data["trials"]}):
        values = [r["steps_per_s"] for r in data["trials"] if r["profile"] == profile and r["steps_per_s"]]
        if values:
            ax.bar(profile, mean(values))
    ax.set_title("Training decisions/s by partition")
    save(fig, "effects")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for ax, (x, y) in zip(axes.flat, PAIRS):
        rows = [r for r in data["interactions"] if (r["x"], r["group"]) == (x, y)]
        for value in sorted({r["series"] for r in rows}):
            series = [r for r in rows if r["series"] == value]
            ax.plot([str(r["level"]) for r in series], [r["completion_auc"] for r in series],
                    "o-", label=f"{value:.6g}")
        ax.legend(title=y)
        ax.set(xlabel=x, ylabel="Mean completion AUC")
    for r in data["trials"]:
        axes.flat[-1].scatter(r["evaluation_workers"], r["eval_steps_per_s"])
    axes.flat[-1].set(xlabel="Evaluation workers", ylabel="Evaluation physics steps/s")
    save(fig, "interactions")
