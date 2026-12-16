"""Offline, step-based P1 scoring. No Ray cluster, simulator or W&B connection."""
from collections import Counter, defaultdict
import csv
import json
import math
from statistics import mean

from ray_tune_trials import atomic_json

FIELDS = ("environment_steps", "policy_version", "snapshot_sha256", "clean_completion_rate",
          "earned_normalized_progress", "successful_lap_time_s", "collision_rate", "timeout_rate",
          "evaluation_seconds", "evaluation_lag_steps", "evaluation_peak_rss_kib")
UNREACHED = "unreached"


POOL_FIELDS = ("evaluation_workers", "evaluation_steps", "evaluation_steps_per_second",
               "evaluation_wall_seconds", "evaluation_queue_depth", "evaluation_queue_wait_seconds",
               "evaluation_imbalance", "evaluation_blocked_seconds", "evaluation_blocked_fraction")


def history(out, row, interval, *, through=None):
    points = []
    with (out / "evaluation_history.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if (event["run_id"] != row["run_id"] or not event["snapshot_sha256"]
                    or event["policy_version"] * row["parameters"]["algorithm.params.n_steps"] != event["environment_steps"]
                    or event["evaluation_protocol"]["seeds"] != list(range(10042, 10122))
                    or sorted(m["episodes"] for m in event["per_map"].values()) != [10] * 8
                    or any(not 0 <= event[k] <= 1 for k in ("clean_completion_rate", "earned_normalized_progress"))):
                raise ValueError("Inconsistent evaluation snapshot or protocol")
            fields = FIELDS
            if "evaluation_workers" in row:
                if (event["evaluation_workers"] != row["evaluation_workers"]
                        or event["evaluation_protocol"]["max_steps"] != 8000
                        or set(event["per_map"]) != set(row["validation_maps"])):
                    raise ValueError("Unexpected evaluation pool, horizon or maps")
                fields += POOL_FIELDS
            points.append({k: event[k] for k in fields})
            if through is not None and event["environment_steps"] == through:
                break
    if [p["environment_steps"] for p in points] != list(range(0, (through or row["budget"]) + 1, interval)):
        raise ValueError("Incomplete or duplicated validation curve")
    return points


def score(points, budget):
    steps = [p["environment_steps"] for p in points]
    completion = [p["clean_completion_rate"] for p in points]

    def auc(key):
        return sum((b["environment_steps"] - a["environment_steps"]) * (a[key] + b[key]) / 2
                   for a, b in zip(points, points[1:])) / budget

    thresholds = {f"steps_{n}": next((s for s, v in zip(steps, completion) if v >= n / 100), UNREACHED)
                  for n in (50, 80, 95, 100)}
    sustained = next((steps[i] for i in range(len(points) - 2) if min(completion[i:i+3]) >= .95), UNREACHED)
    return dict(**thresholds, sustained95=sustained, completion_auc=auc("clean_completion_rate"),
                progress_auc=auc("earned_normalized_progress"), final_completion=completion[-1],
                last_three=mean(completion[-3:]), degradation=max(completion) - completion[-1],
                final_lap_s=points[-1]["successful_lap_time_s"], final_progress=points[-1]["earned_normalized_progress"],
                collision_rate=points[-1]["collision_rate"], timeout_rate=points[-1]["timeout_rate"])


def collect(directory, plan):
    results, curves, statuses = [], [], []
    for row in plan["trials"]:
        out = directory / row["path"]
        file = out.with_suffix(".json")
        state = json.loads(file.read_text()) if file.exists() else {}
        ident = {k: row[k] for k in ("index", "configuration_id", "profile", "seed", "run_id")}
        status = dict(**ident, status=state.get("status", "missing"), reason=state.get("reason", ""))
        statuses.append(status)
        if status["status"] != "completed":
            continue
        try:
            if state["trial"] != row:
                raise ValueError("Trial metadata differs from manifest")
            summary = json.loads((out / "run_summary.json").read_text())
            points = history(out, row, plan["interval"])
            if summary["environment_steps"] != row["budget"] or summary["updates"] != points[-1]["policy_version"]:
                raise ValueError("Training and validation budgets disagree")
            attempts = state["attempts"]
            last = attempts[-1]
            elapsed = (sum(a["end"] - a["start"] for a in attempts)
                       if all("end" in a for a in attempts) else None)
            stats = dict(environment_steps=row["budget"], updates=summary["updates"],
                         training_wall_s=summary["perf/elapsed_seconds"],
                         steps_per_s=summary["perf/environment_steps_per_second"],
                         evaluation_wall_s=sum(p["evaluation_seconds"] for p in points),
                         max_lag_steps=max(p["evaluation_lag_steps"] for p in points),
                         elapsed_s=elapsed, attempts=len(attempts), cpu=last["cpu"], gpu=last.get("gpu"),
                         peak_gpu_bytes=summary.get("perf/cuda_parent_peak_allocated_bytes"),
                         peak_rss_bytes=summary.get("perf/process/peak_rss_bytes"),
                         eval_peak_rss_kib=max(p["evaluation_peak_rss_kib"] for p in points))
            params = {k.split(".")[-1]: v for k, v in row["parameters"].items()}
            results.append(dict(**ident, **params, **stats, **score(points, row["budget"])))
            curves.extend({**ident, **p} for p in points)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            status.update(status="incomplete", reason=str(exc))
    return results, curves, statuses


def rank(results, domains):
    groups = defaultdict(list)
    for r in results:
        groups[r["configuration_id"]].append(r)
    ranked = []
    for name, group in groups.items():
        params = {key.split(".")[-1]: group[0][key.split(".")[-1]] for key in domains}
        stats = {key: mean(r[key] for r in group) for key in
                 ("completion_auc", "progress_auc", "last_three", "final_completion", "degradation")}
        reached = [r["sustained95"] for r in group if r["sustained95"] != UNREACHED]
        laps = [r["final_lap_s"] for r in group if r["final_lap_s"] is not None]
        ranked.append(dict(configuration_id=name, runs=len(group), **params, **stats,
                           sustained_fraction=len(reached)/len(group),
                           sustained95=mean(reached) if reached else UNREACHED,
                           final_lap_s=mean(laps) if laps else None))
    return sorted(ranked, key=lambda r: (-r["completion_auc"], -r["last_three"], -r["sustained_fraction"],
                  math.inf if r["sustained95"] == UNREACHED else r["sustained95"],
                  -r["final_completion"], r["final_lap_s"] or math.inf, r["configuration_id"]))


def table(path, rows):
    with path.open("w", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def analyze(directory, plan):
    out = directory / "analysis"
    out.mkdir(exist_ok=True)
    results, curves, statuses = collect(directory, plan)
    table(out / "status.csv", statuses)
    counts = Counter(s["status"] for s in statuses)
    totals = dict(completed=counts["completed"], failed=counts["failed"],
                  incomplete=len(statuses) - counts["completed"] - counts["failed"])
    atomic_json(out / "counts.json", totals)
    print(totals)
    ranked = rank(results, plan["domains"])
    controls = [r for r in results if r["configuration_id"] == "control"]
    for r in results:
        matched = [c for c in controls if c["profile"] == r["profile"] and c["seed"] == r["seed"]]
        baseline = matched or [c for c in controls if c["seed"] == r["seed"]]
        r["control_profile"] = baseline[0]["profile"] if baseline else None
        r["auc_delta"] = r["completion_auc"] - baseline[0]["completion_auc"] if baseline else None
    top = [r for r in ranked if r["configuration_id"] != "control"][:{"A": 12, "B": 4, "C": 4}[plan["stage"]]]
    distribution = []
    for path, domain in plan["domains"].items():
        key = path.split(".")[-1]
        for value in domain["values"]:
            distribution.append(dict(parameter=key, value=value, top_count=sum(r[key] == value for r in top)))
    table(out / "top_parameters.csv", distribution)
    table(out / "ranked.csv", ranked)
    table(out / "trials.csv", results)
    table(out / "curves.csv", curves)
    hardware = defaultdict(list)
    for r in results:
        hardware[r["profile"], r["cpu"], r["gpu"]].append(r)
    table(out / "hardware.csv", [
        dict(profile=profile, cpu=cpu, gpu=gpu, runs=len(group),
             mean_steps_per_s=mean(r["steps_per_s"] for r in group),
             mean_training_wall_s=mean(r["training_wall_s"] for r in group),
             mean_evaluation_wall_s=mean(r["evaluation_wall_s"] for r in group))
        for (profile, cpu, gpu), group in hardware.items()])
    if results:
        plot(out, results, curves, ranked, distribution)


def plot(out, results, curves, ranked, distribution):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 2, figsize=(15, 16), layout="constrained")
    completion, progress, auc, convergence, lap, delta, throughput, wall = axes.flat
    for r in results:
        control = r["configuration_id"] == "control"
        color = "#c35312" if r["profile"] == "gpu" else "#176996"
        style = dict(color=color, alpha=1 if control else .38, lw=2 if control else 1,
                     ls="--" if control else "-", zorder=3 if control else 1)
        points = [p for p in curves if p["index"] == r["index"]]
        for ax, key in ((completion, "clean_completion_rate"), (progress, "earned_normalized_progress")):
            ax.plot([p["environment_steps"]/1e6 for p in points], [p[key] for p in points], **style)
        marker = "*" if control else "o"
        if r["final_lap_s"] is not None:
            lap.scatter(r["final_completion"], r["final_lap_s"], color=color, marker=marker)
        for ax, key in ((throughput, "steps_per_s"), (wall, "training_wall_s"), (delta, "auc_delta")):
            if r[key] is not None:
                ax.scatter(r["index"], r[key], color=color, marker=marker)
    for i, r in enumerate(ranked, 1):
        color = "#333333" if r["configuration_id"] == "control" else "#176996"
        auc.bar(i, r["completion_auc"], color=color)
        if r["sustained95"] != UNREACHED:
            convergence.scatter(i, r["sustained95"]/1e6, color=color)
    for ax, title, label in zip(axes.flat, (
            "Clean completion", "Earned normalized progress", "Completion AUC by rank",
            "First sustained 95% (million steps, reached runs only)", "Successful lap time (s)",
            "Completion AUC minus control", "Training steps/s (last attempt)", "Training seconds (last attempt)"),
            ["Million environment steps"]*2 + ["Rank"]*2 + ["Final completion"] + ["Trial index"]*3):
        ax.set(title=title, xlabel=label)
        ax.grid(alpha=.2)
    fig.suptitle("P1   •   Main in blue, GPU in orange   •   Controls dashed, starred or dark in rankings")
    fig.savefig(out / "performance.svg")
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), layout="constrained")
    for ax, key in zip(axes.flat, dict.fromkeys(r["parameter"] for r in distribution)):
        rows = [r for r in distribution if r["parameter"] == key]
        ax.bar([str(r["value"]) for r in rows], [r["top_count"] for r in rows], color="#176996")
        ax.set_title(key)
    axes.flat[-1].axis("off")
    fig.suptitle("Top candidate counts by hyperparameter")
    fig.savefig(out / "parameters.svg")
    plt.close(fig)
