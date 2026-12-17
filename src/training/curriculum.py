"""Fixed and gated, single-pass generated-map curricula."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import time

from agents.common.checkpoints import restore_rng
from training.algorithms import create_learner
from training.continual import ContinualHook, SCORES
from training.runtime import preserve_random_state
from training.selection import create_selection_evaluator
from utils.artifacts import atomic_json


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def sparse_metrics(rows, names, score):
    """Only compare common fixed-seed probes. Missing cells stay null."""
    matrix = [[row["tasks"].get(n, {}).get(score) for n in names] for row in rows]
    history = []
    for i, row in enumerate(rows):
        seen = row["completed_stages"]
        prior = [j for j in range(seen - 1) if matrix[i][j] is not None]
        losses, changes, retained = [], [], []
        for j in prior:
            values = [r[j] for r in matrix[j+1:i+1] if r[j] is not None]
            losses.append(max(values) - values[-1])
            changes.append(values[-1] - values[0])
            if values[0] > 0:
                retained.append(values[-1] / values[0])
        forward = [matrix[j][j] - matrix[0][j] for j in range(1, min(i+1, len(names)))]
        history.append(dict(global_steps=row["global_steps"],
            previous_average=mean([matrix[i][j] for j in prior]),
            average_seen=mean(matrix[i][:seen]) if None not in matrix[i][:seen] else None,
            zero_shot_improvement=mean(forward), fwt=mean(forward), forward_transfer_vs_single_task=None,
            bwt=mean(changes), retention=mean(retained),
            historical_forgetting_mean=mean(losses), forgetting_max=max(losses, default=None)))
    points = [(r["global_steps"], mean(v)) for r, v in zip(rows, matrix) if None not in v]
    area = sum((b-a)*(x+y)/2 for (a,x),(b,y) in zip(points, points[1:]))
    return dict(matrix=matrix, history=history, auc=area if len(points)>1 else None,
                auc_through_steps=points[-1][0], normalized_auc=area/points[-1][0] if points[-1][0] else None)


class CurriculumHook(ContinualHook):
    """Selection belongs to EvaluationCheckpointHook. Gates block on the live actor."""

    def __init__(self, scenario, scenario_dir, spec, params, output_dir, *, wandb=None):
        self.scenario, self.scenario_dir = scenario, scenario_dir
        self.spec, self.params, self.wandb = spec, params, wandb
        self.output = Path(output_dir)
        self.cfg = scenario["continual"]
        self.tasks = self.cfg["tasks"]
        self.validation = {t["name"]: t["bundle"] for t in self.tasks}
        self.families = list(self.validation)
        self.explicit_tasks = False
        self.gate = g = self.cfg["gate"]
        self.total = scenario["experiment"]["total_steps"]
        update = params["n_steps"]
        self.strict = bool(g and g.get("strict", False))
        self.budget = self.total if self.strict else (g["cap"] if g else self.cfg["steps_per_task"])
        self.minimum = g["interval"] * g["consecutive"] if g else self.budget
        if (self.budget % update or self.minimum <= 0 or self.budget < self.minimum
                or (not self.strict and self.total < self.minimum * len(self.tasks))
                or not g and self.total != self.budget * len(self.tasks)
                or g and (g["interval"] % update or not 0 < g["threshold"] <= 1 or g["episodes"] < 1)
                or not 0 <= self.cfg["rehearsal"] < 1):
            raise ValueError("Infeasible curriculum or non-aligned task allocation")
        self.index = self.stage_start = self.streak = 0
        self.stages, self.checks, self.evaluations = [], [], []
        self.reason = None
        self.elapsed = 0.
        self._started = None
        self.baseline = Counter()
        self.policy = None

    @property
    def cap(self):
        if self.strict:
            return self.total - self.stage_start
        return min(self.budget, self.total - self.stage_start - self.minimum*(len(self.tasks)-self.index-1))

    @property
    def budget_exhausted(self):
        return self.strict and self._trainer.collected_steps >= self.total

    @property
    def last_transition(self):
        return self.reason is not None and self.index+1 == len(self.tasks)

    def stage_reached(self):
        return self.complete or self.reason is not None or self.budget_exhausted

    def state_dict(self):
        return dict(index=self.index, stage_start=self.stage_start, streak=self.streak,
                    stages=self.stages, checks=self.checks, evaluations=self.evaluations,
                    reason=self.reason, elapsed=self.wall_seconds(), baseline=dict(self.baseline))

    def load_state_dict(self, state):
        for key in self.state_dict():
            setattr(self, key, state[key])
        self.baseline = Counter(self.baseline)
        if self.index != len(self.stages) or self.stage_start != sum(s["steps"] for s in self.stages):
            raise ValueError("Invalid curriculum recovery counters")

    def _probe(self, names, seed, episodes):
        results = {}
        with preserve_random_state():
            if self.policy is None:
                self.policy = create_learner("ppo", self.spec, dict(self.params, device="cpu",
                                             compile_networks=False), training=False)
            self.policy.actor.load_state_dict(self._trainer.agent.actor.state_dict())
            for name in names:
                config = self._evaluation_scenario(name, episodes)
                config["evaluation"]["seed"] = seed
                evaluator = create_selection_evaluator("ppo", config, self.scenario_dir, self.spec, self.params)
                try:
                    row = evaluator.evaluate(self.policy)
                    results[name] = {k: row[k] for k in (*SCORES, "strict_clean_finish_count", "successful_lap_time_s")}
                finally:
                    evaluator.close()
        return results

    def _exposure(self):
        delta = self._trainer.exposure - self.baseline
        current = self.tasks[self.index]["bundle"]
        result = {}
        for key in ("episodes", "steps"):
            total = sum(v for (_, k), v in delta.items() if k == key)
            count = total - delta[current, key]
            result["rehearsal_"+key] = count
            result["rehearsal_"+key+"_fraction"] = count / total if total else None
        return result

    def on_update(self, metrics):
        steps = self._trainer.collected_steps - self.stage_start
        g = self.gate
        if g and steps % g["interval"] == 0:
            seed = g["seed"] + (steps // g["interval"] - 1) * g["episodes"]
            name = self.families[self.index]
            row = self._probe([name], seed, g["episodes"])[name]
            passed = row["clean_completion_rate"] >= g["threshold"]
            self.streak = self.streak + 1 if passed else 0
            self.checks.append(dict(task=name, seed=seed, steps=steps, passed=passed, streak=self.streak,
                global_steps=self._trainer.collected_steps, policy_version=metrics["train/updates"], **row))
            metrics["cl/gate_completion"] = row["clean_completion_rate"]
            metrics["cl/threshold"] = g["threshold"]
            if self.streak >= g["consecutive"]:
                self.reason = "mastered"
        # Strict runs stop at the global limit. Only mastery can advance the index.
        if self.strict:
            metrics["cl/budget_exhausted"] = int(self.budget_exhausted)
        elif steps >= self.cap and not self.reason:
            self.reason = ("global_budget_exhausted" if g and self._trainer.collected_steps == self.total
                           else "task_budget_exhausted")
        metrics.update({"cl/streak": self.streak, "cl/mastered": sum(s["reason"] == "mastered" for s in self.stages),
                        **{"cl/"+k: v for k,v in self._exposure().items() if v is not None}})
        if self.reason:
            metrics["cl/transition_reason"] = self.reason

    def on_checkpoint_boundary(self):
        if self.checks and self.checks[-1]["global_steps"] == self._trainer.collected_steps:
            self._write_results()

    def _boundary(self):
        i = self.index
        # Probe all maps after each specialist family and composite complexity band.
        def group(t):
            return t["family"], t["complexity"]
        full = not i or self.complete or group(self.tasks[i-1]) != group(self.tasks[i])
        names = self.families if full else self.families[i-1:i+1]
        results = self._probe(names, self.cfg["probe_seed"], self.cfg["probe_episodes"])
        self.evaluations.append(dict(completed_stages=i, tasks=results, global_steps=self._trainer.collected_steps,
                                     policy_version=self._trainer.checkpoint_progress()["updates"]))
        stats = self._write_results()
        if self.wandb:
            values = {"cl/global_steps": self._trainer.collected_steps}
            for score, data in stats.items():
                values.update({f"cl/{score}/{k}": v for k,v in data["history"][-1].items() if v is not None})
                if i:
                    values["cl/current_"+score] = results[self.families[i-1]][score]
            values["cl/completed_tasks"] = i
            if self.strict:
                values["cl/mastery_fraction"] = i / len(self.tasks)
            values["cl/mastered"] = sum(s["reason"] == "mastered" for s in self.stages)
            if self.gate and i:
                values["cl/mastery_rate"] = values["cl/mastered"] / i
            self.wandb.log_metrics(values)
        self.checkpointer._save(self.output / "latest.pt", resumable=True)
        if self._trainer.collected_steps in self.scenario["checkpoint"]["milestones"]:
            self.checkpointer._save(self.output / f"step_{self._trainer.collected_steps}.pt", resumable=True)

    def _write_results(self):
        stats = {s: sparse_metrics(self.evaluations, self.families, s) for s in SCORES}
        mastered = [s["task"] for s in self.stages if s["reason"] == "mastered"]
        status = {}
        if self.strict:
            stopped = self.budget_exhausted and not self.complete and self.reason is None
            status = dict(stop_reason="all_mastered" if self.complete else
                          "global_budget_exhausted" if stopped else None,
                          unfinished_task=self.families[self.index] if stopped else None,
                          unfinished_steps=self._trainer.collected_steps - self.stage_start if stopped else None,
                          mastery_fraction=len(mastered) / len(self.tasks))
        atomic_json(self.output / "continual_results.json", dict(**status,
            protocol=self.cfg, task_order=self.families, complete=self.complete, metrics=stats,
            global_steps=self._trainer.collected_steps, completed_tasks=self.index,
            mastered_tasks=mastered, mastered_count=len(mastered),
            mastery_rate=len(mastered)/self.index if self.gate and self.index else None,
            evaluations=self.evaluations, stages=self.stages, checks=self.checks,
            metric_notes="FWT is zero-shot improvement versus initialization. Fixed probes by task key. Null means unobserved. AUC uses full sweeps only. "
                         "BWT and retention compare prior tasks to post-training scores. "
                         "Zero-shot deltas use the initial policy. No independent reference agents."))
        return stats

    def run(self, trainer):
        trainer.total_steps, trainer.n_episodes = self.total, 0
        trainer.checkpoint_ready = True
        if trainer._resume_state:
            restore_rng(trainer._resume_state["rng"])
        if not self.evaluations:
            self._boundary()
        while not self.complete:
            if self.budget_exhausted and self.reason is None:
                break
            if not self.stage_reached():
                active = deepcopy(self.scenario)
                bundles = [self.tasks[self.index]["bundle"]]
                if self.cfg["rehearsal"]:
                    bundles.extend(self.validation[s["task"]] for s in self.stages if s["reason"] == "mastered")
                active["environment"].update(map_bundles=bundles, map_bundles_train=bundles, map_bundles_eval=bundles)
                self._started = time.perf_counter()
                self._train_stage(trainer, active, self.total)
                self.elapsed = self.wall_seconds()
                self._started = None
            if not self.stage_reached() or (self.strict and self.reason != "mastered"):
                break
            steps = trainer.collected_steps - self.stage_start
            if not trainer.checkpoint_ready or trainer._pending_learning_steps or steps > self.cap:
                raise RuntimeError("Invalid curriculum transition")
            self.stages.append(dict(task=self.families[self.index], steps=steps, reason=self.reason,
                global_steps=trainer.collected_steps, cap=self.cap, reserve_limited=not self.strict and self.cap < self.budget,
                steps_to_mastery=steps if self.reason == "mastered" else None, seconds=self.elapsed,
                **self._exposure()))
            self.index += 1
            self.stage_start, self.streak, self.reason, self.elapsed = trainer.collected_steps, 0, None, 0.
            self.baseline = trainer.exposure.copy()
            trainer.worker_states.clear()
            trainer._worker_policy_starts.clear()
            trainer._resume_state = None
            self._boundary()
            if trainer._should_stop() or trainer._diagnostic_stop_reached():
                break
        for hook in trainer.hooks:
            trainer.call_hook(hook, "on_training_end")
        self._write_results()
