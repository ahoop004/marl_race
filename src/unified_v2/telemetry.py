"""One sample per PPO boundary, after recurring checkpoint and queue services."""

import json
import os
import time
from pathlib import Path

import torch

from training.hooks import TrainingHook
from unified_v2.state import write


class Telemetry(TrainingHook):
    def __init__(self, output, scenario):
        self.out = Path(output)
        self.warmup = scenario['experiment']['profiling_warmup_updates']
        self.hierarchical = bool(scenario.get('hierarchical'))
        self.started = time.monotonic()
        self.baseline = None
        self.count = 0
        self.peak = 0
        self.sample = None

    def on_update(self, metrics):
        t = self._trainer
        ll = metrics['train/update_environment_steps']
        samples = metrics['train/update_agent_samples']
        elapsed = metrics['perf/elapsed_seconds']
        collect = metrics['perf/collection_seconds']
        self.count += 1
        cpu = metrics.get('perf/process/cpu_seconds', 0)
        memory = metrics.get('perf/process/peak_rss_bytes', 0)
        for worker in t.worker_metrics.values():
            cpu += worker.get('cpu_seconds', 0)
            memory += worker.get('peak_rss_bytes', 0)
        selection = next(h for h in t.hooks if hasattr(h, 'evaluation_seconds'))
        gpu = None
        if t.agent.device.type == 'cuda':
            try:
                gpu = torch.cuda.utilization(t.agent.device)
            except Exception:  # Optional NVML bindings can also raise driver-specific errors.
                pass
        self.peak = max(self.peak, memory / 2**20)
        self.sample = dict(
            **t.checkpoint_progress(),
            ll_decisions=t.collected_steps,
            simulated_seconds=t._physics_steps * t.task.timestep,
            learner_samples=t._agent_steps,
            hl_decisions=t._agent_steps if self.hierarchical else 0,
            ll_batch=ll,
            hl_batch=samples if self.hierarchical else 0,
            target=t.total_steps,
            overshoot=max(0, t.collected_steps - t.total_steps),
            collection_s=collect,
            collector_rate=ll / max(collect, 1e-9),
            learner_s=metrics['perf/update_seconds'],
            cpu_percent=100 * cpu / max(elapsed, 1e-9),
            gpu_percent=gpu,
            peak_mb=self.peak,
            minibatch_min=metrics.get('train/minibatch_min', t.agent.batch_size),
            minibatch_max=metrics.get('train/minibatch_max', t.agent.batch_size),
            batch_optimizer_steps=metrics['train/optimizer_steps'],
            evaluation_s=selection.evaluation_seconds,
            blocked_s=selection._blocked,
        )

    def on_checkpoint_boundary(self):
        row = self.sample
        elapsed = time.monotonic() - self.started
        row.update(
            elapsed=elapsed,
            timestamp=time.time(),
            rate=0.0,
            hl_rate=0.0,
            cpu_hours=elapsed * int(os.getenv('SLURM_CPUS_PER_TASK', 1)) / 3600,
            gpu_hours=elapsed * int(self._trainer.agent.device.type == 'cuda') / 3600,
        )
        if self.baseline is None or self.count <= self.warmup:
            self.baseline = elapsed, row['ll_decisions'], row['hl_decisions']
        else:
            wall, ll, hl = self.baseline
            row.update(
                rate=(row['ll_decisions'] - ll) / (elapsed - wall),
                hl_rate=(row['hl_decisions'] - hl) / (elapsed - wall),
            )
        with (self.out / 'telemetry.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        write(self.out / 'telemetry.json', row)
