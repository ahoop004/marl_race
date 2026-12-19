"""Persistent CPU episode workers for asynchronous PPO selection."""
from collections import deque
from multiprocessing import get_context, parent_process
from multiprocessing.connection import wait
import os
import resource
import threading
import time
import traceback

from agents.common.inference import read_inference
from training.algorithms import create_learner
from training.runtime import evaluation_mode
from training.selection import create_selection_evaluator

CTX = get_context("spawn")


def watch_parent():
    # A scheduler kill can skip finally blocks, including during a long episode.
    parent = parent_process()

    def monitor():
        wait([parent.sentinel])
        os._exit(1)

    threading.Thread(target=monitor, daemon=True).start()


def configure_cpu():
    import torch
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP", "MKL", "OPENBLAS", "NUMBA", "NUMEXPR", "BLIS"):
        os.environ[name + "_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def load_policy(agent, checkpoint):
    snapshot = read_inference(checkpoint, with_digest=True)
    agent.load_for_evaluation(snapshot)
    return snapshot["_identity"]["sha256"], snapshot["metadata"]["progress"]["updates"]


def _worker(pipe, args, rewards):
    watch_parent()
    configure_cpu()
    try:
        evaluator = create_selection_evaluator(*args)
        try:
            evaluator.include_rewards = rewards
            evaluator.bind_agent(create_learner("ppo", *args[-2:], training=False))
            protocol = evaluator.protocol()
            pipe.send(("ready", protocol))
            while (job := pipe.recv()) is not None:
                if isinstance(job, tuple):
                    started = time.process_time()
                    pipe.send(("loaded", load_policy(evaluator.agent, job[0])))
                elif job == "stats":
                    pipe.send(("stats", (os.getpid(), time.process_time() - started,
                                         resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
                else:
                    with evaluation_mode(evaluator.agent, preserve_rng=False):
                        pipe.send(("episode", evaluator._evaluate_episode(job, protocol)))
        finally:
            evaluator.close()
    except EOFError:
        return
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def receive(pipe, expected):
    try:
        kind, payload = pipe.recv()
    except (EOFError, OSError) as exc:
        raise RuntimeError("Evaluation process exited unexpectedly; resume to retry") from exc
    if kind != expected:
        raise RuntimeError(f"Expected {expected}, received {kind}: {payload}")
    return payload


def shutdown(children):
    for pipe in children:
        try:
            pipe.send(None)
        except OSError:
            pass
        pipe.close()
    for process in children.values():
        process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join()
        process.close()
    children.clear()


class EvaluationPool:
    """One in-flight snapshot. Pipes carry indices, never models or environments."""

    def __init__(self, args, workers, *, rewards=False):
        if type(workers) is not int or workers < 1:
            raise ValueError("Expected positive evaluation worker count")
        self.children = {}
        self.evaluator = create_selection_evaluator(*args)
        self.evaluator.include_rewards = rewards
        try:
            if workers == 1:  # Standalone sequential reference.
                self.evaluator.bind_agent(create_learner("ppo", *args[-2:], training=False))
            else:
                for _ in range(workers):
                    pipe, remote = CTX.Pipe()
                    process = CTX.Process(target=_worker, args=(remote, args, rewards), daemon=True)
                    process.start()
                    remote.close()
                    self.children[pipe] = process
                # The coordinator has no actor. Preserve the workers' actual
                # inference strategy (including learned duration) in reports.
                protocols = [receive(pipe, "ready") for pipe in self.children]
                self.protocol = protocols[0]
                if any(p != self.protocol for p in protocols):
                    raise ValueError("Inconsistent worker evaluation protocols")
        except BaseException:
            self.close()
            raise

    def close(self):
        shutdown(self.children)
        self.evaluator.close()

    def evaluate(self, checkpoint, identity, startup=0.):
        start, cpu = time.perf_counter(), time.process_time()
        ev = self.evaluator
        for pipe in self.children:
            pipe.send((checkpoint,))
        identities = ([receive(pipe, "loaded") for pipe in self.children] if self.children
                      else [load_policy(ev.agent, checkpoint)])
        if any(value != identity for value in identities):
            raise ValueError(f"Wrong checkpoint identity, expected {identity}, received {identities}")
        loaded = time.perf_counter()
        if self.children:
            summary, counts = self._dispatch()
            for pipe in self.children:
                pipe.send("stats")
            usage = [receive(pipe, "stats") for pipe in self.children]
        else:
            summary = ev.evaluate(preserve_rng=False)
            counts = [(ev.episodes, sum(row["physics_steps"] for row in summary["episode_results"]))]
            usage = [(os.getpid(), 0., 0)]
        seconds = time.perf_counter() - loaded
        steps = sum(n for _, n in counts)
        stats = dict(evaluation_workers=len(counts), evaluation_startup_seconds=startup,
            evaluation_load_seconds=loaded-start, evaluation_seconds=seconds,
            evaluation_wall_seconds=startup + (loaded - start) + seconds,
            evaluation_steps=steps, evaluation_steps_per_second=steps/seconds,
            evaluation_episodes_per_second=ev.episodes/seconds,
            evaluation_imbalance=max(n for _, n in counts)*len(counts)/max(1, steps),
            evaluation_cpu_seconds=time.process_time()-cpu + sum(row[1] for row in usage),
            evaluation_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + sum(row[2] for row in usage),
            evaluation_workloads=[dict(pid=pid, episodes=n, steps=s)
                                  for (pid, _, _), (n, s) in zip(usage, counts)])
        return summary, stats

    def _dispatch(self):
        ev = self.evaluator
        protocol = dict(self.protocol)
        # Each global index controls both map scheduler seek and spawn reset.
        schedule = deque(enumerate(protocol["seeds"]))
        active, results = {}, {}
        counts = {pipe: [0, 0] for pipe in self.children}

        def assign(pipe):
            if schedule:
                active[pipe] = schedule.popleft()
                pipe.send(active[pipe][0])

        for pipe in self.children:
            assign(pipe)
        while active:
            for pipe in wait(active):
                index, seed = active.pop(pipe)
                row = receive(pipe, "episode")
                record = row[2]
                if index in results or (record["environment_episode"], record["seed"]) != (index, seed):
                    raise ValueError(f"Duplicate or unexpected evaluation episode {index}")
                results[index] = row
                counts[pipe][0] += 1
                counts[pipe][1] += record["physics_steps"]
                assign(pipe)
        if results.keys() != set(range(ev.episodes)):
            raise ValueError("Incomplete evaluation schedule")
        return ev.aggregate(protocol, (results[i] for i in range(ev.episodes))), list(counts.values())
