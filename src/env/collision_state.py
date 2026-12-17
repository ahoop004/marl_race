"""Collision termination helpers and per-agent race lifecycle state."""
from __future__ import annotations

from typing import Dict, Mapping, Sequence, Optional, Tuple

import numpy as np

from env.types import AgentLifecycleRecord, AgentRaceStatus, TerminalReason


def validate_target_laps(value: object) -> int:
    """Validate and return the configured positive integer race distance."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("environment.target_laps must be a positive integer")
    target_laps = int(value)
    if target_laps <= 0:
        raise ValueError("environment.target_laps must be a positive integer")
    return target_laps


class RaceLifecycle:
    """Framework-independent owner of monotonic per-agent race results."""

    def __init__(self, agent_ids: Sequence[str], target_laps: int, *, finish_on_laps: bool = True,
                 lap_finish_agents=None, no_progress=None) -> None:
        self.agent_ids = tuple(str(agent_id) for agent_id in agent_ids)
        self.target_laps = validate_target_laps(target_laps)
        self.finish_on_laps = finish_on_laps
        self.lap_finish_agents = set(self.agent_ids if lap_finish_agents is None else lap_finish_agents)
        if not self.lap_finish_agents <= set(self.agent_ids):
            raise ValueError("lap_finish_agents contains unknown agents")
        no_progress = no_progress or {}
        if not isinstance(no_progress, Mapping):
            raise ValueError("no_progress must be a mapping")
        self._no_progress_timeout = float(no_progress.get("timeout_s", 0.0))
        self._no_progress_distance = float(no_progress.get("min_progress_m", 1.0))
        if (not np.isfinite(self._no_progress_timeout) or self._no_progress_timeout < 0
                or not np.isfinite(self._no_progress_distance) or self._no_progress_distance <= 0):
            raise ValueError("no_progress requires timeout_s >= 0 and min_progress_m > 0")
        self.collisions = np.zeros(len(self.agent_ids), dtype=bool)
        self.lap_counts = np.zeros(len(self.agent_ids), dtype=np.float32)
        self.lap_times = np.zeros(len(self.agent_ids), dtype=np.float32)
        self.crossings = np.zeros(len(self.agent_ids), dtype=bool)
        self.reset()

    def reset(self) -> None:
        self.collisions.fill(False)
        self.lap_counts.fill(0)
        self.lap_times.fill(0)
        self.crossings.fill(False)
        self._progress = {aid: [0., 0., 0.] for aid in self.agent_ids} if self._no_progress_timeout else {}
        self.records = {
            agent_id: AgentLifecycleRecord(
                agent_id=agent_id,
                target_laps=self.target_laps,
                finish_on_laps=self.finish_on_laps and agent_id in self.lap_finish_agents,
            )
            for agent_id in self.agent_ids
        }
        self._next_finish_position = 1

    @property
    def active_agents(self) -> Tuple[str, ...]:
        return tuple(
            agent_id
            for agent_id in self.agent_ids
            if self.records[agent_id].is_active
        )

    @property
    def episode_done(self) -> bool:
        return all(not record.is_active for record in self.records.values())

    def begin_step(self) -> None:
        for record in self.records.values():
            record.lap_crossed = False

    def record_lap_crossing(self, agent_id: str, *, step: int) -> bool:
        """Record one accepted crossing and finish at the configured distance."""
        record = self._record(agent_id)
        if not record.is_active:
            return False
        record.lap_crossed = True
        record.lap_count += 1
        record.lap_time_steps = (None if record.lap_start_step is None
                                 else int(step) - record.lap_start_step)
        record.lap_start_step = int(step)
        if self.finish_on_laps and record.race_completed:
            return self._transition(
                agent_id,
                AgentRaceStatus.FINISHED,
                TerminalReason.RACE_COMPLETE,
                step=step,
                finish_position=self._next_finish_position,
            )
        return False

    def end_task(self, agent_id, reason, step):
        status = (AgentRaceStatus.CRASHED if reason in ("collision", "track_boundary")
                  else AgentRaceStatus.TASK_COMPLETE)
        self._transition(agent_id, status, TerminalReason(reason), step=step)

    end_section = end_task

    def record_collision(self, agent_id: str, *, step: int) -> bool:
        return self._transition(
            agent_id,
            AgentRaceStatus.CRASHED,
            TerminalReason.COLLISION,
            step=step,
        )

    def record_track_boundary(self, agent_id: str, *, step: int) -> bool:
        return self._transition(agent_id, AgentRaceStatus.CRASHED,
                                TerminalReason.TRACK_BOUNDARY, step=step)

    def truncate_active(self, *, step: int, reason: TerminalReason = TerminalReason.TIME_LIMIT) -> Tuple[str, ...]:
        transitioned = []
        for agent_id in self.active_agents:
            if self._transition(
                agent_id,
                AgentRaceStatus.TRUNCATED,
                reason,
                step=step,
            ):
                transitioned.append(agent_id)
        return tuple(transitioned)

    def _transition(
        self,
        agent_id: str,
        status: AgentRaceStatus,
        reason: TerminalReason,
        *,
        step: int,
        finish_position: Optional[int] = None,
    ) -> bool:
        record = self._record(agent_id)
        if not record.is_active:
            return False
        record.status = status
        record.terminal_reason = reason
        record.terminal_step = int(step)
        record.finish_position = finish_position
        if status is AgentRaceStatus.FINISHED:
            self._next_finish_position += 1
        return True

    def _record(self, agent_id: str) -> AgentLifecycleRecord:
        try:
            return self.records[str(agent_id)]
        except KeyError as exc:
            raise KeyError(f"unknown agent_id: {agent_id}") from exc

    def _stalled(self, infos, trainable, track_length, time):
        if not self._no_progress_timeout:
            return False
        if track_length <= 0:
            raise ValueError("no_progress requires centerline features and a valid centerline")
        active = set(self.active_agents)
        for aid in active:
            # Signed distance keeps reversing and retracing from resetting the timer.
            state = self._progress[aid]
            state[0] += infos[aid]["centerline"]["progress_delta"] * track_length
            if state[0] >= state[1] + self._no_progress_distance:
                state[1], state[2] = state[0], time
        relevant = active.intersection(trainable) or active
        return bool(relevant) and all(time - self._progress[aid][2] + 1e-9 >= self._no_progress_timeout
                                      for aid in relevant)

    def resolve_step(self, active, infos, crossings, collisions, *, step, time, max_steps,
                     terminate_boundary, terminate_collision, track_length, trainable, mode):
        """LapTracker has already recorded finishes. The first terminal cause wins."""
        for idx, aid in enumerate(self.agent_ids):
            self.lap_counts[idx] = self.records[aid].lap_count
            self.crossings[idx] = crossings.get(aid, False)
            if self.crossings[idx]:
                self.lap_times[idx] = time
        for aid in active:
            if infos[aid].get("track_limits", {}).get("exceeded"):
                infos[aid]["boundary_event"] = True
                if terminate_boundary:
                    self.record_track_boundary(aid, step=step)
        for idx, aid in enumerate(self.agent_ids):
            if idx < len(collisions) and collisions[idx]:
                self.collisions[idx] = True
                if aid in active and terminate_collision.get(aid, True):
                    self.record_collision(aid, step=step)

        timeout = max_steps > 0 and step + 1 >= max_steps
        if self._stalled(infos, trainable, track_length, time) or timeout:
            self.truncate_active(step=step, reason=TerminalReason.TIME_LIMIT if timeout else TerminalReason.NO_PROGRESS)

        terminated = {aid: r.status in (AgentRaceStatus.FINISHED, AgentRaceStatus.CRASHED, AgentRaceStatus.TASK_COMPLETE)
                      for aid, r in self.records.items()}
        truncated = {aid: r.status is AgentRaceStatus.TRUNCATED for aid, r in self.records.items()}
        if mode == "all_agents":
            done = self.episode_done
        else:
            terminated, done = apply_episode_termination_policy(
                terminated, truncated, active_agents=active, possible_agents=self.agent_ids,
                trainable_agents=trainable, mode=mode)
        return terminated, truncated, done


def normalize_episode_termination_mode(value: object) -> str:
    """Return the canonical joint-episode termination policy name."""
    aliases = {
        "any": "any_agent",
        "any_agent": "any_agent",
        "any_relevant_agent": "any_agent",
        "all": "all_agents",
        "all_agents": "all_agents",
        "individual": "all_agents",
        "all_trainable": "all_trainable",
    }
    mode = aliases.get(str(value or "any_agent").strip().lower())
    if mode is None:
        supported = ", ".join(sorted(set(aliases.values())))
        raise ValueError(
            f"Unsupported episode_termination.mode {value!r}; expected one of: {supported}"
        )
    return mode


def apply_episode_termination_policy(
    terminations: Mapping[str, bool],
    truncations: Mapping[str, bool],
    *,
    active_agents: Sequence[str],
    possible_agents: Sequence[str],
    trainable_agents: Sequence[str],
    mode: str,
) -> Tuple[Dict[str, bool], bool]:
    """Apply a scenario-level policy to per-agent terminal events.

    A time limit always ends the joint episode. For ``any_agent``, a terminal
    event from one active agent ends all active agents. The other policies keep
    individual terminal flags until their configured group has finished.
    """
    resolved = normalize_episode_termination_mode(mode)
    result = {aid: bool(terminations.get(aid, False)) for aid in possible_agents}
    active = set(active_agents)
    remaining = {aid for aid in active if not result.get(aid, False)}

    time_limit = any(bool(truncations.get(aid, False)) for aid in active)
    if time_limit:
        return result, True

    if resolved == "any_agent":
        episode_done = any(result.get(aid, False) for aid in active)
        if episode_done:
            for aid in active:
                result[aid] = True
        return result, episode_done

    if resolved == "all_trainable":
        relevant = set(trainable_agents) & active
        episode_done = bool(relevant) and not any(aid in remaining for aid in relevant)
        return result, episode_done

    return result, not remaining
