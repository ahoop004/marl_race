from types import SimpleNamespace
import numpy as np
from env.types import GlobalState, StepFacts
from tasks import RaceTask
from wrappers.actions.composer import ActionComposer
from wrappers.observations.composer import ObservationComposer
from wrappers.observations.ego import LidarComponent


class ScriptedEnv:
    possible_agents = ("learner", "opponent")
    trainable_agents = ("learner",)
    fixed_policy_agents = ("opponent",)
    timestep = 0.05

    def __init__(self, events):
        self.events = events
        self.vector = np.zeros(1, dtype=np.float32)
        self.raw = {aid: {"lidar": self.vector, "scans": self.vector} for aid in self.possible_agents}
        self.infos = {aid: {"nested": {"tick": self.vector}} for aid in self.possible_agents}
        self.calls = []

    def reset(self, seed=None, options=None):
        self.reset_args = (seed, options)
        self.vector.fill(0)
        self.tick, self.episode_done = 0, False
        self.agents = list(self.possible_agents)
        self.calls.clear()
        return self.raw, self.infos

    def get_global_state(self):
        return GlobalState(self.possible_agents, self.vector)

    def step(self, actions):
        self.calls.append({aid: action.copy() for aid, action in actions.items()})
        self.tick += 1
        self.vector.fill(self.tick)
        removed, done, term, trunc = self.events.get(self.tick, ((), False, (), ()))
        self.agents = [aid for aid in self.agents if aid not in removed]
        self.episode_done = done
        if done:
            self.agents = []
        terms = {aid: aid in term for aid in self.possible_agents}
        truncs = {aid: aid in trunc for aid in self.possible_agents}
        self.last_step_facts = StepFacts({}, self.get_global_state(), {}, terms, truncs, self.infos)
        return self.raw, {}, terms, truncs, self.infos


class TickReward:
    def reset(self):
        self.contexts = []

    def compute(self, context, team=False):
        if team:
            return 10.0, {"shared": 10.0}
        self.contexts.append(context)
        value = float(context["info"]["nested"]["tick"][0])
        return value, {"tick": value}


def make_task(events, repeat=3, team=False):
    env = ScriptedEnv(events)
    controller = SimpleNamespace(calls=0, resets=0)

    def reset():
        controller.resets += 1

    def act(obs):
        controller.calls += 1
        raise RuntimeError("Exercise the existing zero-action fallback")

    controller.reset, controller.act = reset, act
    action = ActionComposer.from_config(
        np.array([-1, 0], dtype=np.float32), np.array([1, 5], dtype=np.float32),
        {"speed_control": "acceleration", "max_acceleration": 2, "max_deceleration": 2},
        decision_dt=env.timestep * repeat,
    )
    reward = TickReward()
    task = RaceTask(
        env, policy_agents=["learner"], fixed_controllers={"opponent": controller},
        obs_composers={"learner": ObservationComposer([LidarComponent(1, 10, normalize=False)])},
        reward_composers={"learner": reward}, action_composers={"learner": action},
        action_repeat=repeat, team_reward_agent_id="learner" if team else None,
    )
    return task, controller, reward
