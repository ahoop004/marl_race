from types import SimpleNamespace
import numpy as np
import torch
from tensordict import TensorDictBase
from tasks import RaceTask
from support.race_task import ScriptedEnv, TickReward
from wrappers.actions.composer import ActionComposer
from wrappers.observations.composer import ObservationComposer
from wrappers.observations.ego import LidarComponent

IDS = ("car_0", "car_1")


def team_task(events, repeat=1):
    class Core(ScriptedEnv):
        possible_agents = (*IDS, "car_2", "car_3")
        trainable_agents = IDS
        fixed_policy_agents = ("car_2", "car_3")
        render_mode = None

        def close(self):
            self.closed = True

    core = Core(events)
    controllers = {aid: SimpleNamespace(act=lambda obs: np.zeros(2, dtype=np.float32))
                   for aid in core.fixed_policy_agents}
    return RaceTask(
        core, policy_agents=IDS, fixed_controllers=controllers,
        obs_composers={aid: ObservationComposer([LidarComponent(1, 10, normalize=False)]) for aid in IDS},
        reward_composers={aid: TickReward() for aid in IDS},
        action_composers={aid: ActionComposer([]) for aid in IDS},
        action_repeat=repeat, team_reward_agent_id=IDS[0],
    )


def zero_policy(data: TensorDictBase):
    data["agents", "action"] = torch.zeros_like(data["agents", "observation"][..., :1]).expand(
        *data["agents", "observation"].shape[:-1], 2).clone()
    return data
