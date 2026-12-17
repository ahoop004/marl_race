import numpy as np
import torch
from agents.torchrl_mappo import TorchRLMAPPOAgent

IDS = ["car_0", "car_1"]

BOUNDS = (np.array([-1, 0], dtype=np.float32), np.array([1, 5], dtype=np.float32))


def params(**extra):
    return {"hidden_dims": [], "device": "cpu", "n_steps": 4,
            "n_epochs": 1, "batch_size": 2, "critic_mode": "shared_team",
            "reward_mode": "team_shared", "team_return_mode": "joint",
            "gamma": 0.9, "gae_lambda": 1, **extra}


def learner(**extra):
    return TorchRLMAPPOAgent(1, 1, *BOUNDS, IDS, params(**extra))


def transition(agent, ids, step, reward, terminal, next_state=None, observations=None):
    from tensordict import TensorDict
    observations = observations or {aid: np.full(agent.obs_dim, step, dtype=np.float32) for aid in ids}
    output = agent.sample_batch(ids, observations)
    n = len(IDS)
    agents = TensorDict({
        "observation": torch.zeros(n, agent.obs_dim), "action": torch.zeros(n, agent.action_dim),
        "raw_action": torch.zeros(n, agent.action_dim), "raw_log_prob": torch.zeros(n),
        "index": torch.arange(n), "active": torch.zeros(n, 1, dtype=torch.bool),
    }, [n])
    for aid in ids:
        row = IDS.index(aid)
        agents["observation"][row] = torch.tensor(observations[aid])
        agents["action"][row] = torch.tensor(output.actions[aid])
        agents["raw_action"][row] = torch.tensor(output.raw_actions[aid])
        agents["raw_log_prob"][row] = output.log_probs[aid]
        agents["active"][row] = True
    return TensorDict({"agents": agents, "state": torch.full((agent.global_state_dim,), float(step)),
        "next": TensorDict({
            "state": torch.full((agent.global_state_dim,), float(step + 1 if next_state is None else next_state)),
            "agents": TensorDict({"index": torch.arange(n)}, [n]),
            "team_reward": torch.tensor([float(reward)]),
            "learning": TensorDict({"done": torch.tensor([terminal]),
                                    "terminated": torch.tensor([terminal])}, []),
        }, [])}, [])
