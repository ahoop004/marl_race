import numpy as np
import torch
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type
from agents.torchrl_ppo import TorchRLPPOAgent
from training.hooks import TrainingHook
from training.on_policy import OnPolicyTrainer as TorchRLPPOTrainer
from support.race_task import make_task


def agent(**params):
    return TorchRLPPOAgent(1, np.array([-1, 0]), np.array([1, 5]), {
        "hidden_dims": [], "n_steps": 4, "n_epochs": 2, "batch_size": 2,
        "device": "cpu", **params,
    })


def rollout(policy, observations, *, done=None, terminated=None):
    n = len(observations)
    data = TensorDict({"observation": torch.tensor(observations, dtype=torch.float32).reshape(n, 1)}, [n])
    with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM):
        policy(data)
    data["next"] = TensorDict({
        "observation": data["observation"] + 1,
        "reward": torch.ones(n, 1),
        "done": torch.tensor(done or [False] * n).reshape(n, 1),
        "terminated": torch.tensor(terminated or [False] * n).reshape(n, 1),
    }, [n])
    return data


class Capture(TrainingHook):
    def __init__(self, transitions):
        self.requires_transition_record = transitions
        self.starts, self.steps, self.episodes, self.updates = [], [], [], []
        self.ended = False

    def on_episode_start(self, metadata):
        self.starts.append(metadata)

    def on_step(self, record):
        self.steps.append(record)

    def on_episode_end(self, episode, reward, info, metrics):
        self.episodes.append((episode, reward, info, metrics))

    def on_update(self, metrics):
        self.updates.append(dict(metrics))

    def on_training_end(self):
        self.ended = True


def trainer(hook, **params):
    task, controller, _ = make_task({3: ((), True, (), ("learner", "opponent"))}, repeat=1)
    task.env.render_mode = None
    task.env.close = lambda: None
    result = TorchRLPPOTrainer(
        task, agent(**params), hooks=[hook],
    )
    return result, controller
