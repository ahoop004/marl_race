from copy import deepcopy
import torch
from agents.common.ppo_policy import PPOPolicy


def modular_transfer_pair(preset="cnn1d_base", head="mlp", actor_mode="shared", beams=108, *, native_schedule=False):
    """Small models with real resolved contracts and deliberately different critics."""
    from agents.common.mappo_policy import MAPPOPolicy
    from agents.torchrl_mappo import TorchRLMAPPOAgent
    from core.scenario import load_and_expand_scenario
    from support.mappo import BOUNDS, IDS, params as team_params
    from wrappers.observations.composer import ObservationComposer

    configs, composers = [], []
    for path in ("ppo_lap_completion_pretrain", "mappo_2v2_completion_scratch"):
        choices = [f"network={preset}", f"environment.lidar_beams={beams}",
                   "network.actor_hidden_dims=[8,6]", "network.critic_hidden_dims=[7]"]
        if "cnn" in preset:
            choices += ["network.actor.encoder.channels=[4,8]", "network.actor.encoder.pool_bins=3",
                        "network.actor.encoder.lidar_features=8", "network.actor.encoder.vehicle_features=4",
                        "network.actor.encoder.neighbor_features=4", "network.actor.encoder.vehicle_hidden_dims=[5]",
                        "network.actor.encoder.neighbor_hidden_dims=[5]"]
            if preset == "rescnn1d_base":
                choices += ["network.actor.encoder.num_blocks=1"]
        if head == "resmlp":
            choices += ["network.actor.architecture=resmlp", "++network.actor.width=16", "++network.actor.num_blocks=2"]
        config = load_and_expand_scenario(f"configs/scenarios/{path}.yaml", overrides=choices)
        configs.append(config)
        composers.append(ObservationComposer.from_config(config["agents"]["car_0"]["observation"], config["environment"]))
    source_config, target_config = configs
    # A CNN source critic must never restrict the independently chosen global-state critic.
    if "cnn" in preset:
        source_config["network"]["critic"]["encoder"] = deepcopy(source_config["network"]["actor"]["encoder"])
        target_config["network"]["actor"]["encoder"].update(neighbor_features=6, neighbor_hidden_dims=[7])
    target_config["network"]["critic"].update(architecture="resmlp", width=13, num_blocks=1)
    common = dict(device="cpu", learning_rate=.001, lr_schedule="linear", learning_rate_end=.0001)
    source_params = dict(common, network=source_config["network"], _observation_contract=composers[0].contract)
    target_params = team_params(**common, network=target_config["network"], actor_mode=actor_mode,
                               _observation_contract=composers[1].contract)
    if native_schedule:
        target_params.update(lr_schedule="step", learning_rate_end=None,
                             lr_scheduler_kwargs={"step_size": 1, "gamma": .5})
    torch.manual_seed(101)
    source = PPOPolicy(composers[0].obs_dim, *BOUNDS, source_params, training=True)
    with torch.no_grad():
        source.actor.log_std.copy_(torch.tensor([-.4, .3]))
    source.set_training_progress(.8)
    torch.manual_seed(202)
    target = TorchRLMAPPOAgent(composers[1].obs_dim, 3, *BOUNDS, IDS, target_params)
    torch.manual_seed(202)
    control = MAPPOPolicy(composers[1].obs_dim, 3, *BOUNDS, IDS, target_params)
    for key, value in control.critic.state_dict().items():
        torch.testing.assert_close(value, target.critic.state_dict()[key], rtol=0, atol=0)
    return source, target


def modular_lora_pair(preset="cnn1d_base", head="mlp", beams=108, *, mode="per_agent", train_log_std=True):
    from agents.torchrl_mappo import TorchRLMAPPOAgent
    from support.mappo import BOUNDS, IDS, params

    source, control = modular_transfer_pair(preset, head, beams=beams)
    options = params(network=control.network_config, _observation_contract=control.observation_contract,
        actor_mode="shared", learning_rate=.02, optimizer="adamw", optimizer_kwargs={"weight_decay": .2},
        lora={"target": "actor_head", "mode": mode, "rank": 2, "alpha": 3.,
              "train_log_std": train_log_std, "per_agent_log_std": mode == "per_agent"})
    torch.manual_seed(202)
    target = TorchRLMAPPOAgent(control.obs_dim, control.global_state_dim, *BOUNDS, IDS, options)
    for name, value in control.critic.state_dict().items():
        torch.testing.assert_close(value, target.critic.state_dict()[name], rtol=0, atol=0)
    return source, target, options
