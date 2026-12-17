from marl_race.experiments import ray_tune_trials as adapter


def settings(tmp_path, mode="online"):
    return {"root": str(tmp_path), "experiment_id": "recovery", "mode": "both", "total_steps": 9,
            "seed": 42, "checkpoint_every_steps": 4, "checkpoint_every_updates": None,
            "evaluation": False, "overrides": [], "scenarios": adapter.SCENARIOS,
            "wandb": {"mode": mode, "group": None, "project": "test", "entity": "test"},
            "git_sha": "original-sha", "trial_timeout": 30, "poll_interval": .001}
