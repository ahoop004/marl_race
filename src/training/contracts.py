"""Shared trainer hook interface and learner objective checks."""
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

if TYPE_CHECKING:
    from env.types import TransitionRecord


class TrainingHook:
    """Base class — all methods are no-ops by default."""

    requires_transition_record: Optional[bool] = None
    service_name = None

    def bind_trainer(self, trainer):
        self._trainer = trainer

    def on_episode_start(self, metadata: Dict) -> None:
        """Small reset provenance record, independent of transition capture."""
        pass

    def on_step(self, record: "TransitionRecord") -> None:
        """Called after each agent decision with the full transition record.

        Override to collect transitions for dataset logging, custom metrics,
        or any per-step side-effect.  Default is a no-op.
        """
        pass

    def on_episode_end(
        self,
        episode: int,
        reward: float,
        info: Dict,
        metrics: Dict[str, float],
    ) -> None:
        pass

    def on_update(self, metrics: Dict[str, float]) -> None:
        pass

    def on_training_end(self) -> None:
        pass


def transition_record_hooks(hooks: List[Any]) -> List[Any]:
    """Return hooks that consume full per-agent transition records.

    Explicit ``requires_transition_record`` declarations take priority.  For
    custom hooks without a declaration, an overridden ``on_step`` method is
    treated as requiring the full stable record contract.
    """
    consumers: List[Any] = []
    for hook in hooks:
        explicit = getattr(hook, "requires_transition_record", None)
        if explicit is not None:
            if bool(explicit):
                consumers.append(hook)
            continue
        on_step = getattr(type(hook), "on_step", None)
        if on_step is not None and on_step is not TrainingHook.on_step:
            consumers.append(hook)
    return consumers


def validate_team_reward_composers(composers: Dict, *, trainable_ids: Sequence[str],
                                   opponent_ids: Sequence[str], reward_mode: str,
                                   critic_mode: str, team_return_mode: str,
                                   action_repeat: int) -> bool:
    """Reject shared reward terms unless collection can credit the whole team."""
    contracts = [getattr(composers.get(aid), "team_contract", []) for aid in trainable_ids]
    if not any(contracts):
        return False
    if any(contract != contracts[0] for contract in contracts):
        raise ValueError("All teammates must use identical team reward components")
    if (len(trainable_ids) != 2 or len(opponent_ids) != 2
            or reward_mode != "team_shared" or critic_mode != "shared_team"
            or team_return_mode != "joint" or action_repeat != 1):
        raise ValueError("Team race rewards require 2v2 MAPPO with joint team returns, shared_team critic, team_shared reward, and action_repeat=1")
    return True
