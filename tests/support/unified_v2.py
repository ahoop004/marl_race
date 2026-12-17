from pathlib import Path
import pytest
from marl_race.experiments import p1_factorial as factorial
from unified_v2.plan import build, digest, scenario, settings


@pytest.fixture(scope='module')
def plan(tmp_path_factory):
    spec = factorial.SPEC
    row = factorial.design()[0]
    params = {**spec['fixed'], **{k: row[k] for k in factorial.FACTORS}}
    row.update(
        seed=42,
        run_id='fixture',
        wandb_id='fixture',
        budget=9216000,
        index=0,
        evaluation_workers=8,
        sweep_stage='screening',
        parameters={f'algorithm.params.{k}': v for k, v in params.items()},
    )
    source = {'resolved': factorial.compose(row)}
    return build(tmp_path_factory.mktemp('plan'), settings(), dict(source=source, sha256=digest(source)))


@pytest.fixture(scope='module')
def bank(plan):
    """Construct tiny test artifacts from untrained V2 policies in a temporary root."""
    import torch
    from marl_race.experiments.phase2 import parity

    from core.task_builder import create_race_task
    from training.algorithms import create_learner, learner_params
    from unified_v2.state import sha

    torch.set_num_threads(1)
    skills = []
    for i in range(len(plan['spec']['specialists']) + 1):
        name = f'L{i}' if i else 'P0'
        c = scenario(plan, plan['jobs'][name])
        task = create_race_task(c)
        try:
            agent = create_learner('ppo', task.spec, learner_params(c, task.spec, 'ppo'))
            if i:
                agent.initialize_from_checkpoint(Path(skills[0]['checkpoint']), scope='actor_and_critic')
            path = Path(plan['root']) / (name + '.pt')
            split = dict(train=c['maps']['train'], eval=c['maps']['selection'])
            agent.save_checkpoint(
                path, configuration=c, provenance=dict(seed=42, map_split=split), selection={'fixture': True}
            )
            skills.append(
                dict(id=i, name=plan['jobs'][name].get('skill', 'base'), checkpoint=str(path), sha256=sha(path))
            )
        finally:
            task.close()
    parity(dict(skills=skills))
    return dict(skills=skills)
