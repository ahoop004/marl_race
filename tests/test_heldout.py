import pytest
from unified_v2 import heldout as h, baselines
from unified_v2.plan import scenario
from unified_v2.state import digest
from support.unified_v2 import plan, bank  # noqa: F401


def test_inventory(plan):
    trials = h.protocol(plan['spec']['benchmark'])
    # directed_turns.v3 has 214 test and 159 original segments in the five specialist families.
    assert {k: len(v) for k, v in trials.items()} == {'test': 120 + 2 * 214, 'original': 80 + 2 * 159}
    for split, rows in trials.items():
        assert {r['split'] for r in rows} == {split}
        assert all(n == 10 for n in h.Counter(t['map'] for t in rows if t['mode'] == 'lap').values())
    jobs = h.matrix({**plan['jobs'], **baselines.matrix(plan)}, 'fixture')
    assert len(jobs) == 123 and len(jobs['heldout-report']['depends']) == 122
    assert jobs['test-G1-K05']['depends'] == ['bank']
    assert jobs['original-P11']['depends'] == ['P11']
    assert jobs['test-D6']['depends'] == ['D6', 'bank']


@pytest.mark.slow
def test_summaries(plan, bank, tmp_path):
    from hierarchical.benchmark import enumerate_trials, run_group, digest as key
    import pandas as pd

    cfg = dict(
        plan['spec']['benchmark'],
        maps=['validation_composite_01'],
        lap_seconds=0.15,
        segment_seconds=0.15,
        max_segments_per_map=1,
    )
    trials = list(enumerate_trials(cfg))
    frames = []
    for name in ('P0', 'L1', 'G2-K20'):
        c = scenario(plan, plan['jobs'][name])
        if name.startswith('G'):
            c['hierarchical']['bank'] = bank
            desc = dict(name=name, sha256=digest(c))
        else:
            desc = dict(bank['skills'][int(name[-1])], name=name)
        c['diagnostics'].update(characteristics=True, evaluation_traces=True)
        c['_benchmark_policy'] = desc
        out = tmp_path / name
        out.mkdir()
        paths = []
        for t in trials:
            work = (out, c, [t], [None], True)
            assert run_group(work)['completed'] == 1
            assert run_group(work)['resumed'] == 1
            paths.append(out / key([t, desc['sha256']]) / 'evaluation_report.json')
        h.summarize(paths, trials, desc, out)
        frames.append(pd.read_json(out / 'episodes.jsonl', lines=True, convert_dates=False))
    frame = pd.concat(frames, ignore_index=True)
    h.compare(frame, tmp_path, group=['P0', 'L1', 'G2-K20'], bootstrap=100)
    assert len(pd.read_csv(tmp_path / 'paired.csv')) == 3 * 15
    frame.loc[0, 'initial'] = 'different'
    with pytest.raises(ValueError, match='Unmatched'):
        h.compare(frame, tmp_path)


def test_offline_legacy_and_linked_races(tmp_path):
    import json
    from hierarchical.analysis import analyze
    from utils.artifacts import json_digest

    for size in (1, 2, 4):
        lineup = {str(i): {} for i in range(size)}
        for policy in ('old', 'new'):
            folder = tmp_path / str(size) / policy
            folder.mkdir(parents=True)
            meta = dict(scenario=str(size), method=policy, training_seed=7, seeds=[1, 2])
            races, cars = [], []
            for seed in meta['seeds']:
                ok = policy == 'new' or seed == 1
                agents = {a: dict(team='trainable' if int(a) < max(1, size//2) else 'fixed',
                          start_pose=[int(a), seed, 0], finished=ok, normalized_progress=.9876543210987654,
                          mean_valid_lap_time_s=2.1 if ok else None) for a in lineup}
                race = dict(seed=seed, episode_id=str(seed), map_id='fixture', valid_laps=int(ok),
                            lineup_id=json_digest(lineup), at_least_one_finished=ok, mean_valid_lap_time_s=2.1)
                if policy == 'old':
                    race['agents'] = agents
                else:
                    cars.extend(dict(car, agent_id=a, episode_id=str(seed)) for a, car in agents.items())
                races.append(race)
            if cars:
                meta.update(episodes=races, agent_results=cars[::-1], lineup=lineup, lineup_id=json_digest(lineup),
                            summary=dict(episodes=2))
            else:
                meta.update(episode_results=races)
            (folder / 'evaluation_report.json').write_text(json.dumps(meta))
    data = analyze([tmp_path], tmp_path / 'offline', reference='old')
    pairs = data['paired']
    assert set(pairs.matched) == {2}
    assert set(pairs[pairs.metric == 'completion'].a_minus_b) == {.5}
    assert set(pairs[pairs.metric == 'lap_time_s'].eligible) == {1}
    assert set(data['agents'].progress) == {.9876543210987654}
    assert set(pairs.scope) == {'race', 'team', 'agent'}
