import pytest
from test_unified_v2 import plan, bank  # noqa: F401
from unified_v2 import heldout as h, baselines
from unified_v2.plan import scenario
from unified_v2.state import digest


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
    h.compare(frame, tmp_path)
    assert len(pd.read_csv(tmp_path / 'paired.csv')) == 3 * 15
    frame.loc[0, 'initial'] = 'different'
    with pytest.raises(ValueError, match='Unmatched'):
        h.compare(frame, tmp_path)
