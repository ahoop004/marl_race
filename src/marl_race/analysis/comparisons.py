"""Offline comparisons. Match whole races before reducing within maps and training seeds."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import t


def options(parser):
    choose = parser.add_mutually_exclusive_group()
    choose.add_argument('--pair', nargs=2, action='append', dest='pairs')
    choose.add_argument('--reference')
    choose.add_argument('--group', nargs='+')
    parser.add_argument('--confidence', type=float, default=.95)
    parser.add_argument('--bootstrap', type=int, default=0, metavar='RESAMPLES')
    parser.add_argument('--bonferroni', action='store_true')
    parser.add_argument('--tables', action='store_true')
    parser.add_argument('--latex', action='store_true')


def paired(frame, metrics, *, pairs=None, group=None, reference=None, confidence=.95,
           bootstrap=0, bonferroni=False, strata=('split', 'mode')):
    if not 0 < confidence < 1 or bootstrap < 0:
        raise ValueError('Expected confidence in (0,1) and a nonnegative resample count')
    policies = sorted(frame.policy.unique())
    if group:
        pairs = list(combinations(dict.fromkeys(group), 2))
        if not pairs:
            raise ValueError('A comparison group requires at least two policies')
    if reference:
        pairs = [(p, reference) for p in policies if p != reference]
    if not pairs:
        return pd.DataFrame()
    for a, b in pairs:
        if a == b or {a, b} - set(policies):
            raise ValueError(f'Expected two distinct known policies, got {a}, {b}')
    rng = np.random.default_rng(42)
    alpha = (1 - confidence) / (len(pairs) if bonferroni else 1)
    rows = []
    index = ['training_seed', 'map', 'seed', 'match']
    for keys, block in frame.groupby(list(strata), dropna=False):
        identity = dict(zip(strata, keys))
        cols = metrics[identity['mode']]
        counts = block.policy.value_counts()
        subset = block.dropna(subset=['match', 'seed'])
        selected = {p for pair in pairs for p in pair}
        races = {p: data.set_index(index, verify_integrity=True)[cols].astype(float)
                 for p, data in subset[subset.policy.isin(selected)].groupby('policy')}
        empty = subset.iloc[:0].set_index(index)[cols].astype(float)
        for a, b in pairs:
            if a not in counts and b not in counts:
                continue
            x, y = races.get(a, empty), races.get(b, empty)
            common = x.index.intersection(y.index)
            diff = x.loc[common] - y.loc[common]
            by_seed = common.get_level_values('training_seed').nunique() > 1
            for metric in cols:
                eligible = diff[metric].dropna()
                # Each observation is one race, including when a team shares it.
                maps = eligible.groupby(level=['training_seed', 'map'], dropna=False).mean()
                seeds = maps.groupby(level=0, dropna=False).mean()
                sample = (seeds if by_seed else maps).to_numpy()
                n = len(sample)
                mean = sample.mean() if n else None
                low = high = None
                if n > 1:
                    if bootstrap:
                        draws = rng.choice(sample, (bootstrap, n)).mean(axis=1)
                        low, high = np.quantile(draws, [alpha/2, 1-alpha/2])
                    else:
                        error = t.ppf(1-alpha/2, n-1) * sample.std(ddof=1) / np.sqrt(n)
                        low, high = mean-error, mean+error
                rows.append(dict(**identity, a=a, b=b, metric=metric, trials_a=counts.get(a, 0), trials_b=counts.get(b, 0),
                    matched=len(common), eligible=len(eligible), maps=maps.index.get_level_values('map').nunique(),
                    training_seeds=seeds.index.nunique(), units=n, a_minus_b=mean, confidence=1-alpha,
                    lower=low, upper=high))
    return pd.DataFrame(rows)
