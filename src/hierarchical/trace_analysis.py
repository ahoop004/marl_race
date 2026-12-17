"""Reduce a single episode at a time. Exposures are descriptive, not replicates."""
from collections import Counter
from itertools import groupby

import numpy as np

from marl_race.analysis.statistics import ACTIVE_THRESHOLD
from hierarchical.traversal import signed_delta


def ratio(a, b):
    return float(a/b) if b else None


def reduce_trace(tables, identity, steps, decisions, names, layers, track):
    """Emit visit and episode tables, retaining spatial arrays only for plotting."""
    if not steps:
        return
    pre = [row.get('pre_action', {}) for row in steps]
    s = np.array([r.get('s_m', step.get('s')) for r, step in zip(pre, steps)], float)
    features = [track.lookup(x) if track and np.isfinite(x) else p for x, p in zip(s, pre)]
    labels = np.array([r.get('feature', 'unknown') for r in features])
    xy = np.array([[p.get('x_m', row.get('x')), p.get('y_m', row.get('y'))]
                   for row,p in zip(steps, pre)], float)
    time = np.array([p.get('timestamp_s', row.get('timestamp')) for row,p in zip(steps, pre)], float)
    speed = np.array([p.get('speed_m_s', row.get('speed')) for row,p in zip(steps, pre)], float)
    distance = np.array([row.get('progress_m', row.get('distance_m', 0) -
                          row.get('before_forward_centerline_progress_m', 0)) for row in steps])
    lateral = np.abs(np.array([row.get('lateral_error', row.get('end_lateral_m')) for row in steps], float))
    collision = np.array([bool(row.get('collision')) for row in steps])
    arc = s.copy()
    if track:
        arc[1:] = s[0] + np.cumsum(signed_delta(s[1:], s[:-1], track.length))
    contact_xy = np.array([[r.get('end_x_m', r.get('x', x)), r.get('end_y_m', r.get('y', y))]
                           for r,(x,y) in zip(steps, xy)])
    data = dict(xy=xy, contact_xy=contact_xy, arc=arc, feature=labels, collision=collision, speed=speed, time_s=time)
    routed = bool(names and ('skill' in steps[0] or 'dominant_option' in steps[0]))
    composition = bool(decisions and 'coefficients' in decisions[0])
    if routed:
        choice = np.array([r.get('skill', r.get('dominant_option')) for r in steps])
        switches = np.r_[False, np.diff(choice) != 0]
        data.update(choice=choice, switch=switches)
        if decisions:
            lookup = {d['hl_decision_index']: i for i,d in enumerate(decisions)}
            macro = np.array([lookup[row['hl_decision_index']] for row in steps])
            first = np.r_[True, np.diff(macro) != 0]
            durations = np.array([d['duration_ll_decisions'] for d in decisions])
            if not np.array_equal(np.bincount(macro), durations):
                raise ValueError(f"Inconsistent executed durations in {identity['episode']}")
            data['k'] = durations[macro]
            counts = Counter()
            for i in np.flatnonzero(first):
                d = decisions[macro[i]]
                requested = d.get('requested_duration_ll_decisions', identity.get('interval'))
                counts[labels[i],requested,durations[macro[i]]] += 1
                if track and requested is not None:
                    choices = d.get('duration_probabilities') or []
                    entropy = d.get('duration_policy_entropy')
                    tables['macro_context'].append(dict(identity, feature=labels[i],
                        requested=requested, executed=durations[macro[i]], speed_m_s=speed[i],
                        segment_rms_curvature=features[i].get('severity'),
                        to_next_entry_m=features[i].get('to_next_entry_m'),
                        early=durations[macro[i]] < requested, routing_entropy=d.get('routing_policy_entropy'),
                        duration_entropy=entropy, normalized_entropy=(
                            np.clip(entropy/np.log(len(choices)),0.,1.) if entropy is not None and len(choices)>1 else None)))
            for (feature,requested,k),n in counts.items():
                tables['durations'].append(dict(identity, feature=feature, requested=requested, executed=k, decisions=n))
            p = np.bincount(choice[first], minlength=len(names))/len(decisions)
            p = p[p > 0]
            tables['switching'].append(dict(identity, decisions=len(decisions), steps=len(steps),
                switches=switches.sum(), frequency=ratio(switches.sum(), len(decisions)-1),
                forward_m=distance.sum(), per_100m=ratio(100*switches.sum(), distance.sum()),
                selection_entropy_nats=-np.dot(p, np.log(p)), interpretation='dominant' if composition else 'selected'))
        else:
            first = None  # Legacy categorical rows lack macro boundaries.
        if composition:
            c = np.asarray([d['coefficients'] for d in decisions], float)
            if c.ndim == 2:
                c = c[:, None, :]
            if c.shape[1:] != (len(layers) or 1, len(names)):
                raise ValueError('Coefficient layout differs from bank')
            active = np.abs(c) > ACTIVE_THRESHOLD
            data['coefficients'] = c[macro]
            for j, layer in enumerate(layers or ['global']):
                a = active[:, j].astype(int)
                for (u,v), n in np.ndenumerate(a.T @ a):
                    tables['coactivation'].append(dict(identity, layer=layer, adapter=names[u],
                        partner=names[v], count=n, decisions=len(c)))
            used = active[macro].any(axis=1)
        else:
            used = choice[:, None] == np.arange(len(names))
        for i in np.flatnonzero(collision & ~np.r_[False,collision[:-1]]):
            tables['collision_routing'].append(dict(identity, step=i, feature=labels[i], adapter=names[choice[i]],
                switch_in_previous_20_steps=bool(switches[max(0,i-19):i+1].any()),
                coefficients=data['coefficients'][i].tolist() if composition else None))
        for feature in [*np.unique(labels), 'all']:
            mask = labels == feature if feature != 'all' else np.ones(len(labels), bool)
            for j, name in enumerate(names):
                on = mask & used[:, j]
                tables['utilization'].append(dict(identity, feature=feature, adapter=name,
                    decisions=(first & mask).sum() if first is not None else None,
                    active_decisions=(first & on).sum() if first is not None else None,
                    steps=mask.sum(), active_steps=on.sum(), forward_m=distance[mask].sum(),
                    active_m=distance[on].sum(), collisions=collision[mask].sum(),
                    active_collisions=collision[on].sum(), switches_before_contact=(switches & collision & mask).sum()))
                if composition:
                    for k, layer in enumerate(layers or ['global']):
                        v = c[macro[mask], k, j]
                        tables['coefficients'].append(dict(identity, feature=feature, adapter=name,
                            layer=layer, steps=len(v), coefficient_sum=v.sum(), absolute_sum=abs(v).sum()))
    # Each contiguous visit is separate, including a later lap of the same segment.
    ids = [f.get('segment_id') for f in features]
    for visit, (segment, indices) in enumerate(groupby(range(len(ids)), ids.__getitem__)):
        indices = list(indices)
        i, end = indices[0], indices[-1]+1
        part = slice(i,end)
        entered = bool(i and segment and arc[i] > arc[i-1] and 'since_entry_m' in features[i])
        exited = bool(end < len(steps) and segment and arc[end] > arc[end-1])
        context = dict(identity, visit=visit, segment=segment, feature=labels[i],
                       severity=features[i].get('severity'), steps=end-i, forward_m=distance[part].sum())
        if entered and identity.get('mode') != 'segment':
            tables['race_maneuvers'].append(dict(context, exited=exited, collision=bool(collision[part].any()),
                traversal_time_s=time[end]-time[i] if exited else None))
        tables['visits'].append(dict(context, mean_speed_m_s=speed[part].mean(),
            entry_speed_m_s=speed[i] if entered else None, exit_speed_m_s=speed[end] if exited else None,
            mean_abs_lateral_m=lateral[part].mean(), collisions=collision[part].sum()))
        if not routed or not segment:
            continue
        for j,name in enumerate(names):
            selected = used[part, j]
            activation = lead = delay = lead_time = delay_time = None
            censored = sustained = None
            if selected.any():
                start = i + int(np.argmax(selected))
                activation = start
                while activation and used[activation-1, j]:
                    activation -= 1
                censored = activation == 0 or not entered
                sustained = (True if start>activation else
                             bool(used[start+1,j]) if start+1 < len(steps) else None)
                if not censored:
                    boundary = arc[i] - features[i]['since_entry_m']
                    fraction = np.clip((boundary-arc[i-1])/(arc[i]-arc[i-1]), 0, 1)
                    entry = time[i-1] + fraction*(time[i]-time[i-1])
                    lead, delay = max(0., boundary-arc[activation]), max(0., arc[activation]-boundary)
                    lead_time, delay_time = max(0., entry-time[activation]), max(0., time[activation]-entry)
            tables['anticipation'].append(dict(context, adapter=name, active_steps=selected.sum(),
                active_fraction=selected.mean(), left_censored=censored, sustained=sustained,
                lead_m=lead, lead_s=lead_time, delay_m=delay, delay_s=delay_time,
                within_switches=switches[i+1:end].sum(), complete_visit=entered and exited))
    return data
