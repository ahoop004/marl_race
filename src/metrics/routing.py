"""Diagnostic facts only. Merge additive counters before deriving any rates."""
from math import log, sqrt

import numpy as np

from marl_race.analysis.statistics import ACTIVE_THRESHOLD


def position(snapshot, aid):
    return snapshot.infos[aid].get('centerline', {}).get('s')


def feature_at(track, s):
    return track.features(s) if track and s is not None else ('unknown',)


def pre_action(env, aid, track, s, elapsed, progress):
    state = env.get_agent_state(aid)
    annotation = track.lookup(s) if track and s is not None else {'feature': 'unknown'}
    return dict(**annotation, s_m=s, timestamp_s=elapsed, forward_progress_m=progress,
                x_m=float(state.pose[0]), y_m=float(state.pose[1]),
                speed_m_s=float(np.linalg.norm(state.velocity)))


def step_outcome(result, aid, length):
    infos = [step.facts.info[aid] for step in result.substeps]
    distance = sum(max(0., info.get('centerline', {}).get('progress_delta', 0.)) for info in infos) * length
    return distance, any(info.get('collision', False) for info in infos)


def execution(before, result, aid, index, progress, collision):
    decision = result.decisions[aid]
    after = result.substeps[-1].facts.agent_states[aid]
    speed = float(np.linalg.norm(after.velocity))
    # Physical actions are steering and speed references, not accelerations.
    return dict(pre_action=before, ll_decision_index=index,
                end_x_m=float(after.pose[0]), end_y_m=float(after.pose[1]),
                end_lateral_m=decision.info.get('centerline', {}).get('d'),
                steering=float(decision.action_physical[0]), speed_command=float(decision.action_physical[1]),
                mean_acceleration_m_s2=(speed-before['speed_m_s']) / result.elapsed_seconds,
                reward=float(decision.individual_reward), progress_m=progress,
                collision=bool(collision), terminated=bool(decision.terminated), truncated=bool(decision.truncated))


def count_step(counts, feature, progress, collision):
    counts['ll'] += 1
    counts['progress'] += progress
    if feature is None:
        return
    for label in (feature,) if isinstance(feature, str) else feature:
        counts['steps', label] += 1
        counts['progress', label] += progress
        counts['collisions', label] += int(collision)


def count_macro(counts, skill, previous, requested, k, progress, exposure, coefficients, change, entropy):
    counts['hl'] += 1
    counts['early'] += k < requested
    counts['requested'] += requested
    counts['requested', requested] += 1
    counts['executed', k] += 1
    counts['transitions'] += previous >= 0
    counts['switches'] += previous >= 0 and previous != skill
    counts['choices', skill] += 1
    counts['steps', skill] += k
    counts['distance', skill] += progress
    if entropy is not None:
        counts['entropy'] += entropy
        counts['entropy_samples'] += 1
    if coefficients is not None:
        c = np.asarray(coefficients, dtype=float)
        counts['sum'] += c
        counts['square'] += c*c
        counts['abs'] += abs(c)
        active = abs(c) > ACTIVE_THRESHOLD
        counts['active'] += active
        counts['active_steps'] += active * k
        counts['active_distance'] += active * progress
        if c.ndim == 2:
            counts['dominance'] += np.arange(c.shape[-1]) == abs(c).argmax(axis=-1, keepdims=True)
        if change is not None:
            counts['change'] += change
    # K is conditioned on entry state. Execution and coefficient exposure
    # follow the actual pre-action feature on every step of the macro.
    if not exposure:
        return
    start = next(iter(exposure))
    counts['starts', start] += 1
    counts['duration', start] += k
    for feature, steps in exposure.items():
        counts['use', feature, skill] += steps
        if coefficients is not None:
            counts['active', feature] += np.atleast_2d(active).any(axis=0) * steps
            counts['sum', feature] += c * steps
            counts['abs', feature] += abs(c) * steps


def summarize(counts, manifest=(), layers=(), *, groups=None, dominant=False):
    def enabled(group):
        return groups is None or group in groups

    hl, ll, transitions, distance = (counts[key] for key in ('hl', 'll', 'transitions', 'progress'))
    result = dict(ll_decisions=ll, forward_progress_m=distance)
    composition = 'sum' in counts
    dominant = dominant or composition
    if hl:
        result['hl_decisions'] = hl
        if enabled('duration'):
            result.update(early_macro_fraction=counts['early']/hl, mean_requested_k=counts['requested']/hl,
                          mean_executed_k=ll/hl)
            if distance:
                result.update(decisions_per_km=1000*hl/distance, decisions_per_100m=100*hl/distance)
            for key, value in counts.items():
                if isinstance(key, tuple) and key[0] in ('requested', 'executed'):
                    result[f'{key[0]}_k/{key[1]}'] = value
        if enabled('switches'):
            result.update(switches=counts['switches'], switch_frequency=counts['switches']/max(1, transitions))
            if distance:
                result['switches_per_100m'] = 100*counts['switches']/distance
        choice = 'dominant' if dominant else 'selection'
        if enabled('routing_entropy'):
            if counts['entropy_samples']:
                result['policy_entropy'] = counts['entropy']/counts['entropy_samples']
            fractions = [counts['choices', i]/hl for i in range(len(manifest))]
            result[choice + '_entropy'] = -sum(p*log(p) for p in fractions if p)
        if enabled('specialists'):
            for i, entry in enumerate(manifest):
                prefix = f"{choice}/{entry['name']}/"
                result[prefix+'count'] = counts['choices', i]
                result[prefix+'fraction'] = counts['choices', i]/hl
                result[prefix+'execution_fraction'] = counts['steps', i]/ll
                if distance:
                    result[prefix+'distance_fraction'] = counts['distance', i]/distance
        if composition and enabled('composition'):
            for j, layer in enumerate(layers or (None,)):
                prefix = f'layer/{layer}/' if layers else ''
                if transitions:
                    result[prefix+'mean_l1_change'] = float(np.atleast_1d(counts['change'])[j])/transitions
                for i, entry in enumerate(manifest):
                    name = prefix + 'coefficient/' + entry['name'] + '/'
                    mean, square, absolute = (float(np.atleast_2d(counts[key])[j,i])/hl
                                              for key in ('sum', 'square', 'abs'))
                    result[name+'mean'] = mean
                    result[name+'std'] = sqrt(max(0., square-mean**2))
                    result[name+'mean_abs'] = absolute
                    result[name+'active_fraction'] = float(np.atleast_2d(counts['active'])[j, i])/hl
                    result[name+'active_step_fraction'] = float(np.atleast_2d(counts['active_steps'])[j, i])/ll
                    if distance:
                        result[name+'active_distance_fraction'] = float(np.atleast_2d(counts['active_distance'])[j, i])/distance
                    if layers:
                        result[name+'dominant_fraction'] = float(counts['dominance'][j,i])/hl
    if not enabled('geometry'):
        return result
    for feature in sorted(key[1] for key in counts if isinstance(key, tuple)
                          and key[0] == 'steps' and isinstance(key[1], str)):
        steps = counts['steps', feature]
        prefix = 'feature/' + feature + '/'
        result[prefix+'steps'] = steps
        result[prefix+'exposure_fraction'] = steps/max(1, ll)
        result[prefix+'collisions'] = counts['collisions', feature]
        result[prefix+'progress_m'] = counts['progress', feature]
        if enabled('duration') and counts['starts', feature]:
            result[prefix+'mean_k'] = counts['duration', feature]/counts['starts', feature]
        if not steps:
            continue
        for i, entry in enumerate(manifest):
            name = prefix + entry['name'] + '/'
            if enabled('specialists'):
                result[name+('dominant_fraction' if dominant else 'execution_fraction')] = counts['use', feature, i]/steps
            if composition and enabled('composition'):
                result[name+'active_fraction'] = float(counts['active', feature][i])/steps
                for key, label in (('sum', 'mean'), ('abs', 'mean_abs')):
                    values = np.atleast_2d(counts[key, feature])[:, i]
                    result[name+label] = float(values.mean())/steps
                    for layer, value in zip(layers, values):
                        result[f'{name}layer/{layer}/{label}'] = float(value)/steps
    return result
