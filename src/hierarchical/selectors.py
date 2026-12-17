"""Deterministic and stochastic baselines for frozen driving skills."""
from dataclasses import dataclass
from math import ceil

import numpy as np

from hierarchical.composition import (CompositionExecution, coefficient_transform, composition_initialization,
                                      composition_spec, execution_coefficients, validate_execution_coefficients)


COMPOSITION_BASELINES = frozenset({'uniform_all', 'uniform_specialists', 'fixed_composition', 'random_composition'})


@dataclass
class SkillState:
    active: int = -1
    previous: int = -1
    since_change: int = 0
    since_selection: int = 0
    switches: int = 0

    def select(self, skill):
        self.previous = self.active
        if skill != self.active:
            self.switches += int(self.active >= 0)
            self.since_change = 0
        self.active = int(skill)
        self.since_selection = 0

    def advance(self):
        self.since_change += 1
        self.since_selection += 1


class FixedSelector:
    def __init__(self, skill=0):
        self.skill = int(skill)

    def select(self, **context):
        return self.skill


class RandomSelector:
    def __init__(self, n_skills, seed=0):
        self.n_skills = n_skills
        self.rng = np.random.default_rng(seed)

    def select(self, **context):
        return int(self.rng.integers(self.n_skills))


class SequenceSelector:
    """Reproducible switch-pair approaches for offline compatibility studies."""
    def __init__(self, sequence):
        self.sequence = tuple(sequence)
        self.position = 0

    def select(self, **context):
        # Execute the approach once, then retain the final skill for measuring stability.
        skill = self.sequence[min(self.position, len(self.sequence) - 1)]
        self.position += 1
        return skill


class GeometrySelector:
    """Track arc-length annotations; unsupported corners/support/transition use fallback.

    Look ahead along the periodic centerline by anticipation metres. This is a
    rule-based comparison, never an optimal oracle or a learned observation.
    """
    def __init__(self, skills, anticipation=1.0, fallback=0):
        self.ids = {entry['name']: entry['id'] for entry in skills}
        self.anticipation = float(anticipation)
        self.fallback = int(fallback)
        self.last_fallback_reason = None
        if self.anticipation < 0:
            raise ValueError('anticipation must be nonnegative')

    def select(self, *, metadata=None, s=0.0, **context):
        self.last_fallback_reason = None
        if not metadata or metadata.get('schema_version') != '2.0.0' or not metadata.get('measured', {}).get('length_m'):
            self.last_fallback_reason = 'missing_metadata'
            return self.fallback
        length = metadata['measured']['length_m']
        query = (s + self.anticipation) % length
        matches = []
        for maneuver in metadata.get('maneuvers', []):
            start, end = maneuver['s_start_m'], maneuver['s_end_m']
            inside = (query >= start or query < end) if maneuver['wraps_seam'] else start <= query < end
            if inside:
                matches.append(maneuver)
        if len(matches) != 1:
            self.last_fallback_reason = 'ambiguous_annotation' if matches else 'no_matching_maneuver'
        else:
            maneuver = matches[0]
            family = maneuver['type']
            role = maneuver.get('requested', {}).get('composition_role')
            if role != 'primary':
                self.last_fallback_reason = 'transition_region' if role in {'transition', 'distributed_gap'} else 'supporting_maneuver'
            elif family not in self.ids:
                self.last_fallback_reason = 'unsupported_geometry_family'
            else:
                return self.ids[family]
        return self.fallback


class PreviewGeometrySelector:
    """Classify the first significant turn or turn pair in a centerline preview."""

    # Starting points measured on the specialist training tracks.
    DEFAULT_THRESHOLDS = {
        'turn_curvature_inv_m': .04,
        'straight_max_heading_rad': .18,
        'turn_min_heading_rad': .25,
        'sweeper_min_length_m': 4.2,
        'sweeper_max_curvature_inv_m': .16,
        'hairpin_min_heading_rad': 1.75,
        'hairpin_min_mean_curvature_inv_m': .15,
        'hairpin_max_mean_curvature_inv_m': .38,
        'hairpin_max_length_m': 13.,
        'opposing_min_peak_curvature_inv_m': .12,
        'opposing_max_gap_m': 2.4,
        'chicane_max_spacing_m': 4.25,
        'chicane_min_curvature_rate_inv_m2': .17,
        's_curve_min_spacing_m': 4.4,
        's_curve_max_curvature_rate_inv_m2': .41,
    }

    def __init__(self, skills, config):
        self.ids = {entry['name']: entry['id'] for entry in skills}
        self.names = {entry['id']: entry['name'] for entry in skills}
        self.distance = config.get('distance_m', 12.)
        self.spacing = config.get('spacing_m', .6)
        self.anticipation = config.get('anticipation_seconds', 0.)
        self.max_anticipation = config.get('max_anticipation_m', 4.)
        self.confirmations = config.get('switch_confirmations', 2)
        if (any(type(value) not in (int, float) or not np.isfinite(value) or value <= 0
                for value in (self.distance, self.spacing)) or self.spacing >= self.distance):
            raise ValueError('Preview geometry requires 0 < spacing_m < distance_m')
        if any(type(value) not in (int, float) or not np.isfinite(value) or value < 0
               for value in (self.anticipation, self.max_anticipation)):
            raise ValueError('Preview geometry anticipation must be finite and nonnegative')
        if type(self.confirmations) is not int or self.confirmations < 1:
            raise ValueError('Preview geometry switch_confirmations must be a positive integer')
        overrides = config.get('thresholds', {})
        if (not isinstance(overrides, dict) or overrides.keys() - self.DEFAULT_THRESHOLDS.keys()
                or any(type(value) not in (int, float) or not np.isfinite(value) or value <= 0
                       for value in overrides.values())):
            raise ValueError('Preview geometry thresholds must use known names and finite positive values')
        self.thresholds = {**self.DEFAULT_THRESHOLDS, **overrides}
        self.active = self.pending = None
        self.pending_count = 0
        self.last_fallback_reason = None
        self.last_diagnostics = None

    def select(self, *, geometry, position, speed):
        reason, features, confidence = None, {}, 0.
        family = 'base'
        if geometry is None:
            reason = 'missing_preview_geometry'
        elif not np.isfinite(position).all() or not np.isfinite(speed):
            reason = 'invalid_vehicle_state'
        else:
            lead = min(self.max_anticipation, max(0., float(speed)) * self.anticipation)
            distance = self.distance + lead
            count = ceil(distance / self.spacing)
            spacing = distance / count
            preview = geometry.preview(position, count, spacing=spacing)
            curvature, width = preview['curvature'], preview['width']
            if not np.isfinite(curvature).all() or not np.isfinite(width).all() or np.any(width <= 0):
                reason = 'invalid_preview'
            else:
                family, confidence, reason, features = self._classify(curvature, spacing)
                features.update(preview_distance_m=distance, sample_spacing_m=spacing,
                                anticipation_m=lead, forward_speed_m_s=float(speed),
                                min_width_m=float(width.min()), mean_width_m=float(width.mean()))
        candidate = self.ids.get(family, self.ids['base'])
        if family not in self.ids:
            reason = 'missing_bank_skill'
        if candidate != self.pending:
            self.pending, self.pending_count = candidate, 0
        self.pending_count += 1
        if self.active is None or not features or self.pending_count >= self.confirmations:
            self.active = candidate
        self.last_fallback_reason = reason
        self.last_diagnostics = {
            'classified_specialist': family, 'selected_specialist': self.names[self.active],
            'confidence': confidence, 'fallback_reason': reason,
            'hysteresis_held': self.active != candidate, 'features': features,
        }
        return self.active

    def _classify(self, curvature, spacing):
        t = self.thresholds
        magnitude = np.abs(curvature)
        curvature_rate = np.abs(np.diff(curvature)) / spacing
        peak = float(magnitude.max())
        absolute_heading = float(magnitude.sum()) * spacing
        signs = np.where(magnitude >= t['turn_curvature_inv_m'], np.sign(curvature), 0)
        boundaries = np.r_[0, np.flatnonzero(np.diff(signs)) + 1, len(curvature)]
        turns = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            if signs[start] == 0:
                continue
            heading = float(magnitude[start:end].sum()) * spacing
            if heading >= t['turn_min_heading_rad']:
                turns.append((int(start), int(end), heading))
        features = {
            'peak_curvature_inv_m': peak,
            'signed_heading_rad': float(curvature.sum()) * spacing,
            'absolute_heading_rad': absolute_heading,
            'sign_reversals': sum(int(signs[a[0]] != signs[b[0]]) for a, b in zip(turns, turns[1:])),
            'max_curvature_rate_inv_m2': float(curvature_rate.max()),
        }
        straight = max(peak / t['turn_curvature_inv_m'], absolute_heading / t['straight_max_heading_rad'])
        if straight <= 1.:
            return 'straight', 1. - .5 * straight, None, features
        if not turns:
            return 'base', 0., 'insufficient_turn_evidence', features

        start, end, heading = turns[0]
        length = (end - start) * spacing
        turn_peak = float(magnitude[start:end].max())
        mean = heading / length
        features.update(first_turn_start_m=(start + 1) * spacing, first_turn_length_m=length,
                        first_turn_heading_rad=heading, first_turn_peak_curvature_inv_m=turn_peak,
                        first_turn_mean_curvature_inv_m=mean)
        hairpin = min(heading / t['hairpin_min_heading_rad'], mean / t['hairpin_min_mean_curvature_inv_m'],
                      t['hairpin_max_length_m'] / length)
        if hairpin >= 1.:
            curvature_margin = t['hairpin_max_mean_curvature_inv_m'] / mean
            if curvature_margin < 1.:
                return 'base', 0., 'hairpin_curvature_out_of_range', features
            return 'hairpin', min(.5 * hairpin, .5 * curvature_margin, 1.), None, features

        if len(turns) > 1 and signs[start] != signs[turns[1][0]]:
            next_start, next_end, next_heading = turns[1]
            gap = (next_start - end) * spacing
            separation = (next_start + next_end - start - end) * spacing / 2
            rate = float(curvature_rate[start:next_end - 1].max())
            pair_peak = min(turn_peak, float(magnitude[next_start:next_end].max()))
            features.update(turn_spacing_m=separation, turn_gap_m=gap, second_turn_heading_rad=next_heading,
                            opposing_curvature_rate_inv_m2=rate, opposing_min_peak_curvature_inv_m=pair_peak)
            if gap <= t['opposing_max_gap_m']:
                evidence = pair_peak / t['opposing_min_peak_curvature_inv_m']
                chicane = min(evidence, t['chicane_max_spacing_m'] / separation,
                              rate / t['chicane_min_curvature_rate_inv_m2'])
                s_curve = min(evidence, separation / t['s_curve_min_spacing_m'],
                              t['s_curve_max_curvature_rate_inv_m2'] / max(rate, 1e-8))
                if chicane >= 1. and s_curve < 1.:
                    return 'chicane', min(.5 * chicane, 1.), None, features
                if s_curve >= 1. and chicane < 1.:
                    return 's_curve', min(.5 * s_curve, 1.), None, features
                return 'base', 0., 'ambiguous_opposing_turns', features

        sweeper = min(length / t['sweeper_min_length_m'], t['sweeper_max_curvature_inv_m'] / turn_peak)
        if sweeper >= 1.:
            return 'sweeper', min(.5 * sweeper, 1.), None, features
        return 'base', 0., 'unclassified_single_turn', features


class CompositionSelector:
    """State-independent execution coefficients, with a private stream for random selection."""

    def __init__(self, config, skills, composition, seed, *, layers=()):
        kind = config['type']
        self.n_skills = len(skills)
        self.spec = composition_spec(composition, layers=layers, n_skills=self.n_skills)
        if self.spec.layerwise and not self.spec.layers:
            raise ValueError('Layer-wise composition requires the frozen bank layer mapping')
        if self.spec.categorical:
            raise ValueError('Composition baselines require a continuous distribution')
        if composition.get('coefficient_bound', 1.) != 1.:
            raise ValueError('Composition coefficient bound must be 1.0')
        self.identity = {'method': kind, 'coefficient_constraint': self.spec.coefficient_constraint}
        self.coefficients = None
        if kind == 'random_composition':
            self.rng = np.random.default_rng(seed)
            self.initialization = composition_initialization(composition, self.spec)
            self.temperature = float(composition.get('temperature', 1.))
            if not np.isfinite(self.temperature) or self.temperature <= 0:
                raise ValueError('Composition temperature must be finite and positive')
            parameters = dict(self.initialization)
            if self.spec.convex and not self.spec.simplex:
                parameters['temperature'] = self.temperature
            self.identity.update(distribution=composition['distribution'], sampling_parameters=parameters)
            return

        names = [entry['name'] for entry in skills]
        if kind == 'fixed_composition':
            configured = config.get('coefficients')

            def named_values(mapping):
                if not isinstance(mapping, dict) or set(mapping) != set(names):
                    raise ValueError('Fixed composition requires one named coefficient for each skill in the bank')
                values = [mapping[name] for name in names]
                if any(type(value) not in (int, float) for value in values):
                    raise ValueError('Fixed composition coefficients must be numbers')
                return values

            # Hydra parses numeric Sequential layer keys as integers in inline maps.
            by_layer = {str(key): value for key, value in configured.items()} if (
                self.spec.layerwise and isinstance(configured, dict)) else {}
            if by_layer and by_layer.keys() == set(self.spec.layers):
                if len(by_layer) != len(configured):
                    raise ValueError('Fixed composition repeats a layer name')
                values = [named_values(by_layer[layer]) for layer in self.spec.layers]
            else:
                values = named_values(configured)
        elif kind == 'uniform_all':
            if not self.spec.convex:
                raise ValueError('Uniform composition over all skills requires convex coefficients')
            values = [1 / self.n_skills] * self.n_skills
        else:
            values = [0.] + [1 / (self.n_skills - 1)] * (self.n_skills - 1)
        coefficients = np.asarray(values, dtype=np.float64)
        if self.spec.layerwise and coefficients.ndim == 1:
            coefficients = np.broadcast_to(coefficients, (*self.spec.layer_shape, self.n_skills))
        validate_execution_coefficients(coefficients, self.spec, self.n_skills)
        self.coefficients = coefficients.astype(np.float32)
        self.identity['coefficients'] = coefficients.tolist()

    def select(self):
        if self.coefficients is not None:
            return CompositionExecution(self.coefficients)
        if self.spec.simplex:
            concentration = np.full(self.n_skills, self.initialization['concentration'])
            coefficients = self.rng.dirichlet(concentration, size=self.spec.layer_shape or None)
            return CompositionExecution(coefficients.astype(np.float32))
        latent = self.rng.normal(self.initialization['latent_mean'], self.initialization['latent_std'],
                                 size=self.spec.action_dim).astype(np.float32)
        return CompositionExecution(execution_coefficients(coefficient_transform(latent, self.spec, self.temperature), self.spec))


def make_selector(config, skills, seed=0, *, composition=None, layers=()):
    kind = config.get('type', 'learned')
    if kind == 'learned':
        return None
    if kind in COMPOSITION_BASELINES:
        if composition is None:
            raise ValueError('Composition baselines require a continuous hierarchical scenario')
        return CompositionSelector(config, skills, composition, seed, layers=layers)
    if composition is not None:
        raise ValueError('Continuous composition requires a learned policy or a composition baseline')
    if kind == 'fixed':
        selector = FixedSelector(config.get('skill', 0))
        if not 0 <= selector.skill < len(skills):
            raise ValueError('Invalid fixed skill')
        return selector
    if kind == 'behavioral':
        from hierarchical.behavioral_selector import BehavioralSelector
        from hierarchical.behavioral import NAMES
        if tuple(entry['name'] for entry in skills) != NAMES:
            raise ValueError('G1 requires the ordered behavioral bank')
        return BehavioralSelector(**config.get('thresholds', {}))
    if kind == 'random':
        return RandomSelector(len(skills), seed)
    if kind == 'sequence':
        sequence = config.get('sequence', [])
        if not sequence or any(type(skill) is not int or not 0 <= skill < len(skills) for skill in sequence):
            raise ValueError('Sequence selector requires a nonempty list of valid skill IDs')
        return SequenceSelector(sequence)
    if kind == 'geometry':
        fallback = config.get('fallback', 0)
        if type(fallback) is not int or not 0 <= fallback < len(skills):
            raise ValueError('Invalid geometry fallback skill')
        return GeometrySelector(skills, config.get('anticipation', 1.0), fallback)
    if kind == 'preview_geometry':
        return PreviewGeometrySelector(skills, config.get('preview_geometry', {}))
    raise ValueError(f'Unknown hierarchical selector: {kind}')


class SkillExecutor:
    """One instance per environment; bank may be shared by many executors."""
    def __init__(self, bank, interval=5):
        if type(interval) is not int or interval < 1:
            raise ValueError('selection interval must be a positive LL decision count')
        self.bank, self.interval = bank, interval
        self.reset()

    def reset(self):
        self.state = SkillState()
        self.last_action = np.zeros(self.bank.action_dim, dtype=np.float32)

    def action(self, observation, skill=None):
        import torch
        if skill is not None:
            if isinstance(skill, bool) or not isinstance(skill, (int, np.integer)) or not 0 <= skill < len(self.bank.actors):
                raise ValueError('Unknown skill ID')
            self.state.select(skill)
        if self.state.active < 0:
            raise RuntimeError('Select a skill before driving')
        self.last_action = self.bank(np.asarray(observation)[None],
            torch.tensor([self.state.active], dtype=torch.long))[0].cpu().numpy()
        self.state.advance()
        return self.last_action.copy()


class CompositionExecutor:
    """Per-environment macro state; the shared bank remains immutable."""
    def __init__(self, bank, interval=5, *, spec):
        if type(interval) is not int or interval < 1:
            raise ValueError('selection interval must be a positive LL decision count')
        self.bank, self.interval = bank, interval
        self.spec = spec
        self.reset()

    def reset(self):
        self.state = SkillState()
        self.coefficients = np.zeros((*self.spec.layer_shape, len(self.bank.manifest)), dtype=np.float32)
        self.last_action = np.zeros(self.bank.action_dim, dtype=np.float32)
        self.forward_passes = self.clipped_decisions = 0
        self.action_excess = 0.

    def action(self, observation, *, collect_influence=False):
        if self.state.active < 0:
            raise RuntimeError('Select composition before driving')
        obs = np.asarray(observation)[None]
        if self.spec.backend == 'action_mixture':
            if collect_influence:
                raise ValueError('Layer influence sampling requires the shared_residual backend')
            action, passes, clipped, excess = self.bank.compose_actions(
                obs, self.coefficients[None], constraint=self.spec.coefficient_constraint)
            self.forward_passes += passes
            self.clipped_decisions += clipped
            self.action_excess += excess
        else:
            result = self.bank(obs, self.coefficients[None, ..., 1:], collect_influence=collect_influence)
            action, self.last_influence = result if collect_influence else (result, None)
        self.last_action = action[0].cpu().numpy()
        self.state.advance()
        return self.last_action.copy()


def geometry_annotation(metadata, s, skill_name=None):
    """Diagnostic labels only; shared by offline trajectory reports."""
    if not metadata:
        return {'geometry': 'unknown', 'maneuver_id': 'unknown', 'composition_role': 'unknown'}
    length = metadata['measured']['length_m']
    s %= length
    relevant = [m for m in metadata.get('maneuvers', []) if m['type'] == skill_name
                and m.get('requested', {}).get('composition_role') == 'primary']
    entry_distance = min(((m['s_start_m'] - s) % length for m in relevant), default=None)
    for m in metadata.get('maneuvers', []):
        inside = ((s >= m['s_start_m'] or s < m['s_end_m']) if m['wraps_seam']
                  else m['s_start_m'] <= s < m['s_end_m'])
        if inside:
            return {'geometry': m['type'], 'maneuver_id': m['id'],
                'composition_role': m.get('requested', {}).get('composition_role', 'unknown'),
                'distance_since_entry_m': (s - m['s_start_m']) % length,
                'selection_distance_to_skill_entry_m': entry_distance}
    return {'geometry': 'unknown', 'maneuver_id': 'unknown', 'composition_role': 'unknown'}
