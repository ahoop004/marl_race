"""Action distributions and coefficient transforms for hierarchical composition.

Gaussian PPO actions are latent vectors and use joint latent Normal likelihoods
and entropy. Logistic-normal uses the last skill as the reference logit
within each coefficient vector.
"""
import math
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical, Dirichlet, Distribution, Independent, Normal, TransformedDistribution
from torch.distributions.transforms import ReshapeTransform

from agents.common.networks import build_head, model_spec


_LOG_STD_MIN, _LOG_STD_MAX = -5., 2.
DEFAULT_DURATIONS = (1, 5, 10, 20, 40)


@dataclass(frozen=True)
class CompositionSpec:
    action_dim: int
    sampled_action: str
    coefficient_constraint: str
    backend: str
    entropy_convention: str
    likelihood: str
    entropy: str
    initial: float = 0.
    std: float | None = None
    granularity: str = 'global'
    layers: tuple[str, ...] = ()
    durations: tuple[int, ...] = ()

    @property
    def composition_dim(self):
        return self.action_dim - bool(self.durations)

    @property
    def duration_layout(self):
        if self.durations:
            return {'mode': 'learned', 'choices_ll_decisions': list(self.durations),
                    'layout': ['gaussian_latents', 'categorical_duration_index'],
                    'composition_dim': self.composition_dim, 'action_dim': self.action_dim,
                    'likelihood': self.likelihood, 'entropy_convention': self.entropy_convention}

    @property
    def contract(self):
        contract = {key: getattr(self, key) for key in (
            'sampled_action', 'coefficient_constraint', 'backend', 'entropy_convention')}
        if self.layerwise and self.simplex:
            contract['likelihood'] = self.likelihood
        return contract

    @property
    def categorical(self):
        return self.sampled_action == 'categorical'

    @property
    def simplex(self):
        return self.sampled_action == 'simplex'

    @property
    def convex(self):
        return self.coefficient_constraint == 'convex'

    @property
    def layerwise(self):
        return self.granularity == 'layerwise'

    @property
    def layer_shape(self):
        return (len(self.layers),) if self.layerwise else ()

    @property
    def layout(self):
        if not self.layers:
            raise ValueError('Layer-wise composition requires the frozen bank layer mapping')
        n_layers = len(self.layers)
        width = self.action_dim // n_layers
        action_key = 'sampled_action_shape' if self.simplex else 'latent_shape'
        execution_width = width if self.simplex else width + 1
        return {'granularity': self.granularity, 'adapted_layers': list(self.layers),
                action_key: [n_layers, width], 'execution_shape': [n_layers, execution_width],
                'order': 'layer_then_manifest',
                'observation_history': 'flattened_execution_coefficients',
                'dominant_routing': 'argmax_mean_absolute_coefficient_across_layers'}


def _gaussian(constraint, mean, std):
    return CompositionSpec(5, 'gaussian_latent', constraint, 'shared_residual', 'latent_gaussian',
                           'composition_joint_latent_gaussian', 'latent_gaussian_v1', mean, std)


_DISTRIBUTIONS = {
    'categorical': CompositionSpec(1, 'categorical', 'hard_selection', 'categorical_bank',
                                   'categorical_exact', 'categorical_skill_v1', 'categorical_exact_v1'),
    'dirichlet': CompositionSpec(6, 'simplex', 'convex', 'shared_residual', 'dirichlet_differential',
                                 'composition_joint_dirichlet', 'dirichlet_differential_v1', .3),
    'logistic_normal': _gaussian('convex', 0., 1.),
    'positive_gaussian': _gaussian('independent_positive', -1., .5),
    'signed_gaussian': _gaussian('signed', 0., .5),
}


def composition_spec(config, *, layers=(), n_skills=None):
    kind = config.get('distribution', 'categorical')
    if not isinstance(kind, str) or kind not in _DISTRIBUTIONS:
        raise ValueError(f'Unknown hierarchical action distribution: {kind!r}')
    spec = _DISTRIBUTIONS[kind]
    if not spec.categorical and config.get('backend') == 'action_mixture':
        spec = replace(spec, backend='action_mixture')
        if config.get('influence_every', 0) != 0:
            raise ValueError('Layer influence sampling requires the shared_residual backend')
    granularity = config.get('granularity', 'global')
    if granularity == 'layerwise':
        if spec.backend != 'shared_residual':
            raise ValueError('Layer-wise composition requires a continuous distribution and shared_residual')
        layers = tuple(layers)
        if layers and (n_skills is None or n_skills < 2):
            raise ValueError('Layer-wise composition requires a base and at least one specialist')
        # Configuration validation can select the mode before the task opens the bank.
        action_dim = len(layers) * (n_skills if spec.simplex else n_skills - 1) if layers else 0
        spec = replace(spec, action_dim=action_dim, granularity=granularity, layers=layers)
        if spec.simplex:
            spec = replace(spec, likelihood='composition_joint_layerwise_dirichlet',
                           entropy_convention='layerwise_dirichlet_differential_sum',
                           entropy='layerwise_dirichlet_differential_sum_v1')
    elif granularity != 'global':
        raise ValueError(f'Unknown composition granularity: {granularity!r}')
    if any(config.get(key) not in (None, value) for key, value in spec.contract.items()):
        raise ValueError('Composition distribution, action, constraint, entropy and backend contract disagree')
    return spec


def hierarchical_action_spec(config, *, layers=(), n_skills=None):
    spec = composition_spec(config.get('composition', {}), layers=layers, n_skills=n_skills)
    mode = config.get('duration_mode', 'fixed')
    if mode not in ('fixed', 'learned'):
        raise ValueError('Hierarchical duration_mode must be fixed or learned')
    choices = config.get('duration_choices', DEFAULT_DURATIONS)
    if (not isinstance(choices, (list, tuple)) or not choices
            or any(type(value) is not int or value < 1 for value in choices)
            or len(set(choices)) != len(choices)):
        raise ValueError('Duration choices must be an ordered sequence of unique positive integers')
    if mode == 'fixed':
        return spec
    if spec.sampled_action != 'gaussian_latent' or spec.layerwise or spec.backend != 'shared_residual':
        raise ValueError('Learned duration requires global Gaussian composition on shared_residual')
    if config.get('selector', {}).get('type', 'learned') != 'learned':
        raise ValueError('Learned duration requires a learned selector')
    return replace(spec, action_dim=spec.action_dim + 1, durations=tuple(choices),
                   sampled_action='gaussian_latent_and_duration_index',
                   likelihood='composition_joint_gaussian_categorical',
                   entropy='latent_gaussian_plus_categorical_v1',
                   entropy_convention='latent_gaussian_plus_categorical')


def valid_duration_index(index, n_choices):
    integral = index.trunc() if isinstance(index, torch.Tensor) else np.trunc(index)
    return (index >= 0) & (index < n_choices) & (index == integral)


def coefficient_transform(action, spec, temperature=1.):
    """Transform sampled actions on the action's current backend."""
    if spec.durations:
        action = action[..., :spec.composition_dim]
    if spec.layerwise:
        action = action.reshape(*action.shape[:-1], len(spec.layers), spec.action_dim // len(spec.layers))
    if spec.simplex:
        return action
    tensor = isinstance(action, torch.Tensor)
    if spec.convex:
        zero = torch.zeros_like(action[..., :1]) if tensor else np.zeros_like(action[..., :1])
        if tensor:
            logits = torch.cat((action, zero), dim=-1)
            centered = logits - logits.amax(dim=-1, keepdim=True)
            return torch.softmax(centered / max(temperature, torch.finfo(logits.dtype).tiny), dim=-1)
        logits = np.concatenate((action, zero), axis=-1).astype(np.float64)
        weights = np.exp((logits - logits.max(axis=-1, keepdims=True)) / temperature)
        return (weights / weights.sum(axis=-1, keepdims=True)).astype(np.float32)
    residual = torch.tanh(action) if tensor else np.tanh(action)
    if spec.coefficient_constraint == 'independent_positive':
        residual = (residual + 1.) / 2.
    return residual


class CompositionDirichlet(Dirichlet):
    @property
    def mode(self):
        # A representative action in the interior also has a finite likelihood
        # for the sparse concentrations used at initialization.
        return self.mean

    deterministic_sample = mode


class LayerwiseCompositionDirichlet(TransformedDistribution):
    """Independent Dirichlet simplexes exposed as a single flat PPO event."""
    def __init__(self, concentration, *, n_layers, validate_args=None):
        layers = concentration.unflatten(-1, (n_layers, concentration.shape[-1] // n_layers))
        base = Independent(CompositionDirichlet(layers, validate_args=validate_args), 1)
        super().__init__(base, ReshapeTransform(layers.shape[-2:], concentration.shape[-1:]),
                         validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        instance = self._get_checked_instance(type(self), _instance)
        return super().expand(batch_shape, _instance=instance)

    @property
    def mean(self):
        return self.base_dist.mean.flatten(-2)

    mode = deterministic_sample = mean

    def entropy(self):
        # Flattening preserves the entropy of the independent simplexes.
        return self.base_dist.entropy()


class GaussianCategorical(Distribution):
    """A flat event containing latent Gaussian values and an exact categorical ID."""
    arg_constraints = {}

    def __init__(self, loc, scale, duration_logits):
        self.composition = Independent(Normal(loc, scale), 1)
        self.duration = Categorical(logits=duration_logits)
        if self.composition.batch_shape != self.duration.batch_shape:
            raise ValueError('Composition and duration batch shapes must match')
        super().__init__(self.composition.batch_shape, torch.Size((loc.shape[-1] + 1,)))

    @property
    def mode(self):
        return torch.cat((self.composition.mean, self.duration.mode.unsqueeze(-1)), dim=-1)

    deterministic_sample = mode

    def sample(self, sample_shape=torch.Size()):
        return torch.cat((self.composition.sample(sample_shape),
                          self.duration.sample(sample_shape).unsqueeze(-1)), dim=-1)

    def log_prob(self, action):
        if not action.ndim or action.shape[-1:] != self.event_shape or not action.dtype.is_floating_point:
            raise ValueError('Invalid mixed composition action shape')
        latent, index = action[..., :-1], action[..., -1]
        if not (valid_duration_index(index, self.duration.logits.shape[-1]) & latent.isfinite().all(-1)).all():
            raise ValueError('Invalid Gaussian latent values or categorical duration index')
        return self.composition.log_prob(latent) + self.duration.log_prob(index.long())

    def entropy(self):
        return self.composition.entropy() + self.duration.entropy()


@dataclass(frozen=True)
class CompositionExecution:
    """Evaluation-only execution coefficients, distinct from PPO actions."""
    coefficients: object
    duration_index: int | None = None
    joint_entropy: float | None = None


def execution_coefficients(coefficients, spec):
    """Include the base slot in each vector sent to the task."""
    if spec.convex:
        return coefficients
    return np.concatenate((np.zeros_like(coefficients[..., :1]), coefficients), axis=-1)


def validate_execution_coefficients(action, spec, n_skills):
    if action.shape != (*spec.layer_shape, n_skills) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
        raise ValueError('Invalid evaluation composition coefficients')
    if spec.convex:
        if np.any(action < 0) or not np.isclose(action.sum(axis=-1), 1., atol=1e-5).all():
            raise ValueError('Convex evaluation coefficients must lie on the simplex')
    elif np.any(action[..., 0] != 0) or (spec.coefficient_constraint == 'independent_positive' and np.any(action < 0)):
        raise ValueError('Invalid independent residual coefficients')


def composition_initialization(config, spec):
    initial, std = spec.initial, spec.std
    if spec.simplex:
        initial = float(config.get('initial_concentration', initial))
        if not math.isfinite(initial) or not 1e-4 < initial < 100.:
            raise ValueError('Initial concentration must lie in (1e-4, 100)')
        return {'concentration': initial}
    mean = float(initial if config.get('initial_mean') is None else config['initial_mean'])
    std = float(std if config.get('initial_std') is None else config['initial_std'])
    if (not math.isfinite(mean) or not math.isfinite(std)
            or not math.exp(_LOG_STD_MIN) <= std <= math.exp(_LOG_STD_MAX)):
        raise ValueError('Invalid initial Gaussian parameters')
    return {'latent_mean': mean, 'latent_std': std}


def validate_inference(kind, strategy, samples, top_k, temperature):
    if strategy not in ('representative', 'stochastic', 'monte_carlo'):
        raise ValueError('Unknown composition inference strategy')
    if type(samples) is not int or samples < 1:
        raise ValueError('Monte Carlo sample count must be a positive integer')
    if top_k is not None and (type(top_k) is not int or top_k not in (1, 2)):
        raise ValueError('Sparse inference supports top one or two')
    if temperature is not None:
        if kind != 'logistic_normal':
            raise ValueError('Temperature applies only to logistic-normal composition')
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('Inference temperature must be finite and positive')


def inference_settings(config):
    settings = {
        'strategy': config.get('inference_strategy', 'representative'),
        'samples': config.get('inference_samples', 32),
        'top_k': config.get('inference_top_k'),
        'temperature': config.get('inference_temperature'),
    }
    validate_inference(config['distribution'], **settings)
    return settings


class CompositionActor(nn.Module):
    LOG_STD_MIN = _LOG_STD_MIN
    LOG_STD_MAX = _LOG_STD_MAX

    def __init__(self, obs_dim, n_skills, network, config, *, layers=(), spec=None):
        super().__init__()
        self.kind = config['distribution']
        self.spec = spec if spec is not None else composition_spec(config, layers=layers, n_skills=n_skills)
        if self.spec.layerwise:
            if not self.spec.layers:
                raise ValueError('Layer-wise composition requires the frozen bank layer mapping')
        elif n_skills != 6:
            raise ValueError('Composition requires the base and five specialists')
        if self.spec.categorical:
            raise ValueError('Composition requires a continuous distribution')
        if config.get('coefficient_bound', 1.) != 1.:
            raise ValueError('Composition coefficient bound must be 1.0')
        self.temperature = float(config.get('temperature', 1.))
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError('Composition temperature must be finite and positive')
        self.action_dim = self.spec.action_dim
        self.net = build_head(obs_dim, self.spec.composition_dim + len(self.spec.durations), model_spec(network, 'actor'))
        # Zero the final weights so the requested distribution holds for every
        # observation at initialization, independent of preceding activations.
        output = [module for module in self.net.modules() if isinstance(module, nn.Linear)][-1]
        nn.init.zeros_(output.weight)
        self.initialization = composition_initialization(config, self.spec)
        if self.spec.simplex:
            bias = math.log(math.expm1(self.initialization['concentration'] - 1e-4))
        else:
            bias = self.initialization['latent_mean']
            self.log_std = nn.Parameter(torch.full((self.spec.composition_dim,), math.log(self.initialization['latent_std'])))
        nn.init.constant_(output.bias[:self.spec.composition_dim], bias)
        if self.spec.durations:
            nn.init.zeros_(output.bias[self.spec.composition_dim:])

    def forward(self, observation):
        values = self.net(observation)
        if self.spec.simplex:
            return (F.softplus(values).clamp(max=100.) + 1e-4,)
        mean = values[..., :self.spec.composition_dim]
        scale = self.log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX).exp().expand_as(mean)
        if self.spec.durations:
            return mean, scale, values[..., self.spec.composition_dim:]
        return mean, scale

    def distribution(self, *parameters):
        if self.spec.durations:
            return GaussianCategorical(*parameters)
        if self.spec.simplex:
            if self.spec.layerwise:
                return LayerwiseCompositionDirichlet(parameters[0], n_layers=len(self.spec.layers))
            return CompositionDirichlet(parameters[0])
        return Independent(Normal(*parameters), 1)

    def entropy_from_parameters(self, *parameters):
        return self.distribution(*parameters).entropy()

    def representative(self, *parameters):
        if self.spec.durations:
            return self.distribution(*parameters).mode
        if self.spec.simplex:
            concentration = coefficient_transform(parameters[0], self.spec)
            return (concentration / concentration.sum(-1, keepdim=True)).reshape_as(parameters[0])
        return parameters[0]

    def coefficients(self, action, *, temperature=None):
        if not self.valid_action(action):
            raise ValueError('Invalid composition action')
        if temperature is not None and self.kind != 'logistic_normal':
            raise ValueError('Temperature applies only to logistic-normal composition')
        temp = self.temperature if temperature is None else float(temperature)
        if not math.isfinite(temp) or temp <= 0:
            raise ValueError('Inference temperature must be finite and positive')
        return coefficient_transform(action, self.spec, temp)

    def valid_action(self, action):
        if action.ndim == 0 or action.shape[-1] != self.action_dim:
            raise ValueError('Invalid composition action shape')
        valid = action.isfinite().all()
        if self.spec.durations:
            valid &= valid_duration_index(action[..., -1], len(self.spec.durations)).all()
        if self.spec.simplex:
            total = coefficient_transform(action, self.spec).sum(-1)
            valid &= (action >= 0).all() & torch.isclose(
                total, torch.ones_like(total), atol=1e-5, rtol=1e-5).all()
            if self.spec.layerwise:
                valid &= (action <= 1).all()
        return valid

    @torch.no_grad()
    def get_action(self, observation, deterministic=False, *, return_raw=False):
        parameters = self(observation)
        dist = self.distribution(*parameters)
        action = self.representative(*parameters) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        if not torch.isfinite(log_prob).all():
            raise ValueError('Nonfinite composition log probability')
        result = (action, log_prob)
        return (*result, action.clone()) if return_raw else result

    @torch.no_grad()
    def inference_coefficients(self, observation, **kwargs):
        return self.inference_action(observation, **kwargs)[0]

    @torch.no_grad()
    def inference_action(self, observation, *, strategy='representative', samples=32,
                         temperature=None, top_k=None):
        validate_inference(self.kind, strategy, samples, top_k, temperature)
        parameters = self(observation)
        monte_carlo = strategy == 'monte_carlo'
        dist = self.distribution(*parameters) if strategy != 'representative' or self.spec.durations else None
        duration, entropy = None, None
        if strategy == 'representative':
            action = dist.mode if self.spec.durations else self.representative(*parameters)
        elif monte_carlo and self.spec.durations:
            # Only composition is sampled for MC. Each row uses the categorical mode.
            latent = dist.composition.sample((samples,))
            index = dist.duration.mode.expand(latent.shape[:-1])
            action = torch.cat((latent, index.unsqueeze(-1)), dim=-1)
        else:
            action = dist.sample((samples,) if monte_carlo else ())
        if self.spec.durations:
            duration = dist.duration.mode if monte_carlo else action[..., -1].long()
            entropy = dist.entropy()
        coefficients = self.coefficients(action, temperature=temperature)
        if monte_carlo:
            coefficients = coefficients.mean(0)
        if top_k is not None:
            convex = self.spec.convex
            scores = coefficients if convex else coefficients.abs()
            indices = scores.topk(min(top_k, scores.shape[-1]), dim=-1).indices
            sparse = torch.zeros_like(coefficients).scatter(-1, indices, coefficients.gather(-1, indices))
            coefficients = sparse / sparse.sum(-1, keepdim=True) if convex else sparse
        return coefficients, duration, entropy
