"""
Rule-based model update policies.

Each policy decides whether an available candidate version should replace the
deployed one and returns (update, reason). Errors are forecast errors measured
on the same data for both versions (e.g. MAE), so lower is better.
"""
import random
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Optional


@dataclass
class UpdateState:
    now: datetime
    last_update: datetime
    current_error: Optional[float] = None
    candidate_error: Optional[float] = None
    cpu_percent: Optional[float] = None
    memory_percent: Optional[float] = None


@dataclass
class PolicyConfig:
    interval: timedelta = timedelta(hours=1)
    min_improvement: float = 0.02
    max_cpu_percent: float = 70.0
    max_memory_percent: float = 80.0
    window_start: time = time(1, 0)
    window_end: time = time(5, 0)
    random_probability: float = 0.5


def always(state, cfg, rng):
    return True, 'new version available'


def never(state, cfg, rng):
    return False, 'updates disabled'


def random_update(state, cfg, rng):
    return rng.random() < cfg.random_probability, f'random draw with p={cfg.random_probability}'


def periodic(state, cfg, rng):
    elapsed = state.now - state.last_update
    return elapsed >= cfg.interval, f'{elapsed} since last update, interval {cfg.interval}'


def accuracy_threshold(state, cfg, rng):
    if state.current_error is None or state.candidate_error is None:
        return False, 'error of current or candidate version unknown'
    if state.current_error <= 0:
        return False, 'current version has no error to improve'
    gain = (state.current_error - state.candidate_error) / state.current_error
    return gain >= cfg.min_improvement, f'improvement {gain:.1%}, required {cfg.min_improvement:.1%}'


def load_aware(state, cfg, rng):
    if state.cpu_percent is None or state.memory_percent is None:
        return False, 'node load unknown'
    ok = state.cpu_percent < cfg.max_cpu_percent and state.memory_percent < cfg.max_memory_percent
    return ok, (f'cpu {state.cpu_percent:.0f}% (limit {cfg.max_cpu_percent:.0f}%), '
                f'memory {state.memory_percent:.0f}% (limit {cfg.max_memory_percent:.0f}%)')


def combined(state, cfg, rng):
    better, why_better = accuracy_threshold(state, cfg, rng)
    idle, why_idle = load_aware(state, cfg, rng)
    return better and idle, f'{why_better}; {why_idle}'


def maintenance_window(state, cfg, rng):
    t, start, end = state.now.time(), cfg.window_start, cfg.window_end
    inside = start <= t < end if start <= end else t >= start or t < end
    return inside, f'{t:%H:%M} {"inside" if inside else "outside"} window {start:%H:%M}-{end:%H:%M}'


POLICIES = {
    'always': always,
    'never': never,
    'random': random_update,
    'periodic': periodic,
    'accuracy_threshold': accuracy_threshold,
    'load_aware': load_aware,
    'combined': combined,
    'maintenance_window': maintenance_window,
}


def should_update(policy, state, cfg=None, rng=None):
    """Apply a policy by name; pass a seeded random.Random for repeatable runs."""
    return POLICIES[policy](state, cfg or PolicyConfig(), rng or random)
