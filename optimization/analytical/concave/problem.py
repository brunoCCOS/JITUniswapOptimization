"""Normalized problem of Setting/Remark 1 (arrays follow the trade direction)."""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class JITProblem:
    """rho prices inventory; theta prices capital, including idle tokens.

    capacity = kappa_i P_i, c_scale = sqrt(entry_price_i)/P_i,
    dx is net input, alpha is fees/net input, budget = B/p_x.
    Code range 0 is paper range m; crossed ranges have code index < r.
    """
    alpha: float
    psi: float
    capacity: np.ndarray
    rho: np.ndarray
    theta: np.ndarray
    R: np.ndarray
    c_scale: np.ndarray
    dx: float
    budget: float
    cost_weights: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        for name in ('capacity', 'rho', 'theta', 'R', 'c_scale'):
            a = np.array(getattr(self, name), dtype=float, copy=True)
            if a.ndim != 1 or not len(a) or not np.all(np.isfinite(a)) or np.any(a <= 0):
                raise ValueError(f'{name} must be a finite positive vector')
            a.flags.writeable = False
            object.__setattr__(self, name, a)
        if any(len(getattr(self, n)) != self.size for n in ('rho', 'theta', 'R', 'c_scale')):
            raise ValueError('Range parameter lengths differ')
        if not all(np.isfinite(v) for v in (self.alpha, self.psi, self.dx, self.budget)):
            raise ValueError('Nonfinite scalar problem parameter')
        if self.alpha <= 0 or not 0 < self.psi < 1 or self.dx < 0 or self.budget < 0:
            raise ValueError('Require alpha > 0, 0 < psi < 1, dx >= 0, budget >= 0')
        if np.any(self.theta < self.rho * (1 - 1e-12)):
            raise ValueError('Capital weights theta must be at least rho')
        weights = self.theta * self.capacity
        weights.flags.writeable = False
        object.__setattr__(self, 'cost_weights', weights)

    @property
    def size(self):
        return len(self.capacity)

    def cost(self, x):
        """Setting: sum theta_i kappa_i P_i x_i, in input-token value units."""
        return float(np.dot(self.cost_weights[:len(x)], x))

    def reachable(self, r):
        """Lemma 5: positive remaining flow and sufficient capital to stop in r."""
        return (self.dx > self.capacity[:r].sum()
                and self.theta[r] * max(self.dx - self.capacity[:r+1].sum(), 0)
                <= self.budget)


def as_problem(model):
    """Read the former dictionary API; omitted theta denotes the tick-start case."""
    if isinstance(model, JITProblem):
        return model
    capacity = np.asarray(model['om'], float)
    return JITProblem(
        alpha=model['a'], psi=model['psi'], capacity=capacity,
        rho=model['rho'], theta=model.get('theta', model['rho']), R=model['R'],
        c_scale=(np.asarray(model['sig']) - 1) / capacity,
        dx=model['dx'], budget=model['b'],
    )
