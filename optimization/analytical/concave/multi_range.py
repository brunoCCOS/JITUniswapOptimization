"""Algorithms 1/2 of the psi<1 proof, with Remark 1's full-position budget.

Paper indices decrease along the trade; code indices increase from 0.
Utility uses rho (Lemma 2), capital uses theta (Theorem 2). The scalar scans
are numerical candidate searches, not a global certificate.
"""
from optimization.utility import (
    check_search_deadline, record_model_candidate, count_search_evaluation,
    set_search_space, resolve_search_units,
)
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, chain

import numpy as np
from scipy.optimize import brentq, differential_evolution

from .problem import JITProblem, as_problem
from .single_range import SingleRangeSolver


def s(x, psi):
    """Setting: concave fee share."""
    xp = np.power(x, psi)
    return xp / (1 + xp)


def Gamma(x, psi):
    """Lemma 4: derivative of (1+x)s(x)."""
    share = s(x, psi)
    return share + psi * share * (1 - share) * (1 + x) / x


def u(x, a, psi, R, c):
    """Lemma 1; combine inventory terms to avoid cancellation."""
    return a*s(x, psi) + (x/(1+x))*((1-R) + R*c/(1+x+c))


def from_ticks(t, P, py_over_px, dx, alpha, psi, budget, *, q=None):
    """Setting/Remark 1: keep the real ticks; pass an interior q separately.

    t and P are in increasing-price order; output follows the trade direction.
    q defaults to the last tick. dx is net input; budget is B/p_x.
    """
    t, P = np.asarray(t, float), np.asarray(P, float)
    if (t.ndim != 1 or P.ndim != 1 or len(t) != len(P)+1 or not len(P)
            or not np.all(np.isfinite(t)) or np.any(t <= 0) or np.any(np.diff(t) <= 0)):
        raise ValueError('Require N+1 positive increasing tick prices and N liquidities')
    q = t[-1] if q is None else float(q)
    if not t[-2] < q <= t[-1] or not np.isfinite(py_over_px) or py_over_px <= 0:
        raise ValueError('Require t[-2] < q <= t[-1] and positive market price ratio')
    lower, upper = np.sqrt(t[:-1]), np.sqrt(t[1:])
    entry = upper.copy()
    entry[-1] = np.sqrt(q)
    kappa = (entry-lower)/(lower*entry)
    rho = lower*entry*py_over_px
    idle = (upper-entry)/(upper*entry)
    return JITProblem(alpha, psi, (kappa*P)[::-1], rho[::-1],
                      (rho+idle/kappa)[::-1], (entry**2*py_over_px)[::-1],
                      (entry/P)[::-1], float(dx), float(budget))


def example(N=6, psi=.5, a=.003, spacing=60, p=.998, dxfrac=.6, b=1.):
    """Equal passive capacities, initially at a tick."""
    t = 1.0001 ** (np.arange(-N, 1, dtype=float)*spacing)
    P = 1 / ((np.sqrt(t[1:])-np.sqrt(t[:-1])) / np.sqrt(t[:-1]*t[1:]))
    return from_ticks(t, P, p, N-1+dxfrac, a, psi, b)


def value(x, model):
    """Lemma 2: (V, terminal code index, flow reaching that terminal range)."""
    p = as_problem(model)
    z, total = p.dx, 0.
    for r, capacity in enumerate(p.capacity):
        absorbed = capacity*(1+x[r])
        if z <= absorbed + 16*np.finfo(float).eps*max(z, absorbed):
            score = total + z*u(x[r], p.alpha, p.psi, p.R[r], p.c_scale[r]*z)
            count_search_evaluation()
            return score, r, z
        total += capacity*(p.alpha*(1+x[r])*s(x[r], p.psi) + (1-p.rho[r])*x[r])
        z -= absorbed
    raise ValueError('Trade not absorbed by the supplied ranges')


def Gamma_inv(target, psi, branch):
    """Lemma 4: invert Gamma on (0,1] or [1,infinity)."""
    minimum = (1+psi)/2
    if target < minimum-1e-12:
        return np.nan
    if target <= minimum:
        return 1.
    f = lambda logx: Gamma(np.exp(logx), psi)-target
    if branch == '-':
        if f(-690.) < 0:
            # Lemma 4 still gives a positive inverse, but it can lie below
            # the former bracket (or below binary64's positive domain).
            logtarget = np.log(target)
            def log_residual(t):
                soft = np.logaddexp(0., psi*t)
                log_share = psi*t-soft
                log_marginal_share = (np.log(psi)+(psi-1)*t
                                      + np.logaddexp(0., t)-2*soft)
                return np.logaddexp(log_share, log_marginal_share)-logtarget
            lo = -1380.
            while log_residual(lo) < 0:
                lo *= 2
            logx = brentq(log_residual, lo, -690., xtol=1e-13)
            with np.errstate(under='ignore'):
                return np.exp(logx)  # rounds to zero only if unrepresentable
        return np.exp(brentq(f, -690., 0., xtol=1e-13))
    if target >= 1:
        return np.inf
    hi = 1.
    while hi < 690 and f(hi) < 0:
        hi = min(690., 2*hi)
    return np.exp(brentq(f, 0., hi, xtol=1e-13)) if f(hi) >= 0 else np.inf


def _terminal_derivative(x, c, R, alpha, psi):
    """Lemma 1: u'(x); at zero use the right limit, not a finite epsilon."""
    if np.isscalar(x) and x == 0:
        return np.inf if alpha > 0 else 1-R/(1+c)
    with np.errstate(divide='ignore'):
        fees = alpha*psi*x**(psi-1)/(1+x**psi)**2 if alpha > 0 else 0.
        return fees + 1/(1+x)**2 - R*(1+c)/(1+x+c)**2


def _terminal_nubar(x, z, p, r):
    """Result 3 remains finite at x=0: nubar(0,z)=0."""
    c = p.c_scale[r]*z
    return p.alpha*s(x, p.psi) + x/(1+x)*(1-p.R[r]*((1+x)/(1+x+c))**2)


def terminal_parts(x, z, model, r):
    """Lemma 1 and Result 3: u, du/dx, nubar = d(zu)/dz."""
    p = as_problem(model)
    c, R = p.c_scale[r]*z, p.R[r]
    du = _terminal_derivative(x, c, R, p.alpha, p.psi)
    nubar = _terminal_nubar(x, z, p, r)
    return u(x, p.alpha, p.psi, R, c), du, nubar


@lru_cache(maxsize=128)
def _terminal_grid(loglo, loghi):
    """Reuse identical brackets; no interpolation or change to the search grid."""
    grid = np.unique(np.r_[np.linspace(loglo, loghi, 100),
                            np.linspace(max(loglo, min(-32., loghi-40)), loghi, 150)])
    xs = np.exp(grid)
    grid.flags.writeable = xs.flags.writeable = False
    return grid, xs


def terminal(z, lam, model, r):
    """Algorithm 2 Inner: solve z*u'(x)=lambda*theta_r*capacity_r.

    Compare stationary points and endpoints of the redundant capital box
    x <= budget/cost_weight_r. A feasible positive crossed allocation lies
    strictly below that upper endpoint. Derivative roots replace the noisy
    minimize_scalar call that previously caused feasible candidates to be lost.
    """
    check_search_deadline()
    p = as_problem(model)
    xmin = max(z/p.capacity[r]-1, 0.)
    xmax = max(xmin, p.budget/p.cost_weights[r])
    if xmax == 0:
        return 0., 0.
    loghi = np.log(xmax)
    loglo = np.log(xmin) if xmin > 0 else min(-690., loghi-40)
    grid, grid_x = _terminal_grid(loglo, loghi)
    c = p.c_scale[r]*z
    capital_price = lam*p.cost_weights[r]
    def derivative(logx):
        return z*_terminal_derivative(np.exp(logx), c, p.R[r], p.alpha, p.psi)-capital_price
    derivatives = z*_terminal_derivative(grid_x, c, p.R[r], p.alpha, p.psi)-capital_price
    xs = [xmin, xmax]
    crossings = np.signbit(derivatives[:-1]) != np.signbit(derivatives[1:])
    # Same candidate intervals, in the same order; skip the Python loop over
    # intervals that provably contain no sampled zero or sign change.
    for k in np.flatnonzero((derivatives[:-1] == 0) | crossings):
        left, right, dl = grid[k], grid[k+1], derivatives[k]
        if dl == 0:
            xs.append(np.exp(left))
        if crossings[k]:
            xs.append(np.exp(brentq(derivative, left, right, xtol=1e-13)))
    objective = lambda x: z*u(x, p.alpha, p.psi, p.R[r], p.c_scale[r]*z)-lam*p.cost_weights[r]*x
    x = max(xs, key=objective)
    mu = (max(0., lam*p.theta[r]-z*terminal_parts(x, z, p, r)[1]/p.capacity[r])
          if xmin > 0 and x == xmin else 0.)
    return x, mu


@dataclass
class InnerState:
    x: np.ndarray
    z: float
    mu: float
    nubar: float


def inner(w, lam, model, r, up):
    """Theorem 2(c), then terminal condition 2(b) and Result 3."""
    check_search_deadline()
    p = as_problem(model)
    targets = (w-1+p.rho[:r]+lam*p.theta[:r])/p.alpha
    if np.any(targets < (1+p.psi)/2-1e-12):
        return None  # Lemma 4: no inverse exists, on either branch
    if any(targets[k] >= 1 and targets[k] > (1+p.psi)/2 for k in up):
        return None  # the upper branch has image [(1+psi)/2, 1)
    crossed = np.array([Gamma_inv(t, p.psi, '+' if k in up else '-') for k, t in enumerate(targets)])
    if not np.all(np.isfinite(crossed)):
        return None
    z = p.dx-np.dot(p.capacity[:r], 1+crossed)
    if z <= 0:
        return None
    xr, mu = terminal(z, lam, p, r)
    return InnerState(np.r_[crossed, xr], z, mu, _terminal_nubar(xr, z, p, r))


def _budget_states(w, model, r, up):
    """Algorithm 2 Budget: roots and their already computed Inner states."""
    check_search_deadline()
    p = as_problem(model)
    floor = max(0., np.max((1-w+p.alpha*(1+p.psi)/2-p.rho[:r])/p.theta[:r])) if r else 0.
    @lru_cache(maxsize=None)
    def evaluate(lam):
        check_search_deadline()
        return inner(w, lam, p, r, up)
    def residual(lam):
        state = evaluate(lam)
        return np.nan if state is None else p.cost(state.x)/p.budget-1
    roots = []
    g0 = residual(0.) if floor == 0 else np.nan
    if np.isfinite(g0) and g0 <= 0:
        roots.append(0.)
    grid = floor + np.r_[0., np.geomspace(1e-10, 10., 48 if up else 36)]
    values = [residual(lam) for lam in grid]
    for left, right, gl, gr in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if not np.isfinite(gl) or not np.isfinite(gr):
            continue
        if gl == 0:
            roots.append(left)
        if np.signbit(gl) != np.signbit(gr):
            root = brentq(residual, left, right, xtol=1e-16, rtol=1e-13)
            if abs(residual(root)) <= 1e-8:  # discard terminal-branch jumps
                roots.append(root)
    return [(lam, evaluate(lam)) for lam in sorted(set(roots))]


def budget_roots(w, model, r, up):
    """Algorithm 2 Budget: capital complementarity, using theta throughout."""
    return [lam for lam, _ in _budget_states(w, model, r, up)]


def candidates_at(w, model, r, up):
    """Section 4.3: assumed w minus obtained (nubar-mu), for each budget root."""
    candidates = []
    for lam, state in _budget_states(w, model, r, up):
        if state is not None:
            candidates.append((w-state.nubar+state.mu, lam, state))
    return candidates


def _candidate(x, p, r, up=(), lam=0., mu=0., nubar=0.):
    """One feasibility gate; repair only roundoff in the last budget coordinate."""
    check_search_deadline()
    x = np.array(x, copy=True)
    cost = p.cost(x)
    if cost > p.budget:
        if cost-p.budget > 1e-9*p.budget:
            return None
        x[r] = max(0., (p.budget-p.cost(x[:r]))/p.cost_weights[r])
    v, actual_r, z = value(x, p)
    if actual_r != r or np.any(x < 0):
        return None
    at_tick = abs(z-p.capacity[r]*(1+x[r])) <= 1e-9*max(z, p.capacity[r])
    if len(up) == 2 and not at_tick:
        return None
    if at_tick and lam is not None and mu > nubar+lam*p.theta[r]+1e-9:
        return None  # Theorem 2(b), bound at an exact final tick
    candidate = dict(V=float(v), x=x, r=r, up=up, lam=lam, mu=mu, nubar=nubar,
                z=z, cost=p.cost(x))
    record_model_candidate(candidate)
    return candidate


def solve_given_r(model, r, up=()):
    """Algorithm 1: fixed terminal/upper branches, budget roots, then fixed points."""
    p = as_problem(model)
    @lru_cache(maxsize=512)
    def evaluate(w):
        check_search_deadline()
        return candidates_at(w, p, r, up)
    grid = np.unique(np.r_[-np.geomspace(max(.05, p.R.max()), 1e-7, 50), 0.,
                          np.geomspace(1e-7, max(.05, p.alpha+1), 50),
                          np.linspace(-4*p.alpha, 4*p.alpha, 49)])
    samples = [evaluate(w) for w in grid]
    for _ in range(3):
        add = [w for k in range(len(grid)-1) if len(samples[k]) != len(samples[k+1])
               for w in np.linspace(grid[k], grid[k+1], 12)[1:-1]]
        if not add:
            break
        new = [evaluate(w) for w in add]
        order = np.argsort(np.r_[grid, add])
        grid = np.r_[grid, add][order]
        samples = [(samples+new)[i] for i in order]
    roots = [w for w, cs in zip(grid, samples) for d, _, _ in cs if abs(d) < 1e-12]
    for k in range(len(grid)-1):
        if len(samples[k]) != len(samples[k+1]):
            continue
        for j in range(len(samples[k])):
            if samples[k][j][0]*samples[k+1][j][0] < 0:
                def residual(w):
                    cs = evaluate(w)
                    return cs[j][0] if j < len(cs) else np.nan
                try:
                    roots.append(brentq(residual, grid[k], grid[k+1], xtol=1e-14))
                except ValueError:  # branch disappears inside this bracket
                    continue
    best = None
    for w in roots:
        for residual, lam, state in evaluate(w):
            if abs(residual) > 1e-9:
                continue
            x = np.r_[state.x, np.zeros(p.size-r-1)]
            candidate = _candidate(x, p, r, up, lam, state.mu, state.nubar)
            if candidate is not None and (best is None or candidate['V'] > best['V']):
                best = candidate
    return best


def solve_jit(model, verbose=False):
    """Algorithm 1: reachable terminals and branches of Theorem 2(d)."""
    p = as_problem(model)
    # Structural configurations: one terminal and up to two upper branches.
    space_size = p.size + p.size * (p.size - 1) // 2 + p.size * (p.size - 1) * (p.size - 2) // 6
    set_search_space(space_size, "terminal_upper_branch_configurations")
    zeros = np.zeros(p.size)
    _, r0, _ = value(zeros, p)  # verifies passive coverage
    best = _candidate(zeros, p, r0)
    if p.budget == 0 or p.dx == 0:
        resolve_search_units(space_size)
        return best
    if p.reachable(0):
        lo, hi = max(0., p.dx/p.capacity[0]-1), p.budget/p.cost_weights[0]
        c = p.c_scale[0]*p.dx
        optimum = SingleRangeSolver._concave_optimal_x(c, p.R[0], p.alpha, p.psi, hi)
        x = zeros.copy()
        x[0] = max((lo, hi, max(lo, optimum)), key=lambda v: u(v, p.alpha, p.psi, p.R[0], c))
        _, du, nubar = terminal_parts(x[0], p.dx, p, 0)
        lam = max(0., p.dx*du/p.cost_weights[0]) if x[0] == hi else 0.
        mu = max(0., lam*p.theta[0]-p.dx*du/p.capacity[0]) if lo > 0 and x[0] == lo else 0.
        candidate = _candidate(x, p, 0, lam=lam, mu=mu, nubar=nubar)
        if candidate is not None and candidate['V'] > best['V']:
            best = candidate
    resolve_search_units()  # terminal zero, solved or excluded by reachability
    for r in range(1, p.size):
        check_search_deadline()
        if not p.reachable(r):
            resolve_search_units(1 + r + r * (r - 1) // 2)
            continue
        branches = chain([()], ((k,) for k in range(r)), combinations(range(r), 2))
        for up in branches:
            check_search_deadline()
            candidate = solve_given_r(p, r, up)
            resolve_search_units()
            if candidate is not None and candidate['V'] > best['V']:
                best = candidate
                if verbose:
                    print(f'terminal={r}, upper={up}, V={best["V"]:.9g}')
    return best


def kkt_residuals(solution, model):
    """Theorem 2(b): diagnostic residuals, separate from global optimality."""
    p = as_problem(model)
    r, x = solution['r'], solution['x']
    lam, mu = solution['lam'], solution['mu']
    _, _, z = value(x, p)
    _, du, nubar = terminal_parts(x[r], z, p, r)
    stop = z-p.capacity[r]*(1+x[r])
    return dict(
        budget=p.cost(x)-p.budget,
        budget_complementarity=lam*(p.cost(x)-p.budget),
        stop=stop, stop_complementarity=mu*stop,
        crossed_stationarity=(p.alpha*Gamma(x[:r], p.psi)+1-p.rho[:r]
                              -nubar-lam*p.theta[:r]+mu),
        terminal_stationarity=z*du-p.capacity[r]*(lam*p.theta[r]-mu),
        exact_tick_bound=mu-nubar-lam*p.theta[r],
    )


def solve_global(model, seeds=3):
    """Independent numerical benchmark with unused capital as a slack weight."""
    p = as_problem(model)
    if p.budget == 0 or p.dx == 0:
        return np.zeros(p.size), 0.
    def allocation(y):
        weights = np.exp(y-y.max())
        return weights[:p.size]/weights.sum()*p.budget/p.cost_weights
    def objective(y):
        return -value(allocation(y), p)[0]
    results = [differential_evolution(objective, [(-25, 5)]*(p.size+1), seed=seed,
               tol=1e-10, maxiter=1500, polish=True) for seed in range(seeds)]
    best = min(results, key=lambda result: result.fun)
    return allocation(best.x), -best.fun
