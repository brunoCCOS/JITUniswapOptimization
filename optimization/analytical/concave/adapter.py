"""Convert native full-tick positions to the canonical model of Remark 1."""
from optimization.utility import check_search_deadline, set_search_geometry
from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from uniswap_utils.position import Position
from .multi_range import solve_jit
from .problem import JITProblem


@dataclass(frozen=True)
class AtomicRange:
    lower_tick: int
    upper_tick: int
    passive: float
    capacity: float
    rho: float
    theta: float
    R: float
    c_scale: float
    regularized: bool


def build_problem(optimizer, start_tick, ts, direction_up, init_sqrt, canon_sqrt,
                  px, py, F, budget):
    """Setting: geometry uses the traversed slice, capital uses the full ticks."""
    check_search_deadline()
    state = optimizer.swap.state
    if not state.passive_dict:
        raise ValueError('No initialized liquidity coverage')
    edge = max(state.passive_dict) if direction_up else min(state.passive_dict)
    step = ts if direction_up else -ts
    rows, remaining = [], float(optimizer.swap.amount_in)/F
    tick = start_tick
    while tick <= edge if direction_up else tick >= edge:
        check_search_deadline()
        upper_tick = tick+ts
        lower, upper = sorted((Decimal(canon_sqrt(tick)), Decimal(canon_sqrt(upper_tick))))
        entry = min(upper, init_sqrt)
        passive = float(state.passive_dict.get(tick, 0))
        if passive < 0:
            raise ValueError('Negative passive liquidity')
        regularized = passive == 0
        passive = optimizer.eta if regularized else passive
        kappa = float((entry-lower)/(entry*lower))
        if kappa <= 0:
            raise ValueError('Nonpositive effective range width')
        # epsilon/px/kappa equals rho+omega, including the idle token on either
        # swap direction. Position keeps the actual native tick boundaries.
        epsilon = float(Position(1, tick, upper_tick).value(
            state.price_sqrt, Decimal(str(optimizer.price0)), Decimal(str(optimizer.price1)),
            state.dec0, state.dec1))
        rows.append(AtomicRange(
            tick, upper_tick, passive, kappa*passive, float(lower*entry)*py/px,
            epsilon/(px*kappa), float(entry**2)*py/px, float(entry)/passive, regularized))
        remaining -= kappa*passive
        if remaining <= 0:
            break
        tick += step
    if remaining > 0 or not rows:
        raise ValueError('Concave: insufficient initialized liquidity coverage')
    vector = lambda name: np.array([getattr(row, name) for row in rows])
    problem = JITProblem(
        alpha=F-1, psi=optimizer.psi, capacity=vector('capacity'), rho=vector('rho'),
        theta=vector('theta'), R=vector('R'), c_scale=vector('c_scale'),
        dx=float(optimizer.swap.amount_in)/F, budget=budget/px)
    return problem, rows


def solve_multirange(optimizer, start_tick, ts, direction_up, init_sqrt, canon_sqrt,
                     px, py, F, budget):
    problem, rows = build_problem(optimizer, start_tick, ts, direction_up, init_sqrt,
                                  canon_sqrt, px, py, F, budget)
    set_search_geometry(rows, px)
    solution = solve_jit(problem)
    state = optimizer.swap.state
    scale = Decimal(10)**(Decimal(state.dec0+state.dec1)/2)
    positions = []
    if solution['V'] > 0:
        for row, x in zip(rows, solution['x']):
            liquidity = float(row.passive*x)
            if Decimal(str(liquidity))*scale >= 1:
                positions.append(dict(lower_tick=row.lower_tick, upper_tick=row.upper_tick,
                                      liquidity=liquidity))
    actual = sum(float(Position(p['liquidity'], p['lower_tick'], p['upper_tick']).value(
        state.price_sqrt, Decimal(str(optimizer.price0)), Decimal(str(optimizer.price1)),
        state.dec0, state.dec1)) for p in positions)
    exceeded = actual > budget*(1+1e-9)
    optimizer.last_run = dict(
        selection_model='KH_concave_multi_range', psi=optimizer.psi,
        analytical_selection_utility_usd=float(solution['V']*px),
        analytical_score_status='numerical_candidates_not_certified', candidate_pairs=0,
        terminal_range=int(solution['r']), model_budget_used_usd=float(solution['cost']*px),
        budget_model='full_position_theta', regularized_ranges=sum(r.regularized for r in rows),
        eta=optimizer.eta, real_budget_used_usd=actual, real_budget_exceeded=exceeded)
    if exceeded:
        raise RuntimeError('Concave: returned full-position cost exceeds the capital budget')
    return positions
