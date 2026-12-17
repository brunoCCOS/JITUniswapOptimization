"""Regressions for Remark 1, Lemma 2 and Theorem 2 of the multi-range proof.

Run: python3 -m unittest discover -s tests -v
"""
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optimization.analytical.concave.adapter import build_problem, solve_multirange
from optimization.analytical.concave.multi_range import (
    Gamma, Gamma_inv, example, from_ticks, inner, kkt_residuals,
    solve_global, solve_jit, terminal, terminal_parts, value,
)
from optimization.analytical.concave.problem import as_problem
from optimization.analytical.optimizer import AnalyticalOptimizer
from optimization.utility import Utility
from uniswap_utils.position import Position
from uniswap_utils.state import State
from uniswap_utils.swap import Swap
from uniswap_utils.utils import sqrt_price_from_tick


def physical_case(upward=False, initial_tick=30, decimals=(18, 18), budget=1., amount=2.5):
    dec0, dec1 = decimals
    q = sqrt_price_from_tick(initial_tick, dec0, dec1)
    # Match the same economic pool after changing token decimals.
    adjustment = Decimal(10)**(Decimal(dec0-dec1)/2)
    passive = Decimal(1000)/adjustment if upward else Decimal(1000)*adjustment
    px, py = (float(adjustment)**2, 1.) if upward else (1., 1/float(adjustment)**2)
    keys = (0, 60) if upward else (-60, 0)
    state = State(q, {k: passive for k in keys}, 60, .003, dec0, dec1)
    # For asymmetric decimals use dollar budget scaled with input token price.
    opt = AnalyticalOptimizer(Swap(Decimal(str(amount)), not upward, state), px, py, .5)
    start = 0
    canonical = lambda t: sqrt_price_from_tick(t, dec0, dec1)
    entry = q
    if upward:
        canonical = lambda t: 1/sqrt_price_from_tick(t, dec0, dec1)
        entry = 1/q
    problem, rows = build_problem(opt, start, 60, upward, entry, canonical,
                                  py if upward else px, px if upward else py,
                                  1/.997, budget)
    return opt, problem, rows


class TestProblem(unittest.TestCase):
    def test_idle_capital_changes_theta_without_changing_utility(self):
        ticks = 1.0001**np.array([-60., 0., 60.])
        q = 1.0001**30
        full = from_ticks(ticks, [1000, 1000], 1, 2.4925, .003/.997, .5, 1, q=q)
        truncated = from_ticks([ticks[0], ticks[1], q], [1000, 1000], 1,
                               2.4925, .003/.997, .5, 1)
        self.assertGreater(full.theta[0], full.rho[0])
        np.testing.assert_allclose(full.theta[1:], full.rho[1:])
        x = np.array([.1, .2])
        self.assertAlmostEqual(value(x, full)[0], value(x, truncated)[0], places=14)
        self.assertGreater(full.cost(x), truncated.cost(x))

    def test_initial_tick_reduces_to_old_weights(self):
        p = example(N=2)
        np.testing.assert_array_equal(p.theta, p.rho)

    def test_invalid_initial_price_and_liquidity_are_rejected(self):
        for q in (1., 1.3, np.nan):
            with self.subTest(q=q), self.assertRaises(ValueError):
                from_ticks([.9, 1., 1.2], [100, 100], 1, 1, .003, .5, 1, q=q)
        with self.assertRaises(ValueError):
            from_ticks([.9, 1., 1.2], [100, -100], 1, 1, .003, .5, 1)

    def test_capital_uses_whole_native_positions_in_both_directions(self):
        for upward in (False, True):
            for decimals in ((18, 18), (6, 18), (18, 6)):
                for initial_tick in (1, 30, 59):
                    with self.subTest(upward=upward, decimals=decimals, tick=initial_tick):
                        opt, p, rows = physical_case(upward, initial_tick, decimals)
                        x = np.linspace(.1, .2, p.size)
                        actual = sum(float(Position(row.passive*v, row.lower_tick, row.upper_tick).value(
                            opt.swap.state.price_sqrt, Decimal(str(opt.price0)), Decimal(str(opt.price1)),
                            *decimals)) for row, v in zip(rows, x))
                        input_price = opt.price1 if upward else opt.price0
                        self.assertAlmostEqual(p.cost(x)*input_price/actual, 1., places=12)

    def test_legacy_tick_dictionary_remains_supported(self):
        legacy = dict(a=.003, psi=.5, om=np.ones(2), rho=np.array([1., .99]),
                      R=np.array([1.002, .992]), sig=np.full(2, 1.002), dx=1.5, b=1.)
        p = as_problem(legacy)
        np.testing.assert_array_equal(p.theta, legacy['rho'])
        self.assertEqual(value([.1, .2], p), value([.1, .2], legacy))


class TestEquations(unittest.TestCase):
    def test_penalized_terminal_dominates_independent_feasible_samples(self):
        # Exercise both branches of the terminal constraint and slack/binding
        # capital prices; this does not reuse the solver's logarithmic grid.
        from optimization.analytical.concave.multi_range import u
        for psi in (.2, .5, .8):
            p = example(N=2, psi=psi)
            for z in (.7, 1.4):
                for lam in (0., .001, .1):
                    with self.subTest(psi=psi, z=z, lam=lam):
                        xmin = max(z/p.capacity[1]-1, 0.)
                        xmax = max(xmin, p.budget/p.cost_weights[1])
                        x, mu = terminal(z, lam, p, 1)
                        samples = np.linspace(xmin, xmax, 4001)
                        objective = lambda t: z*u(t, p.alpha, psi, p.R[1], p.c_scale[1]*z)-lam*p.cost_weights[1]*t
                        self.assertGreaterEqual(objective(x)+1e-12, np.max(objective(samples)))
                        if xmin < x < xmax:
                            du = terminal_parts(x, z, p, 1)[1]
                            self.assertLess(abs(z*du-lam*p.cost_weights[1]), 1e-10)

    def test_gamma_branches(self):
        for psi in (.2, .5, .8):
            for x in (.02, .5, 1., 2., 20.):
                self.assertAlmostEqual(Gamma_inv(Gamma(x, psi), psi, '-' if x <= 1 else '+'), x, places=9)

    def test_terminal_derivatives_match_finite_differences(self):
        p = example(N=2)
        x, z, h = .3, .7, 1e-5
        u, du, nu = terminal_parts(x, z, p, 1)
        numeric_dx = (terminal_parts(x+h, z, p, 1)[0]-terminal_parts(x-h, z, p, 1)[0])/(2*h)
        numeric_dz = ((z+h)*terminal_parts(x, z+h, p, 1)[0]
                      -(z-h)*terminal_parts(x, z-h, p, 1)[0])/(2*h)
        self.assertAlmostEqual(du, numeric_dx, places=10)
        self.assertAlmostEqual(nu, numeric_dz, places=10)

    def test_inner_uses_rho_plus_lambda_theta(self):
        _, p, _ = physical_case()
        state = inner(.001, .001, p, 1, ())
        self.assertIsNotNone(state)
        target = (.001-1+p.rho[0]+.001*p.theta[0])/p.alpha
        self.assertAlmostEqual(Gamma(state.x[0], p.psi), target, places=11)

    def test_value_is_continuous_at_final_tick(self):
        p = example(N=2)
        boundary = p.dx/p.capacity[0]-1
        left = value([boundary-1e-9, .2], p)[0]
        right = value([boundary+1e-9, .2], p)[0]
        self.assertAlmostEqual(left, right, places=9)

    def test_zero_budget_and_zero_trade(self):
        p = example(N=2)
        for zero in (replace(p, budget=0), replace(p, dx=0)):
            sol = solve_jit(zero)
            self.assertEqual(sol['cost'], 0)
            self.assertEqual(sol['V'], 0)


class TestSolver(unittest.TestCase):
    def assert_kkt(self, sol, p):
        residuals = kkt_residuals(sol, p)
        self.assertLessEqual(sol['cost'], p.budget*(1+1e-12))
        self.assertLessEqual(residuals['stop'], 1e-10)
        self.assertLessEqual(residuals['exact_tick_bound'], 1e-9)
        for k in ('budget_complementarity', 'stop_complementarity', 'terminal_stationarity'):
            self.assertLess(abs(residuals[k]), 1e-9, k)
        np.testing.assert_allclose(residuals['crossed_stationarity'], 0, atol=1e-9)

    def test_lost_candidate_is_recovered_under_original_budget(self):
        _, p, _ = physical_case()
        p = replace(p, theta=p.rho)
        sol = solve_jit(p)
        self.assertEqual(sol['r'], 1)
        self.assertAlmostEqual(sol['V'], .00198693040533, places=12)
        np.testing.assert_allclose(sol['x'], [.14802344, .25967184], atol=2e-7)
        self.assert_kkt(sol, p)

    def test_terminal_multiplier_at_final_tick(self):
        p = example(N=2)
        z, lam = 2*p.capacity[0], 1.
        x, mu = terminal(z, lam, p, 0)
        self.assertAlmostEqual(x, 1., places=12)
        self.assertGreater(mu, 0)
        du = terminal_parts(x, z, p, 0)[1]
        self.assertAlmostEqual(z*du, p.capacity[0]*(lam*p.theta[0]-mu), places=12)

    def test_more_than_two_ranges_matches_independent_search(self):
        p = example(N=3, psi=.7, p=.995, b=.4)
        sol = solve_jit(p)
        _, reference = solve_global(p, seeds=1)
        self.assertGreaterEqual(sol['V'], reference-1e-9)
        self.assert_kkt(sol, p)

    def test_adapter_refuses_infeasible_solver_output(self):
        opt, p, _ = physical_case()
        fake = dict(V=1., x=np.full(p.size, 100.), r=0, cost=1.)
        native = lambda t: sqrt_price_from_tick(t, 18, 18)
        with patch('optimization.analytical.concave.adapter.solve_jit', return_value=fake):
            with self.assertRaisesRegex(RuntimeError, 'exceeds'):
                solve_multirange(opt, 0, 60, False, opt.swap.state.price_sqrt,
                                 native, 1., 1., 1/.997, 1.)

    def test_unused_budget_is_preserved(self):
        p = example(N=2, p=1.01, b=10.)
        sol = solve_jit(p)
        self.assertEqual(sol['lam'], 0)
        self.assertLess(sol['cost'], .2)
        self.assertGreater(sol['V'], 0)
        self.assert_kkt(sol, p)

    def test_public_utility_api_scores_the_selected_multirange_position(self):
        opt, _, _ = physical_case()
        utility = Utility(opt.swap, opt.price0, opt.price1)
        positions = utility.optimize(1., method='analytical', psi=.5)
        components = utility.positions_utility_components(positions, psi=.5)
        meta = utility.last_analytical_metadata
        self.assertEqual(meta['budget_model'], 'full_position_theta')
        self.assertFalse(meta['real_budget_exceeded'])
        self.assertLessEqual(components['initial_value_usd'], 1.+1e-10)
        self.assertAlmostEqual(components['utility_usd'],
                               meta['analytical_selection_utility_usd'], places=11)


if __name__ == '__main__':
    unittest.main()
