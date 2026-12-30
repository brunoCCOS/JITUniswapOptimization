"""
Facade that ties a `Swap` to a scoring function and dispatches to whichever
optimizer (`analytical` or `combinatorial`) is requested.

`Utility.optimize(method=...)` is the main entry point used by callers
(including `uniswap-jit-analysis/src/optimizers.py`): it owns the `Swap`
instance, exposes `utility_liq`/`set_ticks` for the optimizers to score
candidate positions, and converts prices between USD and pool-native units.
"""

import math
import time
from contextvars import ContextVar

from decimal import Decimal
from uniswap_utils.swap import Swap
from uniswap_utils.position import Position
from optimization.search import ternary_search_max

class Utility:
    def __init__(
            self,
            swap: Swap, 
            price0: float,
            price1: float,
            ):
        self.swap = swap
        self.price0 = Decimal(str(price0))
        self.price1 = Decimal(str(price1))
        self.last_optimizer_metadata = None
        self.last_analytical_metadata = None

    def set_ticks(self, lower: int, upper: int):
        self.lower_tick = lower
        self.upper_tick = upper

    def set_liq(self, liq: float):
        self.liq = liq

    def utility_liq(self, liq):
        check_search_deadline()
        position = Position(liq, self.lower_tick, self.upper_tick)
        score = self.positions_utility(position)
        count_search_evaluation()
        record_search_candidate([{
            "lower_tick": self.lower_tick, "upper_tick": self.upper_tick,
            "liquidity": liq,
        }], score)
        return score

    def utility_tick(self, lower,upper):
        position = Position(self.liq, lower, upper)
        return self.positions_utility(position)

    def positions_utility(self, position: Position | list[Position], *, psi: float = 1.0):
        return self._evaluate_position(position, breakdown=False, psi=psi)

    def positions_utility_components(self, position: Position | list[Position], *, psi: float = 1.0) -> dict:
        return self._evaluate_position(position, breakdown=True, psi=psi)

    def _evaluate_position(self, position: Position | list[Position], breakdown: bool, *, psi: float = 1.0):
        positions = [position] if type(position) is Position else position

        init_amt0, init_amt1 = 0, 0
        for position in positions:
            pos_amt0, pos_amt1 = position.tokens(self.swap.state.price_sqrt, self.swap.state.dec0, self.swap.state.dec1)
            init_amt0 += pos_amt0
            init_amt1 += pos_amt1
        init_value = init_amt0 * self.price0 + init_amt1 * self.price1

        sim_max = self.swap.simulate(positions, diagnostics=True, psi=psi)

        # Avoid round-tripping the Q96 price through binary64 before valuation.
        raw = sim_max["raw_diagnostics"]["sqrtPriceX96"]
        from decimal import localcontext
        with localcontext() as ctx:
            ctx.prec = 90
            scale = Decimal(10) ** (Decimal(self.swap.state.dec0-self.swap.state.dec1)/2)
            final_sqrt_exact = Decimal(raw) / Decimal(1 << 96) * scale
        end_amt0, end_amt1 = 0, 0
        for position in positions:
            pos_amt0, pos_amt1 = position.tokens(final_sqrt_exact, self.swap.state.dec0, self.swap.state.dec1)
            end_amt0 += pos_amt0
            end_amt1 += pos_amt1
        end_value = end_amt0 * self.price0 + end_amt1 * self.price1

        price_impact = end_value - init_value

        fees = (
            Decimal(sim_max["raw_diagnostics"]["fee_jit_raw"]) / Decimal(10**self.swap.state.dec0) * self.price0 
            if self.swap.zeroForOne
            else Decimal(sim_max["raw_diagnostics"]["fee_jit_raw"]) / Decimal(10**self.swap.state.dec1) * self.price1
        )

        utility_max = price_impact + fees

        if not breakdown:
            return utility_max
        # Raw sqrtPriceX96 and integer tick are essential to replay the outcome.
        # Amounts are token quantities held by the evaluated JIT position,
        # excluding uncollected fees, NOT the pool's entire token reserves.
        return {
            "utility_usd": float(utility_max),
            "fees_usd": float(fees),
            "inventory_pnl_usd": float(price_impact),
            "initial_value_usd": float(init_value),
            "final_value_usd": float(end_value),
            "initial_token0_amount": str(init_amt0),
            "initial_token1_amount": str(init_amt1),
            "final_token0_amount": str(end_amt0),
            "final_token1_amount": str(end_amt1),
            "simulation_final_sqrtPriceX96": str(raw),
            "simulation_final_tick": int(sim_max["final_tick"]),
            "simulation_amount_in_raw": str(sim_max["raw_diagnostics"]["amount_in_raw"]),
            "simulation_amount_out_raw": str(sim_max["raw_diagnostics"]["amount_out_raw"]),
        }

    def optimize(self,
                 budget,
                 method="combinatorial",
                 opt_func=ternary_search_max,
                 **func_args
                 ):
        """
        Find optimal position parameters (ticks and liquidity) within a budget.

        Dispatches to one of two interchangeable strategies to pick a position
        (lower_tick, upper_tick, liquidity):
        - "combinatorial": brute-force every tick range + line search on liquidity
          (slow, model-free).
        - "analytical": closed-form solution (Lemmas 5.1/5.2, ported from MATLAB),
          computing the optimal liquidity per candidate tick directly (fast).

        The optimizers only choose the position. The reported utility is always
        computed the same way afterward, via swap simulation (positions_utility),
        so results are comparable regardless of which optimizer was used.

        Args:
            budget: Maximum amount to use for liquidity provision.
            method: "combinatorial" (default) or "analytical".
            opt_func: Search function from search.py (combinatorial method only).
            **func_args: Search options for combinatorial; psi for analytical.

        Returns:
            List of Position objects; evaluate with the same psi explicitly for analytical runs.
        """
        if method in ("combinatorial", "combinatory", "numerical"):
            position = self._optimize_combinatorial(budget, opt_func, **func_args)
            positions = [Position(
                liq = position["liquidity"],
                lower_tick = position["lower_tick"],
                upper_tick = position["upper_tick"],
            )]
        elif method == "analytical":
            positions = [Position(
                liq = position["liquidity"],
                lower_tick = position["lower_tick"],
                upper_tick = position["upper_tick"],
            ) for position in self._optimize_analytical(budget, **func_args)]
        else:
            raise ValueError(
                f"Unknown optimization method {method!r}; "
                "expected 'combinatorial' or 'analytical'."
            )

        return positions

    def optimize_with_history(self, budget, max_deadline, method="analytical", psi=1.0):
        """Choose allocations under one deadline; simulation for reporting is later."""
        history = SearchHistory(self, budget, max_deadline)
        token = _active_search.set(history)
        status = "completed"
        try:
            if method == "analytical":
                positions = self.optimize(budget, method=method, psi=psi)
            elif method == "combinatorial":
                positions = self.optimize(
                    budget, method=method, time_constrain=None, max_number_pos=None
                )
            else:
                raise ValueError("Unknown optimizer")
            history.check_deadline()
            history.record(
                [
                    {
                        "lower_tick": p.lower_tick,
                        "upper_tick": p.upper_tick,
                        "liquidity": p.liq,
                    }
                    for p in positions
                ],
                None,
            )
        except SearchDeadlineReached:
            status = "deadline"
        finally:
            _active_search.reset(token)
        # Completion refers to this numerical algorithm, not a global certificate.
        return {
            "status": status,
            "search_completed": status == "completed",
            "optimality_certified": False,
            "history": history.records,
            "candidates_evaluated": history.candidates_evaluated,
            "search_space_size": history.search_space_size,
            "search_units_resolved": history.search_units_resolved,
            "search_space_unit": history.search_space_unit,
        }

    def _optimize_combinatorial(self, budget, opt_func, **func_args):
        """
        Brute-force optimizer (tick-range search + liquidity line search).

        Delegates to optimization.combinatorial.CombinatorialOptimizer, which
        scores candidates via full swap simulation using this Utility's scoring.
        """
        from optimization.combinatorial import CombinatorialOptimizer

        engine = CombinatorialOptimizer(self)
        best = engine.optimize(budget, opt_func, **func_args)
        self.last_optimizer_metadata = engine.last_run
        return best

    def _optimize_analytical(self, budget, *, psi: float = 1.0, eta: float = 1e-4):
        """
        Closed-form optimizer (Lemmas 5.1 / 5.2), ported from the MATLAB code.

        Delegates to optimization.analytical.AnalyticalOptimizer, which computes
        the optimal liquidity per candidate tick range directly (no simulation).
        """
        from optimization.analytical import AnalyticalOptimizer

        engine = AnalyticalOptimizer(self.swap, self.price0, self.price1, psi=psi, eta=eta)
        result = engine.optimize(budget)
        self.last_analytical_metadata = engine.last_run
        return result


class SearchDeadlineReached(Exception):
    """Internal signal used to return the last feasible allocation."""


_active_search = ContextVar("active_search", default=None)


def check_search_deadline():
    search = _active_search.get()
    if search is not None:
        search.check_deadline()


def count_search_evaluation():
    """Count a completed native allocation evaluation, not an offline simulation."""
    search = _active_search.get()
    if search is not None:
        search.check_deadline()
        search.candidates_evaluated += 1


def set_search_space(size, unit):
    search = _active_search.get()
    if search is not None:
        search.check_deadline()
        search.search_space_size = int(size)
        search.search_space_unit = unit


def resolve_search_units(count=1):
    """A unit is resolved by solving it or ruling it out analytically."""
    search = _active_search.get()
    if search is not None:
        search.check_deadline()
        search.search_units_resolved += count


def record_search_candidate(positions, score):
    search = _active_search.get()
    if search is not None:
        search.record(positions, score)


def set_search_geometry(rows, price):
    search = _active_search.get()
    if search is not None:
        search.rows = rows
        search.price = price


def record_model_candidate(candidate):
    search = _active_search.get()
    if search is None or candidate is None:
        return
    score = float(candidate["V"] * search.price)
    if score <= search.best_score:
        return
    positions = [
        {
            "lower_tick": row.lower_tick,
            "upper_tick": row.upper_tick,
            "liquidity": row.passive * float(amount),
        }
        for row, amount in zip(search.rows, candidate["x"])
    ]
    search.record(positions, score)


class SearchHistory:
    """One cumulative clock and a list of feasible native-objective improvements."""

    def __init__(self, utility, budget, max_deadline):
        if not math.isfinite(max_deadline) or max_deadline <= 0:
            raise ValueError("max_deadline must be positive and finite")
        self.utility = utility
        self.budget = budget
        self.max_deadline = max_deadline
        self.candidates_evaluated = 0
        self.search_space_size = None
        self.search_units_resolved = 0
        self.search_space_unit = None
        self.best_score = 0.0
        self.rows = []
        self.price = 1.0
        self.records = [
            {
                "elapsed_s": 0.0,
                "selection_score": 0.0,
                "allocation": [],
                "candidates_evaluated": 0,
                "search_space_size": None,
                "search_units_resolved": 0,
                "search_space_unit": None,
            }
        ]
        self.started = time.perf_counter()

    def check_deadline(self):
        if time.perf_counter() - self.started > self.max_deadline:
            raise SearchDeadlineReached()

    def record(self, positions, score):
        self.check_deadline()
        if score is not None:
            score = float(score)
            if not math.isfinite(score) or score <= self.best_score:
                return
        elif len(self.records) > 1:
            return
        state = self.utility.swap.state
        scale = Decimal(10) ** (Decimal(state.dec0 + state.dec1) / 2)
        allocation = []
        for position in positions:
            liquidity = float(position["liquidity"])
            if not math.isfinite(liquidity) or liquidity < 0:
                raise ValueError("Invalid candidate liquidity")
            if Decimal(str(liquidity)) * scale >= 1:
                allocation.append(
                    {
                        "lower_tick": int(position["lower_tick"]),
                        "upper_tick": int(position["upper_tick"]),
                        "liquidity": liquidity,
                    }
                )
        if not allocation:
            return
        cost = sum(
            float(
                Position(p["liquidity"], p["lower_tick"], p["upper_tick"]).value(
                    state.price_sqrt,
                    self.utility.price0,
                    self.utility.price1,
                    state.dec0,
                    state.dec1,
                )
            )
            for p in allocation
        )
        if cost > self.budget * (1 + 1e-9):
            return
        self.check_deadline()
        elapsed = time.perf_counter() - self.started
        if elapsed > self.max_deadline:
            raise SearchDeadlineReached()
        self.records.append(
            {
                "elapsed_s": elapsed,
                "selection_score": score,
                "allocation": allocation,
                "candidates_evaluated": self.candidates_evaluated,
                "search_space_size": self.search_space_size,
                "search_units_resolved": self.search_units_resolved,
                "search_space_unit": self.search_space_unit,
            }
        )
        if score is not None:
            self.best_score = score
