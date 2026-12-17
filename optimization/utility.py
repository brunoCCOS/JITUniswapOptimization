"""
Facade that ties a `Swap` to a scoring function and dispatches to whichever
optimizer (`analytical` or `combinatorial`) is requested.

`Utility.optimize(method=...)` is the main entry point used by callers
(including `uniswap-jit-analysis/src/optimizers.py`): it owns the `Swap`
instance, exposes `utility_liq`/`set_ticks` for the optimizers to score
candidate positions, and converts prices between USD and pool-native units.
"""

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
        position = Position(liq, self.lower_tick, self.upper_tick)
        return self.positions_utility(position)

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
