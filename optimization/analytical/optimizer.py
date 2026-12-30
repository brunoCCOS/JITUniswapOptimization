"""
Analytical (closed-form) JIT optimizer, ported from the MATLAB implementation.

For each candidate tick range the optimal JIT liquidity is computed directly via
Lemmas 5.1 / 5.2 (no swap simulation, no line search), then the best range is
selected. j=0 is the range containing the initial price; j increases toward the
counterfactual final price (the price the swap would reach without JIT).

The MATLAB derivation is for a downward (zeroForOne) swap: token0 in, price
falling, JIT liquidity placed below the price and funded with token1. Rather
than mirror every formula, an upward (oneForZero) swap is reframed once into
those same "canonical" coordinates by swapping the token roles and inverting the
prices (sqrt(P) -> 1/sqrt(P)). The body then runs a single direction-agnostic
code path. Only the reported tick range is mapped back to the pool's frame.

Note: this optimizes the paper's closed-form utility model, which is a different
objective from the simulation-based utility used by the combinatorial optimizer
(see optimization.utility.Utility._optimize_combinatorial). The two agree on the
model's own terms but need not produce identical numbers.
"""

from optimization.utility import (
    check_search_deadline, count_search_evaluation, set_search_space,
    resolve_search_units,
)
import math
from dataclasses import dataclass
from decimal import Decimal

from uniswap_utils.swap import Swap
from uniswap_utils.position import Position
from uniswap_utils.utils import (
    get_tick_from_sqrt_price,
    get_sqrt_price_from_tick,
    move_tick_idx
)


# TODO: The current implementation only accounts for zeroForOne swaps. It does not implement the opposite direction

from .parameters import TickParams
from .proportional import ProportionalSolver
from .concave.single_range import SingleRangeSolver

class AnalyticalOptimizer(ProportionalSolver, SingleRangeSolver):
    """Closed-form JIT liquidity optimizer (Lemmas 5.1 / 5.2)."""

    def __init__(self, swap: Swap, price0: float, price1: float, psi: float = 1.0, *, eta: float = 1e-4):
        psi = float(psi)
        if not math.isfinite(psi) or not 0 < psi <= 1:
            raise ValueError("psi must satisfy 0 < psi <= 1")
        self.psi = 1.0 if math.isclose(psi, 1.0) else psi
        self.eta = float(eta)
        if not math.isfinite(self.eta) or self.eta <= 0:
            raise ValueError("eta must be finite and positive")
        self.swap = swap
        self.price0 = price0
        self.price1 = price1
        self.last_run = None  # diagnostic only: no changes to candidate selection

    # ------------------------------------------------------------------ #

    def optimize(self, budget) -> dict:
        """Return {lower_tick, upper_tick, liquidity, utility} for the best range. `budget` is expressed in dollars."""
        budget = float(budget)  # analytical closed form is floating-point approximation
        # A zero budget or zero swap has an exact feasible no-liquidity optimum.
        # Do not call simulate_swap() with amount zero: it returns None.
        if not math.isfinite(budget) or budget < 0:
            raise ValueError("budget must be finite and nonnegative")
        if budget == 0 or float(self.swap.amount_in) == 0:
            set_search_space(1, "no_liquidity_decision")
            count_search_evaluation()
            resolve_search_units()
            self.last_run = {"selection_model": "KH_closed_form", "analytical_selection_utility_usd": 0.0, "analytical_score_status": "zero_budget_or_amount", "candidate_pairs": 0}
            return self._empty()
        check_search_deadline()
        state = self.swap.state
        ts = state.tick_space
        tick_idx_offset = state.tick_idx_offset
        dec0, dec1 = state.dec0, state.dec1
        F = 1.0 / (1.0 - float(state.fee_rate))
        Delta_x = float(self.swap.amount_in)
        direction_up = not self.swap.zeroForOne

        # Reframe into canonical (downward) coordinates. px/py are the USD prices
        # of the input/output tokens; canon_sqrt maps a tick to its sqrt price in
        # the canonical frame (identity for a down swap, inverted for an up swap).
        # Determine the active range in native Decimal coordinates, before
        # inversion or conversion to float. At a downward boundary the swap
        # enters the range below; upward it enters the range above.
        native_sqrt = Decimal(str(state.price_sqrt))
        def native_boundary(tick):
            return self._get_tick_sqrt_price_from_tick_idx(
                tick, tick_idx_offset, ts, dec0, dec1
            )

        start_tick = self._get_tick_idx_from_tick_sqrt_price(
            native_sqrt, tick_idx_offset, ts, dec0, dec1
        )
        if not direction_up and native_sqrt == native_boundary(start_tick):
            start_tick = self._move_tick_idx(start_tick, -1, ts)

        if direction_up:
            px, py = float(self.price1), float(self.price0)
            init_sqrt = Decimal(1) / native_sqrt
            canon_sqrt = lambda t: Decimal(1) / native_boundary(t)
            canon_tick_idx = lambda p: self._get_tick_idx_from_tick_sqrt_price(
                Decimal(1) / p, tick_idx_offset, ts, dec0, dec1
            )
            canon_get_next_tick_idx = lambda t: self._move_tick_idx(t, 1, ts)
        else:
            px, py = float(self.price0), float(self.price1)
            init_sqrt = native_sqrt
            canon_sqrt = native_boundary
            canon_tick_idx = lambda p: self._get_tick_idx_from_tick_sqrt_price(
                p, tick_idx_offset, ts, dec0, dec1
            )
            canon_get_next_tick_idx = lambda t: self._move_tick_idx(t, -1, ts)

        if not math.isclose(self.psi, 1.0):
            lo = start_tick
            hi = self._move_tick_idx(lo, 1, ts)
            passive = Decimal(str(state.passive_dict.get(lo, 0)))
            net = Decimal(str(self.swap.amount_in)) * (1 - Decimal(str(state.fee_rate)))
            capacity = passive * (native_boundary(hi) - native_sqrt if direction_up
                                  else 1 / native_boundary(lo) - 1 / native_sqrt)
            if passive <= 0 or net > capacity:
                from .concave.adapter import solve_multirange
                return solve_multirange(self, start_tick, ts, direction_up, init_sqrt, canon_sqrt, px, py, F, budget)
            params = self._precompute([(lo, hi)], Delta_x, budget, px, py, F,
                                      init_sqrt, canon_sqrt)
            return self._solve(params, F, budget, px)

        # simulate_swap must be fed the same net (fee-stripped) amount that
        # _precompute uses (Delta_x / F) -- feeding it the gross amount makes
        # it walk one range too far, adding a trailing zero-trade range whose
        # P == 0 can divide by zero downstream.
        net_amount = Delta_x / F
        no_jit_result = self.simulate_swap(
            Decimal(init_sqrt), state.passive_dict,
            {}, net_amount, tick_idx_offset, ts, dec0, dec1,
            canon_sqrt, canon_tick_idx, canon_get_next_tick_idx, direction_up,
            start_tick=start_tick
        )
        if no_jit_result is None:
            raise ValueError("KH: no-JIT counterfactual exhausted initialized passive-liquidity coverage")
        _, end_range, remaining = no_jit_result
        end_tick = end_range[0]

        ranges = self._build_ranges(start_tick, end_tick, ts, direction_up)
        
        if not ranges:
            # The swap stays within the current tick-space range (it does not
            # cross a range boundary). Lemma 5.1 still applies to that single
            # range and can prescribe positive liquidity, so fall back to it
            # instead of returning "no JIT". (Gating on integer-tick equality
            # wrongly skipped this whole class of swaps and made the result
            # depend on an integer-tick crossing irrelevant to the tick-space
            # ranges actually optimized over.)
            ranges = [(start_tick, self._move_tick_idx(start_tick, 1, ts))]

        params = self._precompute(
            ranges, Delta_x, budget, px, py, F, init_sqrt, canon_sqrt
        )
        return self._solve(params, F, budget, px)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _move_tick_idx(i, delta, tick_space):
        return move_tick_idx(i, delta, relative = False, tick_space = tick_space)

    @staticmethod
    def _get_tick_idx_from_tick_sqrt_price(tick_sqrt_price, tick_idx_offset, tick_space, dec0, dec1):
        return get_tick_from_sqrt_price(
            Decimal(tick_sqrt_price), dec0, dec1, base = Decimal("1.0001"),
            relative = False, offset = tick_idx_offset, tick_space = tick_space, human = True
        )

    @staticmethod
    def _get_tick_sqrt_price_from_tick_idx(tick_idx, tick_idx_offset, tick_space, dec0, dec1):
        sqrt_price = get_sqrt_price_from_tick(
            tick_idx, dec0, dec1, base = Decimal("1.0001"),
            relative = False, offset = tick_idx_offset, tick_space = tick_space, human = True
        )
        return sqrt_price

    @classmethod
    def simulate_swap(
        cls, pool_sqrt_price: Decimal, passive_dict, positions, 
        amount_in, tick_idx_offset, tick_space, dec0, dec1, 
        canon_sqrt, canon_tick_idx, canon_get_next_tick_idx, direction_up,
        *, start_tick=None
    ) -> None | tuple[float, tuple[int, int], float]:
        pool_sqrt_price = Decimal(pool_sqrt_price)
        rem = Decimal(amount_in)

        # key  = lower tick of the range we are in (key of passive_dict)
        # exit = tick where the swap leaves that range (down: key, up: key + ts)
        key = start_tick if start_tick is not None else canon_tick_idx(pool_sqrt_price)
        upper_tick_sqrt = pool_sqrt_price
        exit_tick = lambda k: move_tick_idx(k, 1, tick_space=tick_space) if direction_up else k

        non_zero_liquidity_tick_idxs = set(
            [tick_idx for tick_idx, liq in passive_dict.items() if liq > 0]
        ).union(
            set([tick_idx for tick_idx, liq in positions.items() if liq > 0])
        )
        min_tick_idx_non_empty_liquidity = min(non_zero_liquidity_tick_idxs)
        max_tick_idx_non_empty_liquidity = max(non_zero_liquidity_tick_idxs)

        while rem > 0:
            check_search_deadline()
            lower_tick_sqrt = Decimal(canon_sqrt(exit_tick(key)))
            K = Decimal(passive_dict.get(key, 0) + positions.get(key, 0))

            if K == 0:
                # No liquidity in this range: the swap cannot proceed and
                # stops at the boundary it entered with, matching
                # Swap.simulate's "Liquidity is zero, exiting loop" and
                # _build_passive_dict's omission of empty spans. Continuing
                # past this point (as before) built analytical ranges the
                # real simulator never reaches.
                final_tick_lower_idx = canon_tick_idx(upper_tick_sqrt)
                final_tick_upper_idx = canon_get_next_tick_idx(final_tick_lower_idx)
                return upper_tick_sqrt, (final_tick_lower_idx, final_tick_upper_idx), rem

            consumed = K * (Decimal(1) / lower_tick_sqrt - Decimal(1) / upper_tick_sqrt)
            if rem <= consumed:
                final_pool_sqrt_price = upper_tick_sqrt / (Decimal(1) + Decimal(rem) * upper_tick_sqrt / K)
                final_tick_lower_idx = key
                final_tick_upper_idx = move_tick_idx(key, 1, tick_space=tick_space)
                return final_pool_sqrt_price, (final_tick_lower_idx, final_tick_upper_idx), 0
            rem -= consumed

            upper_tick_sqrt = lower_tick_sqrt
            key = canon_get_next_tick_idx(key)
                
            # This accounts for both down and up directions when there are no longer positive liquidities allocated in the next ranges
            if key < min_tick_idx_non_empty_liquidity or key > max_tick_idx_non_empty_liquidity:
                return None

    @classmethod
    def _build_ranges(cls, start_tick, end_tick, ts, direction_up = False):
        """Ranges from the initial price (j=0) toward the final price."""
        ranges = []
        if direction_up:
            lo = start_tick
            while lo <= end_tick:
                hi = cls._move_tick_idx(lo, 1, ts)
                ranges.append((lo, hi))
                lo = hi
        else:
            hi = cls._move_tick_idx(start_tick, 1, ts)
            while hi > end_tick:
                lo = cls._move_tick_idx(hi, -1, ts)
                ranges.append((lo, hi))
                hi = lo
        return ranges

    def _precompute(self, ranges, Delta_x, budget_dollars, px, py, F, init_sqrt_price, canon_sqrt) -> list[TickParams]:        
        net_total = Delta_x / F     # TODO: Ask what we should do regarding the net_total. Should we ignore the fees here? If so, we will likely need to also update the combinatorial method. 

        init_sqrt_price = Decimal(init_sqrt_price)

        out: list[TickParams] = []
        for j, (lower_idx, upper_idx) in enumerate(ranges):
            check_search_deadline()
            # lower_sqrt, upper_sqrt = float(sqrt_price_from_tick(lower_idx, dec0, dec1)), float(sqrt_price_from_tick(upper_idx, dec0, dec1))
            # lower, upper = math.pow(lower_sqrt, 2), math.pow(upper_sqrt, 2)
            a, b = Decimal(canon_sqrt(lower_idx)), Decimal(canon_sqrt(upper_idx))
            lo, hi = min(a, b), max(a, b)
            entry = min(init_sqrt_price, hi)
            lower_sqrt, upper_sqrt = float(lo), float(hi)
            lower, upper = lower_sqrt ** 2, upper_sqrt ** 2
            q_hat_sqrt = float(entry)
            q_hat = q_hat_sqrt ** 2

            # Subtract in Decimal before converting to binary64, so a genuine
            # narrow positive slice is not rounded to a zero-width range.
            delta_inv_sqrt_full_range = float((hi - lo) / (lo * hi))
            delta_inv_sqrt_part_range = float((entry - lo) / (lo * entry))
            delta_sqrt_full_range = float(hi - lo)
            delta_sqrt_part_range = float(entry - lo)

            P = float(self.swap.state.passive_dict.get(lower_idx, 0.0))

            dx = net_total if j == 0 else out[j-1].dx - out[j-1].traversed_tokens0

            volumes_tokens0_in_range = P * delta_inv_sqrt_full_range
            traversed_tokens0 = min(P * delta_inv_sqrt_part_range, dx)

            R = q_hat * py / px # Eq. (34)
            C = dx * q_hat_sqrt # Eq. (34)
            A = math.sqrt((F / R) * (P / (C + P)))
            R_prime = None if j == 0 else R * math.sqrt(out[j-1].q_hat / out[j-1].lower)

            st = self.swap.state
            epsilon = float(
                Position(1, lower_idx, upper_idx).value(
                    st.price_sqrt, self.price0, self.price1, st.dec0, st.dec1
                )
            )

            if delta_inv_sqrt_part_range <= 0:
                raise ValueError("KH: degenerate partial range near tick boundary; analytical solution undefined")
            L_max = dx / delta_inv_sqrt_part_range - P  # Eq. (32)
            L_min = max(0, L_max)  # Eq. (37)
            
            L_max_budget_dollars = budget_dollars / epsilon
            
            # L_inner is unused by the concave solver. Preserve the original
            # proportional path, including its existing exceptional cases.
            L_inner = (math.inf if A == 1.0 and not math.isclose(self.psi, 1.0)
                       else (C * A) / (1.0 - A) - P)

            L_bar = min(L_max, L_max_budget_dollars)

            L_star = None
            if F > R:
                L_star = min(max(L_inner, L_min), L_max_budget_dollars) if P < (R * C / (F - R)) else L_max_budget_dollars
            
            out.append(TickParams(
                lower_idx = lower_idx, upper_idx = upper_idx, 
                lower = lower, upper = upper, 
                lower_sqrt = lower_sqrt, upper_sqrt = upper_sqrt, 
                q_hat = q_hat,
                q_hat_sqrt = q_hat_sqrt,
                delta_inv_sqrt_full_range = delta_inv_sqrt_full_range,
                delta_inv_sqrt_part_range = delta_inv_sqrt_part_range,
                delta_sqrt_full_range = delta_sqrt_full_range,
                delta_sqrt_part_range = delta_sqrt_part_range,
                dx = dx,
                volumes_tokens0_in_range = volumes_tokens0_in_range,
                traversed_tokens0 = traversed_tokens0,
                P = P,
                R = R,
                R_prime = R_prime,
                C = C,
                A = A,
                epsilon = epsilon,
                L_max = L_max,
                L_min = L_min,
                L_max_budget_dollars = L_max_budget_dollars,
                L_inner = L_inner,
                L_bar = L_bar,
                L_star = L_star,
                L_B = None
            ))

        for j, params in enumerate(out[:-1]):
            params_prev = out[j + 1]

            L_B_num = (
                (params_prev.P + params_prev.L_max_budget_dollars)
                * params_prev.delta_inv_sqrt_full_range
                + params.P * params.delta_inv_sqrt_part_range - params.dx
            )

            # (c_m / c_{m-1})·κ_{m-1} − κ_m, with κ_m over the traversed part [l, q̂]
            L_B_den = (
                (params.epsilon / params_prev.epsilon) * params_prev.delta_inv_sqrt_full_range
                - params.delta_inv_sqrt_part_range
            )

            params.L_B = L_B_num / L_B_den
        return out

    def _solve(self, params: list[TickParams], F, budget, px) -> list[dict]:
        if math.isclose(self.psi, 1.0):
            return self._solve_proportional(params, F, budget, px)
        return self._solve_concave(params, F, budget, px)

    @staticmethod
    def _empty():
        return []
