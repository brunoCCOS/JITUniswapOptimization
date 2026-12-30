"""
Combinatorial (brute-force) JIT optimizer.

Searches every candidate tick range and, for each, runs a line search over
liquidity, scoring candidates by simulating the actual swap. Model-free and
exact for the simulation, but slower than the analytical optimizer.

Relies on the shared Utility object for swap-simulation-based scoring
(Utility.utility_liq / Utility.set_ticks).
"""
from optimization.utility import check_search_deadline, set_search_space, resolve_search_units

import sys
import time

from uniswap_utils.position import Position
from uniswap_utils.utils import tick_from_sqrt_price, get_rounded_tick
from optimization.search import ternary_search_max

# Cap on how many candidate positions the brute-force search evaluates per swap.
# Positions are tried smallest-first (all width-1 ranges, then width-2, ...), so
# the narrow ranges where the optimum provably sits are always covered before the
# cap bites; only the wide ranges (which never win) get trimmed. Bounds the
# O(N^2) range enumeration for swaps whose no-JIT span is hundreds of ticks.
MAX_NUMBER_POS = 10000


class CombinatorialOptimizer:
    """Brute-force tick-range search with a per-range liquidity line search."""

    def __init__(self, utility):
        self.utility = utility
        self.swap = utility.swap

    def optimize(self, budget, opt_func=ternary_search_max,
                 max_number_pos=None,
                 time_constrain=60,
                 **func_args) -> dict:
        """Return the best position {lower_tick, upper_tick, liquidity}.

        Utility is used internally (via simulation) to rank candidates, but is
        not returned; the caller scores the chosen position separately. The
        search runs for at most ``time_constrain`` seconds by default (one
        minute); pass ``None`` to disable the deadline.
        """
        check_search_deadline()
        u = self.utility
        state = self.swap.state
        ts = state.tick_space

        # Counterfactual final tick without JIT, and the current (start) tick.
        end_tick = self.swap.simulate(Position(0, 0, 0))["final_tick"]
        current_tick = tick_from_sqrt_price(state.price_sqrt, state.dec0, state.dec1)
        start_tick, _ = get_rounded_tick(current_tick, ts)

        best = {"lower_tick": None, "upper_tick": None, "liquidity": None}
        best_utility = 0.0  # no-trade is feasible when capital is an upper bound
        start_time = time.monotonic()
        deadline = (
            time.monotonic() + time_constrain
            if time_constrain is not None
            else None
        )

        # Candidate ranges span from the current price to the no-JIT final price.
        # For an upward swap end_tick > start_tick; for a downward swap it is
        # below, so bound the enumeration with min/max to cover either direction
        # (a plain range(start, end) would be empty for downward swaps).
        end_r = (end_tick // ts) * ts
        lo, hi = min(start_tick, end_r), max(start_tick, end_r)

        # Enumerate by increasing position size: all width-1 ranges first, then
        # width-2, and so on. Within a width, start from the lower ticks nearest
        # the no-JIT final price (the region the swap actually reaches). This is
        # the same brute-force search over the same candidates -- only the order
        # changes -- so that when max_number_pos caps the run, the small ranges
        # (where the optimum provably lies) have already been tried and only the
        # wide ranges (which never win) are skipped.
        lowers = sorted(range(lo, hi + ts, ts), key=lambda x: abs(x - end_r))
        max_width = (hi - lo) // ts + 1

        set_search_space(max_width * (max_width + 1) // 2, "tick_intervals")
        count = 0
        history = [{"elapsed_s": 0.0, "candidate_count": 0, "best_utility_usd": 0.0, "tick_lower": None, "tick_upper": None}]
        truncated = False
        timed_out = False
        for width in range(1, max_width + 1):
            if truncated or timed_out:
                break
            for a in lowers:
                if deadline is not None and time.monotonic() >= deadline:
                    timed_out = True
                    break

                b = a + width * ts
                if b > hi + ts:
                    continue
                if max_number_pos is not None and count >= max_number_pos:
                    truncated = True
                    break

                check_search_deadline()
                u.set_ticks(a, b)

                # Max liquidity affordable in [a, b] with the given budget.
                max_liq = Position(0, a, b).liqudity_from_budget(
                    budget, state.price_sqrt, u.price0, u.price1, state.dec0, state.dec1
                )

                # Line search over liquidity, scoring via swap simulation.
                opt_utility, opt_liq = opt_func(u.utility_liq, 0, max_liq, **func_args)

                resolve_search_units()
                if opt_utility > best_utility:
                    best_utility = opt_utility
                    best = {"lower_tick": a, "upper_tick": b, "liquidity": opt_liq}
                    history.append({"elapsed_s": time.monotonic() - start_time,
                                    "candidate_count": count + 1, "best_utility_usd": float(opt_utility),
                                    "tick_lower": a, "tick_upper": b})

                count += 1

        self.last_run = {
            "candidate_count": count,
            "search_space_size": max_width * (max_width + 1) // 2,
            "history": history,
            "time_limit_s": time_constrain,
            "elapsed_s": time.monotonic() - start_time,
            "truncated": truncated,
            "timed_out": timed_out,
            "status": "candidate_cap" if truncated else "time_limit" if timed_out else "completed",
            "best_utility": best_utility,
        }
        if truncated:
            print(f"[combinatorial] max_number_pos={max_number_pos} reached at "
                  f"width {width}/{max_width}; wider positions skipped "
                  f"(swept span {(hi - lo) // ts} ticks).", file=sys.stderr)
        elif timed_out:
            print(f"[combinatorial] time_constrain={time_constrain} seconds reached; "
                  "returning the best position evaluated so far.", file=sys.stderr)

        if best["lower_tick"] is None:
            best = {"lower_tick": (start_tick // ts) * ts,
                    "upper_tick": ((start_tick // ts) + 1) * ts,
                    "liquidity": 0}
        return best
