from optimization.utility import (
    check_search_deadline, count_search_evaluation, set_search_space,
    resolve_search_units, _active_search,
)
import math
from decimal import Decimal

class SingleRangeSolver:
    def _solve_concave(self, params, F, budget, px):
        if len(params) != 1:
            raise NotImplementedError("psi < 1: multi-range optimization is not implemented")
        p = params[0]
        set_search_space(1, "single_range_decision")
        x = self._concave_optimal_x(p.C / p.P, p.R, F - 1, self.psi,
                                    p.L_max_budget_dollars / p.P)
        search = _active_search.get()
        if search is not None and search.candidates_evaluated == 0:
            count_search_evaluation()  # a closed-form decision without a score comparison
        resolve_search_units()
        liquidity = min(p.L_max_budget_dollars, p.P * x)
        # The continuous optimum can be smaller than one raw liquidity unit.
        # Do not value an unmintable position as a positive token inventory.
        state = self.swap.state
        scale = Decimal(10) ** (Decimal(state.dec0 + state.dec1) / 2)
        if Decimal(str(liquidity)) * scale < 1:
            liquidity = 0.0
        self.last_run = {"selection_model": "KH_concave_single_range",
                         "psi": self.psi, "analytical_selection_utility_usd": None,
                         "analytical_score_status": "single_range_not_exposed",
                         "continuous_optimal_x": x,
                         "below_raw_liquidity_unit": liquidity == 0.0 and x > 0.0,
                         "candidate_pairs": 0}
        return [{"lower_tick": p.lower_idx, "upper_tick": p.upper_idx,
                 "liquidity": liquidity}]

    @staticmethod
    def _concave_optimal_x(c, R, alpha, psi, x_B):
        """Global continuous single-range optimum (Lemma 1, Theorem 1).

        Bisect in log(x), first locating the minimum of the strictly convex
        auxiliary function Delta, then its first zero. No grid or SciPy needed.
        """
        if not all(math.isfinite(v) for v in (c, R, alpha, psi, x_B)):
            raise ValueError("nonfinite normalized parameters")
        if c <= 0 or R <= 0 or alpha < 0 or not 0 < psi < 1 or x_B < 0:
            raise ValueError("invalid normalized parameters")
        if x_B == 0:
            return 0.0
        logK = math.log(R) + math.log1p(c)
        if logK <= 0:
            return x_B
        if alpha == 0:
            return min(x_B, max(0.0, c / math.expm1(logK / 2) - 1))
        a, b = (1-psi)/2, (1+psi)/2
        log_scale = (math.log(alpha) + math.log(psi))/2

        def signs(t):
            check_search_deadline()
            x = math.exp(t)
            y = 1+x
            logk = logK - 2*math.log1p(c/y)
            if logk <= 0:
                return math.inf, -math.inf
            # G = g**(-1/2) = y/sqrt(k-1), H = f**(-1/2).
            # Use log ratios to avoid overflow and cancellation of G-H.
            logkm1 = (math.log(math.expm1(logk)) if logk < 50
                       else logk + math.log1p(-math.exp(-logk)))
            z = psi*t
            soft = max(z, 0) + math.log1p(math.exp(-abs(z)))
            logH = a*t + soft - log_scale
            logG = math.log1p(x) - logkm1/2
            # G' = (1 - k*c/((y+c)*(k-1)))/sqrt(k-1).
            ratio = (c/(y+c))/(-math.expm1(-logk))
            if ratio >= 1:
                return logG-logH, -math.inf
            share = math.exp(-max(-z, 0))/(1+math.exp(-abs(z)))
            logHp = logH - t + math.log(a + psi*share)
            logGp = math.log1p(-ratio) - logkm1/2
            return logG-logH, logGp-logHp

        def bisect(lo, hi, index):
            for _ in range(120):
                mid = lo + (hi-lo)/2
                if mid == lo or mid == hi or hi-lo < 1e-12:
                    break
                value = signs(mid)[index]
                # derivative changes - to +; Delta changes + to -.
                if (value < 0 if index == 1 else value > 0):
                    lo = mid
                else:
                    hi = mid
            return (lo+hi)/2

        hi = math.log(x_B)
        lo = math.log(math.ulp(0.0))
        if hi <= lo:
            return x_B
        minimum = hi if signs(hi)[1] <= 0 else (
            lo if signs(lo)[1] >= 0 else bisect(lo, hi, 1))
        if signs(minimum)[0] >= 0:
            return x_B
        if signs(lo)[0] <= 0:
            # The continuous maximizer is below the representable positive domain.
            local = math.exp(lo)
        else:
            local = min(x_B, math.exp(bisect(lo, minimum, 0)))

        def utility(x):
            z = psi*math.log(x)
            share = math.exp(-max(-z, 0))/(1+math.exp(-abs(z)))
            # Combine the inventory terms before adding fees.
            inventory = (x/(1+x))*((1-R) + R*(c/(1+x+c)))
            score = alpha*share + inventory
            count_search_evaluation()
            return score
        return local if utility(local) > utility(x_B) else x_B

