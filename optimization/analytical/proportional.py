from optimization.utility import (
    check_search_deadline, record_search_candidate, count_search_evaluation,
    set_search_space, resolve_search_units,
)
import math
from .parameters import TickParams

class ProportionalSolver:
    def _solve_proportional(self, params: list[TickParams], F, budget, px) -> list[dict]:
        """Pick the best positions, ranking candidates by the closed-form utility.

        Returns the consecutive positions only ({t_{m - 1}, t_{m}, L_{m - 1}}, {t_{m}, t_{m + 1}, L_{m}}); 
        """
        # A rational JIT LP always has the option to add nothing (L=0, utility 0),
        # so 0 is the floor: never report a position whose utility is negative
        # (the paper's "Point 1" caveat). This mirrors the combinatorial optimizer,
        # whose line search includes L=0.
        best_positions = self._empty()
        best_utility = 0.0

        num_ranges = len(params)
        set_search_space(max(1, num_ranges - 1),
                         "single_range_decision" if num_ranges == 1 else "consecutive_range_pairs")

        # m_0 = \bar{m} (Lines 2 and 3 in Algorithm 1)
        if num_ranges == 1:
            p = params[0]
            L_m = self._proposition_3_1(p, F, L_max = 0)
            count_search_evaluation()
            resolve_search_units()
            # The single-range branch is a closed-form decision, not scored
            # with the same two-range comparison used below. Do not invent a
            # comparable internal objective value.
            self.last_run = {"selection_model": "KH_closed_form", "analytical_selection_utility_usd": None, "analytical_score_status": "single_range_not_exposed", "candidate_pairs": 0}
            return [{"lower_tick": p.lower_idx, "upper_tick": p.upper_idx, "liquidity": L_m}]
    
        for j in range(num_ranges-1):
            p, p_prev = params[j], params[j+1]
            
            allocations, utility_value = self._theorem_5_3(p, p_prev, F, budget, px)
            resolve_search_units()
            if allocations is None:
                continue

            L_prev, L_m = allocations

            if utility_value > best_utility:
                best_positions = [
                    {"lower_tick": p_prev.lower_idx, "upper_tick": p_prev.upper_idx, "liquidity": L_prev},
                    {"lower_tick": p.lower_idx, "upper_tick": p.upper_idx, "liquidity": L_m},
                ]
                best_utility = utility_value
                record_search_candidate(best_positions, best_utility)
            
        self.last_run = {"selection_model": "KH_closed_form", "analytical_selection_utility_usd": float(best_utility), "analytical_score_status": "ranked_pairwise_candidates" if best_positions else "no_liquidity_selected", "candidate_pairs": num_ranges - 1}
        return best_positions

    # ------------------------------------------------------------------ #
    #  Lemmas (liquidity is always clamped to the budget cap L_max)      #
    # ------------------------------------------------------------------ #

    @classmethod
    def _proposition_3_1(cls, p: TickParams, F, L_max = 0) -> float:
        # Single tick range solution
        # Also used within Lemma 5.2

        P = p.P
        R = p.R
        C = p.C

        # F = R
        if math.isclose(F, R):
            print("Proposition 3.1 (F = R)")
            return min(
                math.sqrt(P * (C + P)),
                p.L_max_budget_dollars
            )

        # Case (a):
        if R > F and P >= F * C / (R - F):
            print("Proposition 3.1 (a)")
            return L_max

        # Case (b): F > R and P >= RC / (F - R)
        if F > R and P >= R * C / (F - R):
            print("Proposition 3.1 (b)")
            return p.L_max_budget_dollars

        # Case (c):
        # F > R and P < RC/(F-R), or
        # R > F and P < FC/(R-F)
        print("Proposition 3.1 (c)")
        return max(L_max, min(p.L_inner, p.L_max_budget_dollars))

    @classmethod
    def _lemma_5_1(cls, p: TickParams, p_prev: TickParams, F, B, px) -> None | tuple[float, float]:
        # General tick ranges solution (P1_m)
        
        L_prev_min = max(0, p_prev.L_max)  # Eq. (37), and is equivalent to max(0, p_prev.L_max) (see Eqs. (30)-(32))

        feasible = L_prev_min <= p_prev.L_max_budget_dollars

        if not feasible:
            print("No feasible solution can be provided by Lemma 5.1")
            return None

        R0, C0, P0,= p_prev.R, p_prev.C, p_prev.P
        
        # Caso (c)
        if math.isclose(R0, F):
            print("Candidate solution is given by Lemma 5.1 (c)")
            solution_L_prev = min(
                max(math.sqrt(P0 * (C0 + P0)), L_prev_min),
                p_prev.L_max_budget_dollars
            )
            return (solution_L_prev, 0)

        if R0 > F:
            threshold = F * C0 / (R0 - F)

            # Case (a)
            if P0 >= threshold:
                print("Candidate solution is given by Lemma 5.1 (a)")
                return (L_prev_min, 0)

            # Case (b)
            print("Candidate solution is given by Lemma 5.1 (b)")
            return (
                min(
                    max(p_prev.L_inner, p_prev.L_min), 
                    p_prev.L_max_budget_dollars
                ), 0
            )

        # From here, R0 < F
        R0_prime = p_prev.R_prime
        threshold = R0 * C0 / (F - R0)

        if F <= R0_prime:
            # Case (d)
            if P0 >= threshold:
                print("Candidate solution is given by Lemma 5.1 (d)")
                return (p_prev.L_max_budget_dollars, 0)

            # Case (e)
            print("Candidate solution is given by Lemma 5.1 (e)")
            return (
                min(
                    max(p_prev.L_inner, p_prev.L_min), 
                    p_prev.L_max_budget_dollars
                ), 0
            )

        # Case (f)
        epsilon = p.epsilon
        epsilon_prev = p_prev.epsilon
        
        L_bar = p.L_bar
        L_prev_star = p_prev.L_star

        L_B = p.L_B

        L_prev_R, L_R = (0, L_bar) if L_B >= L_bar else (
            (B - epsilon * L_B) / epsilon_prev, L_B
        )

        first_candidate_solution = (L_prev_star, 0)
        second_candidate_solution = (L_prev_R, L_R)

        first_candidate_utility = cls._range_utility(
            F, px, p, first_candidate_solution[1], p_prev, first_candidate_solution[0]
        )

        second_candidate_utility = cls._range_utility(
            F, px, p, second_candidate_solution[1], p_prev, second_candidate_solution[0]
        )

        if first_candidate_utility >= second_candidate_utility:
            print("Candidate solution is given by the first solution of Lemma 5.1 (f)")
            return first_candidate_solution

        print(first_candidate_solution, first_candidate_utility)
        print(second_candidate_solution, second_candidate_utility)
        print("Candidate solution is given by the second solution of Lemma 5.1 (f)")
        return second_candidate_solution

    @classmethod
    def _lemma_5_2(cls, p: TickParams, F) -> None | tuple[float, float]:
        # General tick ranges solution (P2_m)

        print("Candidate solution is given by Lemma 5.2. Calling Proposition 3.1...")

        L_max = p.L_max
        feasible = L_max <= p.L_max_budget_dollars

        if not feasible:
            print("No feasible solution can be provided by Lemma 5.2")
            return None

        # L*_m from Proposition 3.1 for tick range m, according to Lemma 5.2
        L_star = cls._proposition_3_1(p, F, 0)
        L_tilde = max(L_max, L_star)

        return (0.0, L_tilde)

    @classmethod
    def _theorem_5_3(cls, p: TickParams, p_prev: TickParams, F, B, px):
        check_search_deadline()
        solution_lemma_5_1 = cls._lemma_5_1(p, p_prev, F, B, px)
        solution_lemma_5_2 = cls._lemma_5_2(p, F)

        utility_solution_lemma_5_1 = -math.inf if solution_lemma_5_1 is None else cls._range_utility(
            F, px, p, solution_lemma_5_1[1], p_prev, solution_lemma_5_1[0]
        )

        utility_solution_lemma_5_2 = -math.inf if solution_lemma_5_2 is None else cls._range_utility(
            F, px, p, solution_lemma_5_2[1], p_prev, solution_lemma_5_2[0]
        )

        # Case (o)
        if solution_lemma_5_1 is None and solution_lemma_5_2 is None:
            print("No feasible solution can be given by Theorem 5.3 (o)")
            return (None, -math.inf)

        # Case (i)
        if solution_lemma_5_1 is not None and solution_lemma_5_2 is None:
            print("Candidate solution is given by Theorem 5.3 (i)")
            return (solution_lemma_5_1, utility_solution_lemma_5_1)

        if solution_lemma_5_2 is not None:
            # Case (ii)
            if math.pow(p.A, 2) * p.q_hat <= p.lower:
                print("Candidate solution is given by Lemma 5.1, according to Theorem 5.3 (ii)")
                return (solution_lemma_5_1, utility_solution_lemma_5_1)

            # Case (iii)
            else: 
                if utility_solution_lemma_5_1 >= utility_solution_lemma_5_2:
                    print("Candidate solution is given by Lemma 5.1, according to Theorem 5.3 (iii)")
                    return (solution_lemma_5_1, utility_solution_lemma_5_1)
                else:
                    print("Candidate solution is given by Lemma 5.2, according to Theorem 5.3 (iii)")
                    return (solution_lemma_5_2, utility_solution_lemma_5_2)

        raise NotImplementedError(
            "None of the cases covered by Theorem 5.3 could be applied for the input parameters."
        )

    @classmethod
    def _range_utility(cls, F, px, p: TickParams, L_m, p_prev: TickParams = None, L_prev = None) -> float:
        """Utility of liquidity L in range p, valid across BOTH regimes.

        If L contains the swap (L >= L0) the tick is terminal and the concave
        contained-utility applies. Otherwise the swap crosses the tick and only
        the linear fully-crossed utility (over the traversed slice) is earned.
        The two coincide at L = L0. Using the contained formula when L < L0
        overvalues ranges the budget cannot hold the swap in -- the defect that
        made the analytical rank an infeasible range above the true optimum.
        """
        
        q_hat, lower, dx, P, C, R = p.q_hat, p.lower, p.dx, p.P, p.C, p.R

        if L_m > p.L_max:
            # Utility function in the sentence below Eq. (33)
            score = px * dx * (F - R * (L_m + P)/(C + L_m + P)) * L_m / (L_m + P)
            count_search_evaluation()
            return score
        
        R0, R0_prime, P0 = p_prev.R, p_prev.R_prime, p_prev.P

        # Eq. (33)
        range_m_term = px * L_m * (F - R0_prime) * (math.sqrt(p.q_hat) - math.sqrt(p.lower)) / math.sqrt(lower * q_hat)

        dx_prev = dx - (L_m + P) * p.delta_inv_sqrt_part_range # Eq. (32)

        # Eq. (24): the trade size that actually reaches range m-1 is what's
        # left after L_m, i.e. dx_prev * sqrt(q_hat_{m-1}) -- not p_prev.C
        # (built from Delta_x_{m-1}(0), the trade reaching m-1 with NO JIT in
        # m). Using p_prev.C overstates the split's utility and can make it
        # beat a genuinely better candidate.
        C0_effective = dx_prev * p_prev.q_hat_sqrt

        range_prev_term = px * dx_prev * (F - R0 * (L_prev + P0)/(C0_effective + L_prev + P0)) * L_prev / (L_prev + P0)
        
        score = range_m_term + range_prev_term
        count_search_evaluation()
        return score

