"""Tests of the shared clock and incumbent publication; no experiment files."""

from decimal import Decimal
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from optimization.utility import (
    SearchHistory,
    SearchDeadlineReached,
    Utility,
    record_search_candidate,
    check_search_deadline,
    _active_search,
)


class TestSearchHistory(TestCase):
    def setUp(self):
        self.now = 0.0
        self.clock = patch(
            "optimization.utility.time.perf_counter", side_effect=lambda: self.now
        )
        self.clock.start()
        self.addCleanup(self.clock.stop)
        state = SimpleNamespace(price_sqrt=Decimal("1"), dec0=6, dec1=6)
        self.utility = Utility(SimpleNamespace(state=state), 1, 1)
        self.allocation = [{"lower_tick": 0, "upper_tick": 60, "liquidity": 1}]

    def test_one_clock_and_strict_native_improvements(self):
        history = SearchHistory(self.utility, 10, 1)
        self.now = 0.2
        history.record(self.allocation, Decimal("1"))
        self.now = 0.7
        history.record(self.allocation, 2)
        history.record(self.allocation, 2)
        history.record(self.allocation, 1)
        self.assertEqual([row["elapsed_s"] for row in history.records], [0, 0.2, 0.7])
        self.assertEqual([row["selection_score"] for row in history.records], [0, 1, 2])

    def test_equality_accepted_and_late_candidate_rejected(self):
        history = SearchHistory(self.utility, 10, 1)
        self.now = 1
        history.record(self.allocation, 1)
        self.now = 1.00001
        with self.assertRaises(SearchDeadlineReached):
            history.record(self.allocation, 2)
        self.assertEqual(len(history.records), 2)

    def test_infeasible_candidate_does_not_replace_incumbent(self):
        history = SearchHistory(self.utility, 0, 1)
        history.record(self.allocation, 1)
        self.assertEqual(len(history.records), 1)
        for value in [0, -1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                SearchHistory(self.utility, 1, value)

    def test_timeout_returns_partial_and_resets_context(self):
        allocation = self.allocation
        test = self

        class SlowUtility(Utility):
            def optimize(self, budget, **kwargs):
                test.now = 0.2
                record_search_candidate(allocation, 1)
                test.now = 1.1
                check_search_deadline()

        utility = SlowUtility(self.utility.swap, 1, 1)
        result = utility.optimize_with_history(10, 1)
        self.assertEqual(result["status"], "deadline")
        self.assertFalse(result["search_completed"])
        self.assertFalse(result["optimality_certified"])
        self.assertEqual(len(result["history"]), 2)
        self.assertIsNone(_active_search.get())


class TestSearchCounts(TestCase):
    def test_counts_include_non_improving_evaluations(self):
        from optimization.utility import (
            count_search_evaluation,
            set_search_space,
            resolve_search_units,
        )

        state = SimpleNamespace(price_sqrt=Decimal("1"), dec0=6, dec1=6)
        utility = Utility(SimpleNamespace(state=state), 1, 1)
        history = SearchHistory(utility, 10, 10)
        token = _active_search.set(history)
        allocation = [{"lower_tick": 0, "upper_tick": 60, "liquidity": 1}]
        try:
            set_search_space(2, "test_configurations")
            count_search_evaluation()
            history.record(allocation, 1)
            count_search_evaluation()
            history.record(allocation, 0.5)
            resolve_search_units()
            count_search_evaluation()
            history.record(allocation, 2)
        finally:
            _active_search.reset(token)
        self.assertEqual(
            [row["candidates_evaluated"] for row in history.records], [0, 1, 3]
        )
        self.assertEqual(history.records[-1]["search_space_size"], 2)
        self.assertEqual(history.records[-1]["search_units_resolved"], 1)
        self.assertEqual(history.candidates_evaluated, 3)
