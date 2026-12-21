import json
import unittest

from repo_ready.swarm_utils_budget_envelope_allocator import (
    STATUS_DEFERRED,
    STATUS_FULL,
    STATUS_PARTIAL,
    CardAllocation,
    CardRequest,
    allocate_budget_envelope,
)


def _granted(result) -> dict[str, int]:
    return {a.card_id: a.granted for a in result.allocations}


class TestCardRequest(unittest.TestCase):
    def test_target_is_request_capped_by_ceiling(self) -> None:
        self.assertEqual(CardRequest("public-repo-lint", 1, 40).target, 40)
        self.assertEqual(CardRequest("public-repo-lint", 1, 40, ceiling=25).target, 25)
        self.assertEqual(CardRequest("public-repo-lint", 1, 10, ceiling=25).target, 10)

    def test_card_id_is_stripped(self) -> None:
        self.assertEqual(CardRequest("  private-repo-ci  ", 1, 5).card_id, "private-repo-ci")

    def test_invalid_fields_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CardRequest("", 1, 5)
        with self.assertRaises(ValueError):
            CardRequest("   ", 1, 5)
        with self.assertRaises(ValueError):
            CardRequest(7, 1, 5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CardRequest("a", 1.5, 5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CardRequest("a", True, 5)
        with self.assertRaises(TypeError):
            CardRequest("a", 1, 5.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CardRequest("a", 1, -1)
        with self.assertRaises(ValueError):
            CardRequest("a", 1, 5, minimum=-1)
        with self.assertRaises(ValueError):
            CardRequest("a", 1, 5, ceiling=-1)
        with self.assertRaises(TypeError):
            CardRequest("a", 1, 5, ceiling="10")  # type: ignore[arg-type]

    def test_minimum_must_fit_request_and_ceiling(self) -> None:
        with self.assertRaises(ValueError):
            CardRequest("a", 1, 5, minimum=6)
        with self.assertRaises(ValueError):
            CardRequest("a", 1, 10, minimum=6, ceiling=5)


class TestAllocateBudgetEnvelope(unittest.TestCase):
    def test_funds_in_priority_order_with_reserve(self) -> None:
        cards = [
            CardRequest("private-repo-deps", 2, 40),
            CardRequest("public-repo-tests", 1, 30),
            CardRequest("public-repo-docs", 3, 40),
        ]
        result = allocate_budget_envelope(cards, budget=100, reserve_percent=10)
        self.assertEqual(result.reserve, 10)
        self.assertEqual(result.spendable, 90)
        self.assertEqual(
            [a.card_id for a in result.allocations],
            ["public-repo-tests", "private-repo-deps", "public-repo-docs"],
        )
        self.assertEqual(
            _granted(result),
            {"public-repo-tests": 30, "private-repo-deps": 40, "public-repo-docs": 20},
        )
        self.assertEqual(
            [a.status for a in result.allocations],
            [STATUS_FULL, STATUS_FULL, STATUS_PARTIAL],
        )
        self.assertEqual(result.allocated, 90)
        self.assertEqual(result.unallocated, 0)
        self.assertEqual(result.headroom, 10)

    def test_reserve_rounds_up(self) -> None:
        result = allocate_budget_envelope([], budget=101, reserve_percent=10)
        self.assertEqual(result.reserve, 11)
        self.assertEqual(result.spendable, 90)

    def test_reserve_bounds(self) -> None:
        cards = [CardRequest("a", 1, 50)]
        none_held = allocate_budget_envelope(cards, budget=50)
        self.assertEqual((none_held.reserve, none_held.allocated), (0, 50))
        all_held = allocate_budget_envelope(cards, budget=50, reserve_percent=100)
        self.assertEqual((all_held.reserve, all_held.allocated), (50, 0))
        self.assertEqual(all_held.deferred, ("a",))

    def test_ties_broken_by_card_id(self) -> None:
        cards = [CardRequest("b", 1, 10), CardRequest("a", 1, 10)]
        result = allocate_budget_envelope(cards, budget=15)
        self.assertEqual(_granted(result), {"a": 10, "b": 5})

    def test_ceiling_is_strict(self) -> None:
        cards = [CardRequest("a", 1, 80, ceiling=25), CardRequest("b", 2, 10)]
        result = allocate_budget_envelope(cards, budget=100)
        first, second = result.allocations
        self.assertEqual((first.granted, first.capped, first.status), (25, True, STATUS_PARTIAL))
        self.assertEqual((second.granted, second.capped), (10, False))
        self.assertEqual(result.unallocated, 65)

    def test_zero_ceiling_defers_card(self) -> None:
        result = allocate_budget_envelope([CardRequest("a", 1, 5, ceiling=0)], budget=10)
        self.assertEqual(result.allocations[0].status, STATUS_DEFERRED)
        self.assertEqual(result.allocated, 0)

    def test_unmet_minimum_defers_and_passes_budget_on(self) -> None:
        cards = [
            CardRequest("a", 1, 60),
            CardRequest("b", 2, 50, minimum=30),
            CardRequest("c", 3, 20, minimum=10),
        ]
        result = allocate_budget_envelope(cards, budget=80)
        self.assertEqual(_granted(result), {"a": 60, "b": 0, "c": 20})
        self.assertEqual(result.deferred, ("b",))

    def test_minimum_met_exactly_is_granted(self) -> None:
        cards = [CardRequest("a", 1, 70), CardRequest("b", 2, 50, minimum=30)]
        result = allocate_budget_envelope(cards, budget=100)
        self.assertEqual(_granted(result), {"a": 70, "b": 30})
        self.assertEqual(result.allocations[1].status, STATUS_PARTIAL)

    def test_zero_request_is_full(self) -> None:
        result = allocate_budget_envelope([CardRequest("a", 1, 0)], budget=0)
        self.assertEqual(result.allocations[0].status, STATUS_FULL)
        self.assertEqual(result.deferred, ())

    def test_never_exceeds_spendable_or_ceiling(self) -> None:
        cards = [
            CardRequest(f"card-{i:02d}", i % 4, 7 + i * 3, minimum=i % 3, ceiling=20 + i)
            for i in range(20)
        ]
        for budget in (0, 1, 17, 99, 250, 1000):
            for reserve_percent in (0, 7, 33, 100):
                result = allocate_budget_envelope(
                    cards, budget=budget, reserve_percent=reserve_percent
                )
                self.assertLessEqual(result.allocated, result.spendable)
                self.assertEqual(result.reserve + result.spendable, budget)
                self.assertEqual(sum(_granted(result).values()), result.allocated)
                by_id = {c.card_id: c for c in cards}
                for allocation in result.allocations:
                    self.assertLessEqual(allocation.granted, by_id[allocation.card_id].target)

    def test_deterministic_regardless_of_input_order(self) -> None:
        cards = [
            CardRequest("public-repo-a", 2, 30),
            CardRequest("private-repo-b", 1, 25, minimum=5),
            CardRequest("public-repo-c", 2, 30, ceiling=12),
        ]
        forward = allocate_budget_envelope(cards, budget=60, reserve_percent=15)
        backward = allocate_budget_envelope(reversed(cards), budget=60, reserve_percent=15)
        self.assertEqual(forward, backward)

    def test_to_dict_is_json_serialisable(self) -> None:
        result = allocate_budget_envelope(
            [CardRequest("public-repo-a", 1, 30, ceiling=20)], budget=50, reserve_percent=20
        )
        payload = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(
            payload,
            {
                "budget": 50,
                "reserve": 10,
                "spendable": 40,
                "allocated": 20,
                "unallocated": 20,
                "headroom": 30,
                "deferred": [],
                "allocations": [
                    {
                        "card_id": "public-repo-a",
                        "priority": 1,
                        "requested": 30,
                        "granted": 20,
                        "capped": True,
                        "status": "partial",
                    }
                ],
            },
        )
        self.assertIsInstance(result.allocations[0], CardAllocation)

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(TypeError):
            allocate_budget_envelope([], budget=10.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            allocate_budget_envelope([], budget=True)
        with self.assertRaises(ValueError):
            allocate_budget_envelope([], budget=-1)
        with self.assertRaises(TypeError):
            allocate_budget_envelope([], budget=10, reserve_percent=0.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            allocate_budget_envelope([], budget=10, reserve_percent=-1)
        with self.assertRaises(ValueError):
            allocate_budget_envelope([], budget=10, reserve_percent=101)

    def test_invalid_cards_rejected(self) -> None:
        with self.assertRaises(TypeError):
            allocate_budget_envelope("cards", budget=10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            allocate_budget_envelope(None, budget=10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            allocate_budget_envelope([{"card_id": "a"}], budget=10)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            allocate_budget_envelope(
                [CardRequest("a", 1, 5), CardRequest("a", 2, 5)], budget=10
            )


if __name__ == "__main__":
    unittest.main()
