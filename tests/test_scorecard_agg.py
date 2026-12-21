import dataclasses
import unittest

from repo_ready.scorecard_agg import (
    FunnelScorecard,
    NumericSummary,
    aggregate_ledger_records,
    render_scorecard_markdown,
)


def ledger() -> list[dict]:
    return [
        {"status": "accepted", "settled_cost": 1.0, "wall_time_s": 30},
        {"status": "accepted", "settled_cost": 3.0, "wall_time_s": 90},
        {"status": "rejected", "miss_class": "tests_failed", "settled_cost": 2.0, "wall_time_s": 60},
        {"status": "timeout", "miss_class": "timeout", "settled_cost": 0.5, "wall_time_s": 120},
        {"status": "rejected", "miss_class": "Tests_Failed", "wall_time_s": 10},
    ]


class TestAggregate(unittest.TestCase):
    def test_normal_ledger(self) -> None:
        card = aggregate_ledger_records(ledger())
        self.assertEqual(card.total_records, 5)
        self.assertEqual(card.malformed_records, 0)
        self.assertEqual(card.accepted, 2)
        self.assertEqual(card.missed, 3)
        self.assertAlmostEqual(card.acceptance_rate, 0.4)
        self.assertEqual(
            card.settled_cost,
            NumericSummary(count=4, total=6.5, mean=1.625, p50=1.5, minimum=0.5, maximum=3.0),
        )
        self.assertEqual(
            card.wall_time_s,
            NumericSummary(count=5, total=310.0, mean=62.0, p50=60.0, minimum=10.0, maximum=120.0),
        )
        self.assertEqual(card.miss_classes, (("tests_failed", 2), ("timeout", 1)))

    def test_empty_input(self) -> None:
        card = aggregate_ledger_records([])
        self.assertEqual(card, FunnelScorecard())
        self.assertIsNone(card.acceptance_rate)
        self.assertIsNone(card.settled_cost.p50)

    def test_status_is_case_and_whitespace_insensitive(self) -> None:
        card = aggregate_ledger_records([{"status": " ACCEPTED "}, {"status": True}, {}])
        self.assertEqual((card.accepted, card.missed), (1, 2))
        self.assertEqual(card.miss_classes, (("unclassified", 2),))

    def test_malformed_records_are_skipped(self) -> None:
        card = aggregate_ledger_records([None, "accepted", 3, ["status"], {"status": "accepted"}])
        self.assertEqual(card.malformed_records, 4)
        self.assertEqual(card.total_records, 1)
        self.assertEqual(card.acceptance_rate, 1.0)

    def test_only_malformed_records(self) -> None:
        card = aggregate_ledger_records([None, 1])
        self.assertEqual(card.total_records, 0)
        self.assertEqual(card.malformed_records, 2)
        self.assertIsNone(card.acceptance_rate)

    def test_invalid_numeric_values_are_ignored(self) -> None:
        bad = ["1.5", None, True, -1, float("nan"), float("inf"), [1]]
        records = [{"status": "accepted", "settled_cost": v, "wall_time_s": v} for v in bad]
        records.append({"status": "accepted", "settled_cost": 0, "wall_time_s": 0.0})
        card = aggregate_ledger_records(records)
        self.assertEqual(card.settled_cost, NumericSummary(1, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(card.wall_time_s.count, 1)
        self.assertEqual(card.total_records, len(bad) + 1)

    def test_single_sample_and_even_median(self) -> None:
        one = aggregate_ledger_records([{"settled_cost": 7}])
        self.assertEqual(one.settled_cost.p50, 7.0)
        even = aggregate_ledger_records([{"wall_time_s": t} for t in (4, 1, 3, 2)])
        self.assertEqual(even.wall_time_s.p50, 2.5)

    def test_miss_class_labels_are_normalized(self) -> None:
        records = [
            {"miss_class": "Scope Violation"},
            {"miss_class": "   "},
            {"miss_class": 42},
            {"miss_class": "line1\nline2 | <script>"},
            {"miss_class": "x" * 200},
            {"status": "accepted", "miss_class": "ignored"},
        ]
        card = aggregate_ledger_records(records)
        self.assertEqual(
            card.miss_classes,
            (("unclassified", 2), ("unrecognized", 2), ("scope_violation", 1)),
        )

    def test_unrelated_fields_are_never_read(self) -> None:
        token = "ghp_" + "Ab1" * 12
        card = aggregate_ledger_records([{"status": "accepted", "api_token": token, "note": token}])
        self.assertNotIn(token, repr(card))
        self.assertNotIn(token, render_scorecard_markdown(card))

    def test_order_independent_and_deterministic(self) -> None:
        records = ledger() + [{"settled_cost": 0.1}, {"settled_cost": 0.2}, {"settled_cost": 0.3}]
        forward = aggregate_ledger_records(records)
        backward = aggregate_ledger_records(list(reversed(records)))
        self.assertEqual(forward, backward)
        self.assertEqual(render_scorecard_markdown(forward), render_scorecard_markdown(backward))

    def test_accepts_tuple_and_rejects_non_sequences(self) -> None:
        self.assertEqual(aggregate_ledger_records(tuple(ledger())), aggregate_ledger_records(ledger()))
        for bad in (None, "accepted", b"x", {"status": "accepted"}, 5, iter([])):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                aggregate_ledger_records(bad)  # type: ignore[arg-type]

    def test_scorecard_is_frozen(self) -> None:
        card = aggregate_ledger_records(ledger())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            card.accepted = 0  # type: ignore[misc]


class TestRender(unittest.TestCase):
    def test_render_full_scorecard(self) -> None:
        text = render_scorecard_markdown(aggregate_ledger_records(ledger()))
        self.assertEqual(
            text,
            "## Funnel scorecard\n"
            "\n"
            "| Metric | Value |\n"
            "| --- | --- |\n"
            "| Records | 5 |\n"
            "| Malformed records skipped | 0 |\n"
            "| Accepted | 2 |\n"
            "| Missed | 3 |\n"
            "| Acceptance rate | 40.0% |\n"
            "\n"
            "### Settled cost\n"
            "\n"
            "| Samples | Total | Average | p50 |\n"
            "| ---: | ---: | ---: | ---: |\n"
            "| 4 | 6.5000 | 1.6250 | 1.5000 |\n"
            "\n"
            "### Wall time (s)\n"
            "\n"
            "| Samples | Total | Average | p50 | Min | Max |\n"
            "| ---: | ---: | ---: | ---: | ---: | ---: |\n"
            "| 5 | 310.0000 | 62.0000 | 60.0000 | 10.0000 | 120.0000 |\n"
            "\n"
            "### Miss classes\n"
            "\n"
            "| Class | Count | Share of misses |\n"
            "| --- | ---: | ---: |\n"
            "| `tests_failed` | 2 | 66.7% |\n"
            "| `timeout` | 1 | 33.3% |\n",
        )

    def test_render_empty_scorecard(self) -> None:
        text = render_scorecard_markdown(aggregate_ledger_records([]))
        self.assertIn("| Acceptance rate | n/a |", text)
        self.assertIn("| 0 | 0.0000 | n/a | n/a |", text)
        self.assertIn("| 0 | 0.0000 | n/a | n/a | n/a | n/a |", text)
        self.assertTrue(text.endswith("_No misses._\n"))

    def test_render_rejects_non_scorecard(self) -> None:
        for bad in (None, {}, "scorecard"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                render_scorecard_markdown(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
