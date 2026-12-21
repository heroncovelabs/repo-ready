import unittest
from decimal import Decimal

from repo_ready.harness_eval_eval_leaderboard_renderer import (
    SIGNATURE,
    HarnessRun,
    LeaderboardRow,
    LeaderboardTable,
    anonymous_label,
    build_leaderboard,
    render_leaderboard_markdown,
)


def run(**overrides: object) -> HarnessRun:
    values: dict[str, object] = {
        "harness_id": "harness-one",
        "visibility": "public",
        "accepted": True,
        "wall_time_s": "100",
        "cost": "2",
    }
    values.update(overrides)
    return HarnessRun(**values)


def sample_runs() -> list[HarnessRun]:
    return [
        run(harness_id="beta", visibility="public", accepted=True, wall_time_s=100, cost="4"),
        run(harness_id="beta", visibility="private", accepted=True, wall_time_s=300, cost="4"),
        run(harness_id="alpha", visibility="public", accepted=True, wall_time_s=50, cost="2"),
        run(harness_id="alpha", visibility="public", accepted=False, wall_time_s=70, cost="2"),
        run(harness_id="alpha", visibility="private", accepted=True, wall_time_s=90, cost="2"),
    ]


class TestHarnessRun(unittest.TestCase):
    def test_normalizes_numbers_to_decimal(self) -> None:
        r = run(wall_time_s=12, cost=Decimal("0.50"))
        self.assertEqual(r.wall_time_s, Decimal("12"))
        self.assertIsInstance(r.wall_time_s, Decimal)
        self.assertEqual(r.cost, Decimal("0.50"))

    def test_rejects_float_and_bool_numbers(self) -> None:
        with self.assertRaises(TypeError):
            run(wall_time_s=1.5)
        with self.assertRaises(TypeError):
            run(cost=True)

    def test_rejects_invalid_numbers(self) -> None:
        for bad in ("abc", "NaN", "Infinity", "-1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run(cost=bad)

    def test_rejects_bad_identifier(self) -> None:
        with self.assertRaises(ValueError):
            run(harness_id="  ")
        with self.assertRaises(TypeError):
            run(harness_id=7)

    def test_rejects_unknown_visibility(self) -> None:
        with self.assertRaises(ValueError):
            run(visibility="internal")
        with self.assertRaises(TypeError):
            run(visibility=None)

    def test_rejects_non_bool_accepted(self) -> None:
        with self.assertRaises(TypeError):
            run(accepted=1)


class TestAnonymousLabel(unittest.TestCase):
    def test_letter_sequence(self) -> None:
        self.assertEqual(anonymous_label(0), "Harness A")
        self.assertEqual(anonymous_label(25), "Harness Z")
        self.assertEqual(anonymous_label(26), "Harness AA")
        self.assertEqual(anonymous_label(27), "Harness AB")
        self.assertEqual(anonymous_label(701), "Harness ZZ")
        self.assertEqual(anonymous_label(702), "Harness AAA")

    def test_rejects_invalid_index(self) -> None:
        with self.assertRaises(ValueError):
            anonymous_label(-1)
        with self.assertRaises(TypeError):
            anonymous_label(True)


class TestBuildLeaderboard(unittest.TestCase):
    def test_tables_per_scope(self) -> None:
        tables = build_leaderboard(sample_runs())
        self.assertEqual(
            [t.title for t in tables],
            ["All Graded runs", "Public repo runs", "Private repo runs"],
        )

    def test_overall_metrics_and_ranking(self) -> None:
        overall = build_leaderboard(sample_runs())[0]
        self.assertEqual(
            overall.rows,
            (
                LeaderboardRow(1, "Harness B", 2, 2, Decimal("1.0000"), Decimal("200.0"),
                               Decimal("2.00")),
                LeaderboardRow(2, "Harness A", 3, 2, Decimal("0.6667"), Decimal("70.0"),
                               Decimal("1.00")),
            ),
        )

    def test_labels_are_consistent_across_tables(self) -> None:
        tables = build_leaderboard(sample_runs())
        private = tables[2]
        self.assertEqual([r.label for r in private.rows], ["Harness A", "Harness B"])
        self.assertEqual(private.rows[0].median_wall_time_s, Decimal("90.0"))

    def test_omits_scope_without_runs(self) -> None:
        tables = build_leaderboard([run(visibility="private")])
        self.assertEqual([t.title for t in tables], ["All Graded runs", "Private repo runs"])

    def test_even_count_median(self) -> None:
        rows = build_leaderboard(
            [run(wall_time_s="10"), run(wall_time_s="25")]
        )[0].rows
        self.assertEqual(rows[0].median_wall_time_s, Decimal("17.5"))

    def test_ties_break_on_wall_time_then_cost_then_label(self) -> None:
        tables = build_leaderboard(
            [
                run(harness_id="z", wall_time_s=10, cost="3"),
                run(harness_id="y", wall_time_s=10, cost="1"),
                run(harness_id="x", wall_time_s=5, cost="9"),
                run(harness_id="w", wall_time_s=10, cost="1"),
            ]
        )
        self.assertEqual(
            [r.label for r in tables[0].rows],
            ["Harness B", "Harness A", "Harness C", "Harness D"],
        )
        self.assertEqual([r.rank for r in tables[0].rows], [1, 2, 3, 4])

    def test_zero_cost_baseline_gives_no_index(self) -> None:
        rows = build_leaderboard(
            [run(harness_id="a", cost="0"), run(harness_id="b", cost="5")]
        )[0].rows
        self.assertTrue(all(r.cost_index is None for r in rows))

    def test_is_deterministic_regardless_of_input_order(self) -> None:
        runs = sample_runs()
        self.assertEqual(build_leaderboard(runs), build_leaderboard(reversed(runs)))

    def test_rejects_empty_and_wrong_items(self) -> None:
        with self.assertRaises(ValueError):
            build_leaderboard([])
        with self.assertRaises(TypeError):
            build_leaderboard([{"harness_id": "a"}])


class TestRenderMarkdown(unittest.TestCase):
    def test_full_report(self) -> None:
        text = render_leaderboard_markdown(build_leaderboard(sample_runs()))
        expected = "\n".join(
            [
                "# Graded harness leaderboard",
                "",
                "Harnesses are anonymized. Cost index is mean cost per run relative to "
                "the cheapest harness in the same table (1.00 = cheapest).",
                "",
                "## All Graded runs",
                "",
                "| Rank | Harness | Runs | Accepted | Acceptance rate "
                "| Median wall time (s) | Cost index |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
                "| 1 | Harness B | 2 | 2 | 100.0% | 200.0 | 2.00 |",
                "| 2 | Harness A | 3 | 2 | 66.7% | 70.0 | 1.00 |",
                "",
                "## Public repo runs",
                "",
                "| Rank | Harness | Runs | Accepted | Acceptance rate "
                "| Median wall time (s) | Cost index |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
                "| 1 | Harness B | 1 | 1 | 100.0% | 100.0 | 2.00 |",
                "| 2 | Harness A | 2 | 1 | 50.0% | 60.0 | 1.00 |",
                "",
                "## Private repo runs",
                "",
                "| Rank | Harness | Runs | Accepted | Acceptance rate "
                "| Median wall time (s) | Cost index |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
                "| 1 | Harness A | 1 | 1 | 100.0% | 90.0 | 1.00 |",
                "| 2 | Harness B | 1 | 1 | 100.0% | 300.0 | 2.00 |",
                "",
                "— The Ormas team",
                "",
            ]
        )
        self.assertEqual(text, expected)

    def test_hides_raw_harness_identifiers(self) -> None:
        text = render_leaderboard_markdown(
            build_leaderboard([run(harness_id="secret-internal-harness")])
        )
        self.assertNotIn("secret-internal-harness", text)
        self.assertIn("Harness A", text)

    def test_renders_missing_cost_index(self) -> None:
        text = render_leaderboard_markdown(build_leaderboard([run(cost="0")]))
        self.assertIn("| 1 | Harness A | 1 | 1 | 100.0% | 100.0 | n/a |", text)

    def test_signed_by_team(self) -> None:
        self.assertEqual(SIGNATURE, "The Ormas team")
        text = render_leaderboard_markdown([LeaderboardTable("All Graded runs", ())])
        self.assertTrue(text.endswith("— The Ormas team\n"))

    def test_rejects_no_tables(self) -> None:
        with self.assertRaises(ValueError):
            render_leaderboard_markdown([])


if __name__ == "__main__":
    unittest.main()
