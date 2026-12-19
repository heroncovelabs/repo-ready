import unittest
from dataclasses import FrozenInstanceError

from repo_ready.api_deprecation_timeline import (
    DeprecationMilestone,
    build_deprecation_timeline,
    render_timeline_markdown,
)

TODAY = "2026-12-19"


def statuses(milestones: list[DeprecationMilestone]) -> dict[str, str]:
    return {m.name: m.status for m in milestones}


class TestBuildDeprecationTimeline(unittest.TestCase):
    def test_classifies_each_band(self) -> None:
        items = [
            {"name": "python", "version": "3.10", "eol": "2026-10-31"},
            {"name": "node", "version": "22", "eol": "2027-03-01"},
            {"name": "go", "version": "1.26", "eol": "2027-05-01"},
            {"name": "java", "version": "21", "eol": "2029-12-31"},
        ]
        timeline = build_deprecation_timeline(items, today_iso=TODAY)
        self.assertEqual(
            statuses(timeline),
            {"python": "eol", "node": "urgent", "go": "warning", "java": "healthy"},
        )
        self.assertEqual([m.days_remaining for m in timeline], [-49, 72, 133, 1108])

    def test_band_boundaries(self) -> None:
        items = [
            {"name": "today", "eol": "2026-12-19"},
            {"name": "d1", "eol": "2026-12-20"},
            {"name": "d89", "eol": "2027-03-18"},
            {"name": "d90", "eol": "2027-03-19"},
            {"name": "d179", "eol": "2027-06-16"},
            {"name": "d180", "eol": "2027-06-17"},
        ]
        timeline = build_deprecation_timeline(items, today_iso=TODAY)
        self.assertEqual([m.days_remaining for m in timeline], [0, 1, 89, 90, 179, 180])
        self.assertEqual(
            [m.status for m in timeline],
            ["eol", "urgent", "urgent", "warning", "warning", "healthy"],
        )

    def test_chronological_order_with_undated_last(self) -> None:
        items = [
            {"name": "vue", "version": "3", "eol": None},
            {"name": "b-sdk", "eol": "2027-01-01"},
            {"name": "a-sdk", "eol": "2027-01-01"},
            {"name": "old", "eol": "2020-01-01"},
        ]
        timeline = build_deprecation_timeline(items, today_iso=TODAY)
        self.assertEqual([m.name for m in timeline], ["old", "a-sdk", "b-sdk", "vue"])
        self.assertIsNone(timeline[-1].sunset)
        self.assertIsNone(timeline[-1].days_remaining)
        self.assertEqual(timeline[-1].status, "healthy")

    def test_order_independent_of_input_order(self) -> None:
        items = [
            {"name": "x", "version": "2", "eol": "2027-01-01", "source": "b"},
            {"name": "x", "version": "1", "eol": "2027-01-01", "source": "a"},
            {"name": "x", "version": "1", "eol": "2027-01-01", "source": "c"},
        ]
        forward = build_deprecation_timeline(items, today_iso=TODAY)
        backward = build_deprecation_timeline(list(reversed(items)), today_iso=TODAY)
        self.assertEqual(forward, backward)
        self.assertEqual([(m.version, m.source) for m in forward], [("1", "a"), ("1", "c"), ("2", "b")])

    def test_accepts_eol_detector_findings(self) -> None:
        finding = {
            "source": "pyproject.toml:project.requires-python",
            "kind": "runtime",
            "pinned": ">=3.9",
            "subject": "python",
            "version": "3.9",
            "cycle": "3.9",
            "eol": "2025-10-31",
            "status": "eol",
        }
        (milestone,) = build_deprecation_timeline([finding], today_iso=TODAY)
        self.assertEqual(
            milestone,
            DeprecationMilestone(
                name="python",
                version="3.9",
                sunset="2025-10-31",
                deprecated=None,
                days_remaining=-414,
                status="eol",
                source="pyproject.toml:project.requires-python",
            ),
        )

    def test_sunset_alias_and_deprecated_date(self) -> None:
        items = [
            {
                "name": " stripe-api ",
                "version": "2022-11-15",
                "sunset": "2027-02-01",
                "deprecated": "2026-06-01",
            }
        ]
        (milestone,) = build_deprecation_timeline(items, today_iso=TODAY)
        self.assertEqual(milestone.name, "stripe-api")
        self.assertEqual(milestone.sunset, "2027-02-01")
        self.assertEqual(milestone.deprecated, "2026-06-01")
        self.assertEqual(milestone.status, "urgent")

    def test_missing_optional_fields_default(self) -> None:
        (milestone,) = build_deprecation_timeline([{"name": "sdk"}], today_iso=TODAY)
        self.assertEqual(milestone.version, "")
        self.assertEqual(milestone.source, "")
        self.assertIsNone(milestone.deprecated)
        self.assertEqual(milestone.status, "healthy")

    def test_empty_input_and_generator_input(self) -> None:
        self.assertEqual(build_deprecation_timeline([], today_iso=TODAY), [])
        items = ({"name": n, "eol": "2027-01-01"} for n in ("b", "a"))
        self.assertEqual([m.name for m in build_deprecation_timeline(items, today_iso=TODAY)], ["a", "b"])

    def test_today_is_injected(self) -> None:
        items = [{"name": "node", "eol": "2026-04-30"}]
        self.assertEqual(build_deprecation_timeline(items, today_iso="2025-12-01")[0].status, "warning")
        self.assertEqual(build_deprecation_timeline(items, today_iso="2026-03-01")[0].status, "urgent")
        self.assertEqual(build_deprecation_timeline(items, today_iso="2026-05-01")[0].status, "eol")

    def test_today_iso_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            build_deprecation_timeline([], TODAY)  # type: ignore[misc]

    def test_invalid_today_raises(self) -> None:
        for bad in ("", "2026-13-01", "yesterday"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_deprecation_timeline([], today_iso=bad)

    def test_invalid_dates_raise(self) -> None:
        for item in (
            {"name": "x", "eol": "2026-02-30"},
            {"name": "x", "eol": 20270101},
            {"name": "x", "deprecated": "soon"},
        ):
            with self.subTest(item=item), self.assertRaises(ValueError):
                build_deprecation_timeline([item], today_iso=TODAY)

    def test_missing_name_raises(self) -> None:
        for item in ({"version": "1.0"}, {"name": "  "}, {"name": 3}):
            with self.subTest(item=item), self.assertRaises(ValueError):
                build_deprecation_timeline([item], today_iso=TODAY)

    def test_milestone_is_frozen(self) -> None:
        (milestone,) = build_deprecation_timeline([{"name": "x"}], today_iso=TODAY)
        with self.assertRaises(FrozenInstanceError):
            milestone.status = "eol"  # type: ignore[misc]


class TestRenderTimelineMarkdown(unittest.TestCase):
    def test_renders_summary_and_rows(self) -> None:
        items = [
            {"name": "java", "version": "21", "eol": "2029-12-31", "source": "Dockerfile:1"},
            {"name": "python", "version": "3.10", "eol": "2026-10-31", "deprecated": "2026-04-01"},
            {"name": "vue", "version": "3"},
        ]
        markdown = render_timeline_markdown(build_deprecation_timeline(items, today_iso=TODAY))
        self.assertEqual(
            markdown,
            "## Deprecation timeline\n"
            "\n"
            "EOL: 1, Urgent: 0, Warning: 0, Healthy: 2\n"
            "\n"
            "| Status | Dependency | Version | Deprecated | Sunset | Days left | Source |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| EOL | python | 3.10 | 2026-04-01 | 2026-10-31 | -49 | - |\n"
            "| Healthy | java | 21 | - | 2029-12-31 | 1108 | Dockerfile:1 |\n"
            "| Healthy | vue | 3 | - | - | - | - |\n",
        )

    def test_empty_timeline(self) -> None:
        self.assertEqual(
            render_timeline_markdown([]),
            "## Deprecation timeline\n\n_No SDK or runtime findings._\n",
        )

    def test_escapes_pipes(self) -> None:
        items = [{"name": "a|b", "version": "1", "source": "x|y"}]
        markdown = render_timeline_markdown(build_deprecation_timeline(items, today_iso=TODAY))
        self.assertIn("| Healthy | a\\|b | 1 | - | - | - | x\\|y |", markdown)

    def test_deterministic(self) -> None:
        items = [{"name": "node", "eol": "2027-01-15"}, {"name": "go", "eol": "2027-05-01"}]
        first = render_timeline_markdown(build_deprecation_timeline(items, today_iso=TODAY))
        second = render_timeline_markdown(build_deprecation_timeline(items[::-1], today_iso=TODAY))
        self.assertEqual(first, second)
        self.assertIn("Urgent: 1, Warning: 1", first)


if __name__ == "__main__":
    unittest.main()
