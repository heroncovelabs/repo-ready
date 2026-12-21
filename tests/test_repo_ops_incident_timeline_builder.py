import unittest
from dataclasses import FrozenInstanceError

from repo_ready.repo_ops_incident_timeline_builder import (
    TimelineEvent,
    build_incident_timeline,
    render_timeline_markdown,
)

SOURCES = {
    "deploy": [
        {"timestamp": "2026-12-19T10:05:00Z", "message": "Rollout started", "repo": "private repo"},
        {"timestamp": "2026-12-19T10:20:00Z", "message": "Rollback done", "severity": "warning"},
    ],
    "ci": [
        {"timestamp": "2026-12-19T10:00:00Z", "message": "Graded build passed", "repo": "public repo"},
        {"timestamp": "2026-12-19T10:10:00Z", "message": "Health check failed", "severity": "critical"},
    ],
}


def messages(events: list[TimelineEvent]) -> list[str]:
    return [e.message for e in events]


class TestBuildIncidentTimeline(unittest.TestCase):
    def test_merges_sources_chronologically(self) -> None:
        timeline = build_incident_timeline(SOURCES)
        self.assertEqual(
            messages(timeline),
            ["Graded build passed", "Rollout started", "Health check failed", "Rollback done"],
        )
        self.assertEqual([e.source for e in timeline], ["ci", "deploy", "ci", "deploy"])
        self.assertEqual(timeline[0].repo, "public repo")
        self.assertEqual(timeline[1].repo, "private repo")
        self.assertEqual(timeline[1].severity, "info")

    def test_normalises_offsets_and_naive_timestamps_to_utc(self) -> None:
        timeline = build_incident_timeline(
            {
                "a": [{"timestamp": "2026-12-19T12:00:00+02:00", "message": "offset"}],
                "b": [{"timestamp": "2026-12-19T09:30:00", "message": "naive"}],
            }
        )
        self.assertEqual(messages(timeline), ["naive", "offset"])
        self.assertEqual(
            [e.timestamp for e in timeline], ["2026-12-19T09:30:00Z", "2026-12-19T10:00:00Z"]
        )

    def test_ties_break_by_source_then_position(self) -> None:
        stamp = "2026-12-19T10:00:00Z"
        sources = {
            "zeta": [{"timestamp": stamp, "message": "z0"}],
            "alpha": [
                {"timestamp": stamp, "message": "a0"},
                {"timestamp": stamp, "message": "a1"},
            ],
        }
        timeline = build_incident_timeline(sources)
        self.assertEqual(messages(timeline), ["a0", "a1", "z0"])
        self.assertEqual([e.index for e in timeline], [0, 1, 0])

    def test_is_deterministic_regardless_of_source_order(self) -> None:
        reordered = dict(reversed(list(SOURCES.items())))
        self.assertEqual(build_incident_timeline(SOURCES), build_incident_timeline(reordered))

    def test_strips_text_fields(self) -> None:
        timeline = build_incident_timeline(
            {" ci ": [{"timestamp": " 2026-12-19T10:00:00Z ", "message": "  done  "}]}
        )
        self.assertEqual(timeline[0].source, "ci")
        self.assertEqual(timeline[0].message, "done")

    def test_empty_inputs(self) -> None:
        self.assertEqual(build_incident_timeline({}), [])
        self.assertEqual(build_incident_timeline({"ci": []}), [])

    def test_events_are_frozen(self) -> None:
        event = build_incident_timeline(SOURCES)[0]
        with self.assertRaises(FrozenInstanceError):
            event.message = "changed"  # type: ignore[misc]

    def test_rejects_invalid_input(self) -> None:
        good = {"timestamp": "2026-12-19T10:00:00Z", "message": "ok"}
        cases = {
            "not a mapping": [good],
            "empty source": {"": [good]},
            "non-string source": {1: [good]},
            "string events": {"ci": "oops"},
            "event not a mapping": {"ci": ["oops"]},
            "missing timestamp": {"ci": [{"message": "ok"}]},
            "bad timestamp": {"ci": [{"timestamp": "yesterday", "message": "ok"}]},
            "numeric timestamp": {"ci": [{"timestamp": 1700000000, "message": "ok"}]},
            "missing message": {"ci": [{"timestamp": "2026-12-19T10:00:00Z"}]},
            "blank message": {"ci": [{**good, "message": "   "}]},
            "bad severity": {"ci": [{**good, "severity": "fatal"}]},
            "bad repo": {"ci": [{**good, "repo": "shared repo"}]},
        }
        for label, sources in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                build_incident_timeline(sources)  # type: ignore[arg-type]

    def test_error_names_source_and_position(self) -> None:
        with self.assertRaisesRegex(ValueError, r"deploy\[1\]"):
            build_incident_timeline(
                {
                    "deploy": [
                        {"timestamp": "2026-12-19T10:00:00Z", "message": "ok"},
                        {"timestamp": "bad", "message": "broken"},
                    ]
                }
            )


class TestRenderTimelineMarkdown(unittest.TestCase):
    def test_renders_table_counts_and_signature(self) -> None:
        text = render_timeline_markdown(build_incident_timeline(SOURCES))
        lines = text.splitlines()
        self.assertEqual(lines[0], "## Incident timeline")
        self.assertEqual(lines[2], "info: 2, warning: 1, error: 0, critical: 1")
        self.assertIn(
            "| 2026-12-19T10:00:00Z | info | ci | public repo | Graded build passed |", lines
        )
        self.assertIn("| 2026-12-19T10:20:00Z | warning | deploy | - | Rollback done |", lines)
        self.assertEqual(lines[-1], "_The Ormas team_")
        self.assertTrue(text.endswith("\n"))

    def test_escapes_pipes(self) -> None:
        events = build_incident_timeline(
            {"ci": [{"timestamp": "2026-12-19T10:00:00Z", "message": "a | b"}]}
        )
        self.assertIn("a \\| b", render_timeline_markdown(events))

    def test_empty_timeline_and_custom_title(self) -> None:
        text = render_timeline_markdown([], title="Outage review")
        self.assertEqual(
            text, "## Outage review\n\n_No operational events recorded._\n\n_The Ormas team_\n"
        )


if __name__ == "__main__":
    unittest.main()
