import unittest
from dataclasses import FrozenInstanceError

from repo_ready.ontology_utils_decision_supersession_graph import (
    DecisionRecord,
    SupersessionEdge,
    active_at,
    build_supersession_graph,
    render_active_markdown,
    resolve_active,
)

RECORDS = [
    {"id": "D3", "title": "Gate merges on Graded checks", "decided_on": "2026-03-01",
     "supersedes": ["D1"]},
    {"id": "D1", "title": "Run checks in the public repo", "decided_on": "2026-01-10"},
    {"id": "D2", "title": "Mirror results to the private repo", "decided_on": "2026-02-01",
     "scope": "private repo"},
    {"id": "D4", "title": "Split check and mirror policy", "decided_on": "2026-04-15",
     "supersedes": ["D3", "D2"]},
    {"id": "D5", "title": "Mirror only Graded summaries", "decided_on": "2026-04-15",
     "supersedes": ["D2"], "scope": "private repo"},
]


def ids(records: tuple[DecisionRecord, ...]) -> list[str]:
    return [r.decision_id for r in records]


class TestBuildSupersessionGraph(unittest.TestCase):
    def test_orders_records_chronologically_then_by_id(self) -> None:
        graph = build_supersession_graph(RECORDS)
        self.assertEqual(ids(graph.records), ["D1", "D2", "D3", "D4", "D5"])

    def test_edges_take_successor_date(self) -> None:
        graph = build_supersession_graph(RECORDS)
        self.assertEqual(
            graph.edges,
            (
                SupersessionEdge("D1", "D3", "2026-03-01"),
                SupersessionEdge("D2", "D4", "2026-04-15"),
                SupersessionEdge("D2", "D5", "2026-04-15"),
                SupersessionEdge("D3", "D4", "2026-04-15"),
            ),
        )

    def test_record_fields_are_normalised(self) -> None:
        graph = build_supersession_graph(
            [
                {"id": " A ", "title": " First ", "decided_on": "2026-01-01"},
                {"id": "B", "title": "Second", "decided_on": "2026-01-02",
                 "supersedes": ["A", "A"]},
            ]
        )
        self.assertEqual(graph.record("A"), DecisionRecord("A", "First", "2026-01-01"))
        self.assertEqual(graph.record("B").supersedes, ("A",))
        self.assertEqual(graph.record("B").scope, "public repo")

    def test_is_deterministic_across_input_order(self) -> None:
        self.assertEqual(
            build_supersession_graph(RECORDS),
            build_supersession_graph(list(reversed(RECORDS))),
        )

    def test_records_are_frozen(self) -> None:
        graph = build_supersession_graph(RECORDS)
        with self.assertRaises(FrozenInstanceError):
            graph.records[0].title = "changed"  # type: ignore[misc]

    def test_empty_input(self) -> None:
        graph = build_supersession_graph([])
        self.assertEqual((graph.records, graph.edges), ((), ()))
        self.assertEqual(active_at(graph, "2026-01-01"), ())

    def test_same_day_supersession_is_allowed(self) -> None:
        graph = build_supersession_graph(
            [
                {"id": "A", "title": "a", "decided_on": "2026-05-01"},
                {"id": "B", "title": "b", "decided_on": "2026-05-01", "supersedes": ["A"]},
            ]
        )
        self.assertEqual(ids(active_at(graph, "2026-05-01")), ["B"])

    def test_unknown_record_lookup(self) -> None:
        graph = build_supersession_graph(RECORDS)
        with self.assertRaises(KeyError):
            graph.record("D9")


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, items: list, message: str) -> None:
        with self.assertRaisesRegex(ValueError, message):
            build_supersession_graph(items)

    def test_non_mapping_record(self) -> None:
        self.assert_invalid(["D1"], "must be a mapping")

    def test_missing_or_blank_fields(self) -> None:
        self.assert_invalid([{"title": "t", "decided_on": "2026-01-01"}], "id must be")
        self.assert_invalid([{"id": "A", "title": " ", "decided_on": "2026-01-01"}],
                            "title must be")
        self.assert_invalid([{"id": "A", "title": "t"}], "decided_on must be")

    def test_bad_dates(self) -> None:
        self.assert_invalid([{"id": "A", "title": "t", "decided_on": "2026-13-01"}],
                            "not a valid ISO date")
        self.assert_invalid([{"id": "A", "title": "t", "decided_on": 20260101}],
                            "must be an ISO date string")

    def test_duplicate_ids(self) -> None:
        record = {"id": "A", "title": "t", "decided_on": "2026-01-01"}
        self.assert_invalid([record, dict(record)], "duplicate decision id: A")

    def test_bad_supersedes(self) -> None:
        base = {"id": "A", "title": "t", "decided_on": "2026-01-01"}
        self.assert_invalid([{**base, "supersedes": "B"}], "must be a list")
        self.assert_invalid([{**base, "supersedes": 3}], "must be a list")
        self.assert_invalid([{**base, "supersedes": [""]}], "invalid id")
        self.assert_invalid([{**base, "supersedes": ["A"]}], "cannot supersede itself")
        self.assert_invalid([{**base, "supersedes": ["Z"]}], "unknown decision Z")

    def test_bad_scope(self) -> None:
        self.assert_invalid(
            [{"id": "A", "title": "t", "decided_on": "2026-01-01", "scope": "shared"}],
            "scope must be one of",
        )

    def test_successor_cannot_predate_target(self) -> None:
        self.assert_invalid(
            [
                {"id": "A", "title": "a", "decided_on": "2026-02-01"},
                {"id": "B", "title": "b", "decided_on": "2026-01-01", "supersedes": ["A"]},
            ],
            "B \\(2026-01-01\\) predates A",
        )

    def test_cycle_is_rejected(self) -> None:
        self.assert_invalid(
            [
                {"id": "A", "title": "a", "decided_on": "2026-01-01", "supersedes": ["B"]},
                {"id": "B", "title": "b", "decided_on": "2026-01-01", "supersedes": ["A"]},
            ],
            "supersession cycle",
        )

    def test_bad_query_date(self) -> None:
        graph = build_supersession_graph(RECORDS)
        with self.assertRaisesRegex(ValueError, "on_iso"):
            active_at(graph, "yesterday")
        with self.assertRaisesRegex(ValueError, "on_iso"):
            resolve_active(graph, "D1", "")
        with self.assertRaisesRegex(ValueError, "on_iso"):
            render_active_markdown(graph, None)  # type: ignore[arg-type]


class TestActiveAt(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_supersession_graph(RECORDS)

    def test_before_any_decision(self) -> None:
        self.assertEqual(active_at(self.graph, "2025-12-31"), ())

    def test_timeline(self) -> None:
        expected = {
            "2026-01-10": ["D1"],
            "2026-02-01": ["D1", "D2"],
            "2026-02-28": ["D1", "D2"],
            "2026-03-01": ["D2", "D3"],
            "2026-04-14": ["D2", "D3"],
            "2026-04-15": ["D4", "D5"],
            "2027-01-01": ["D4", "D5"],
        }
        for on, want in expected.items():
            with self.subTest(on=on):
                self.assertEqual(ids(active_at(self.graph, on)), want)


class TestResolveActive(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_supersession_graph(RECORDS)

    def test_active_decision_resolves_to_itself(self) -> None:
        self.assertEqual(ids(resolve_active(self.graph, "D1", "2026-02-15")), ["D1"])

    def test_follows_single_edge(self) -> None:
        self.assertEqual(ids(resolve_active(self.graph, "D1", "2026-03-01")), ["D3"])

    def test_follows_transitive_edges(self) -> None:
        self.assertEqual(ids(resolve_active(self.graph, "D1", "2026-05-01")), ["D4"])

    def test_multiple_successors(self) -> None:
        self.assertEqual(ids(resolve_active(self.graph, "D2", "2026-05-01")), ["D4", "D5"])

    def test_not_yet_decided(self) -> None:
        self.assertEqual(resolve_active(self.graph, "D4", "2026-01-01"), ())

    def test_unknown_decision(self) -> None:
        with self.assertRaises(KeyError):
            resolve_active(self.graph, "D9", "2026-01-01")


class TestRenderActiveMarkdown(unittest.TestCase):
    def test_renders_table_with_signature(self) -> None:
        graph = build_supersession_graph(RECORDS)
        self.assertEqual(
            render_active_markdown(graph, "2026-04-15"),
            "\n".join(
                [
                    "## Decisions active on 2026-04-15",
                    "",
                    "| Decision | Title | Decided on | Scope | Supersedes |",
                    "| --- | --- | --- | --- | --- |",
                    "| D4 | Split check and mirror policy | 2026-04-15 | public repo "
                    "| D2, D3 |",
                    "| D5 | Mirror only Graded summaries | 2026-04-15 | private repo "
                    "| D2 |",
                    "",
                    "— The Ormas team",
                    "",
                ]
            ),
        )

    def test_empty_table(self) -> None:
        graph = build_supersession_graph(RECORDS)
        text = render_active_markdown(graph, "2025-01-01")
        self.assertTrue(text.startswith("## Decisions active on 2025-01-01"))
        self.assertNotIn("| D1 |", text)
        self.assertTrue(text.endswith("| --- | --- | --- | --- | --- |\n\n— The Ormas team\n"))


if __name__ == "__main__":
    unittest.main()
