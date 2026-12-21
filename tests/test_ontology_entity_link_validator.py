import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.ontology_entity_link_validator import (
    LinkIssue,
    OntologyEntity,
    OntologyLink,
    Provenance,
    entity_from_mapping,
    validate_ontology,
)

NOW = datetime(2026, 6, 1, tzinfo=timezone.utc)
STAMP = "2026-05-01T12:00:00+00:00"


def entity(entity_id, kind="module", parent=None, links=(), source="public repo", recorded_at=STAMP):
    return OntologyEntity(
        entity_id=entity_id,
        kind=kind,
        provenance=Provenance(source=source, recorded_at=recorded_at),
        parent_id=parent,
        links=tuple(OntologyLink(relation, target) for relation, target in links),
    )


class TestValidOntology(unittest.TestCase):
    def test_well_formed_graph_has_no_issues(self) -> None:
        report = validate_ontology(
            [
                entity("svc", kind="service"),
                entity("svc.api", parent="svc", links=[("implements", "req-1")]),
                entity("req-1", kind="requirement", source="private repo"),
            ],
            relation_rules={"implements": ["requirement"]},
            now=NOW,
        )
        self.assertTrue(report.is_valid)
        self.assertEqual(report.entity_count, 3)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.codes(), ())

    def test_empty_ontology_is_valid(self) -> None:
        report = validate_ontology([])
        self.assertTrue(report.is_valid)
        self.assertEqual(report.entity_count, 0)


class TestReferentialIntegrity(unittest.TestCase):
    def test_duplicate_id(self) -> None:
        report = validate_ontology([entity("a"), entity("a", kind="service")])
        self.assertEqual(report.issues, (LinkIssue("a", "duplicate-id", "id is defined more than once"),))

    def test_dangling_parent(self) -> None:
        report = validate_ontology([entity("a", parent="ghost")])
        self.assertEqual(
            report.issues, (LinkIssue("a", "dangling-parent", "parent 'ghost' does not exist"),)
        )

    def test_dangling_link(self) -> None:
        report = validate_ontology([entity("a", links=[("depends_on", "ghost")])])
        self.assertEqual(
            report.issues, (LinkIssue("a", "dangling-link", "depends_on -> 'ghost' does not exist"),)
        )

    def test_link_kind_mismatch(self) -> None:
        report = validate_ontology(
            [entity("t", kind="test", links=[("verifies", "m")]), entity("m", kind="module")],
            relation_rules={"verifies": ("requirement",)},
        )
        self.assertEqual(report.codes(), ("link-kind-mismatch",))
        self.assertIn("has kind 'module'", report.issues[0].detail)
        self.assertIn("['requirement']", report.issues[0].detail)

    def test_relation_without_rule_accepts_any_kind(self) -> None:
        report = validate_ontology(
            [entity("a", links=[("mentions", "b")]), entity("b", kind="anything")],
            relation_rules={"verifies": ["requirement"]},
        )
        self.assertTrue(report.is_valid)


class TestParentCycles(unittest.TestCase):
    def test_self_parent_is_cycle(self) -> None:
        report = validate_ontology([entity("a", parent="a")])
        self.assertEqual(report.issues, (LinkIssue("a", "parent-cycle", "parent chain loops: a -> a"),))

    def test_cycle_reported_once_from_smallest_member(self) -> None:
        report = validate_ontology(
            [entity("c", parent="a"), entity("b", parent="c"), entity("a", parent="b")]
        )
        self.assertEqual(
            report.issues,
            (LinkIssue("a", "parent-cycle", "parent chain loops: a -> b -> c -> a"),),
        )

    def test_chain_leading_into_cycle_flags_only_cycle(self) -> None:
        report = validate_ontology(
            [entity("x", parent="y"), entity("y", parent="z"), entity("z", parent="y")]
        )
        self.assertEqual(
            report.issues,
            (LinkIssue("y", "parent-cycle", "parent chain loops: y -> z -> y"),),
        )

    def test_independent_cycles_both_reported(self) -> None:
        report = validate_ontology(
            [
                entity("a", parent="b"),
                entity("b", parent="a"),
                entity("p", parent="q"),
                entity("q", parent="p"),
            ]
        )
        self.assertEqual([issue.entity_id for issue in report.issues], ["a", "p"])

    def test_deep_acyclic_chain(self) -> None:
        nodes = [entity("n0")] + [entity(f"n{i}", parent=f"n{i - 1}") for i in range(1, 200)]
        self.assertTrue(validate_ontology(nodes).is_valid)


class TestProvenanceTimestamps(unittest.TestCase):
    def test_unparseable_timestamp(self) -> None:
        report = validate_ontology([entity("a", recorded_at="yesterday")])
        self.assertEqual(
            report.issues, (LinkIssue("a", "invalid-timestamp", "'yesterday' is not ISO 8601"),)
        )

    def test_naive_timestamp(self) -> None:
        report = validate_ontology([entity("a", recorded_at="2026-05-01T12:00:00")])
        self.assertEqual(report.codes(), ("invalid-timestamp",))
        self.assertIn("no UTC offset", report.issues[0].detail)

    def test_zulu_suffix_accepted(self) -> None:
        report = validate_ontology([entity("a", recorded_at="2026-05-01T12:00:00Z")], now=NOW)
        self.assertTrue(report.is_valid)

    def test_future_timestamp(self) -> None:
        future = (NOW + timedelta(seconds=1)).isoformat()
        report = validate_ontology([entity("a", recorded_at=future)], now=NOW)
        self.assertEqual(report.codes(), ("future-timestamp",))

    def test_timestamp_equal_to_now_is_valid(self) -> None:
        report = validate_ontology([entity("a", recorded_at=NOW.isoformat())], now=NOW)
        self.assertTrue(report.is_valid)

    def test_future_check_skipped_without_now(self) -> None:
        report = validate_ontology([entity("a", recorded_at="2999-01-01T00:00:00+00:00")])
        self.assertTrue(report.is_valid)

    def test_offset_timestamps_compared_in_utc(self) -> None:
        # 01:30+02:00 is 23:30 UTC the previous day, i.e. before NOW.
        report = validate_ontology([entity("a", recorded_at="2026-06-01T01:30:00+02:00")], now=NOW)
        self.assertTrue(report.is_valid)

    def test_naive_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_ontology([], now=datetime(2026, 1, 1))


class TestDeterminism(unittest.TestCase):
    def test_report_independent_of_input_order(self) -> None:
        nodes = [
            entity("b", parent="ghost", recorded_at="bad"),
            entity("a", links=[("uses", "missing")]),
            entity("c", parent="d"),
            entity("d", parent="c"),
        ]
        forward = validate_ontology(nodes, now=NOW)
        backward = validate_ontology(list(reversed(nodes)), now=NOW)
        self.assertEqual(forward, backward)
        self.assertEqual(
            [(issue.entity_id, issue.code) for issue in forward.issues],
            [
                ("a", "dangling-link"),
                ("b", "dangling-parent"),
                ("b", "invalid-timestamp"),
                ("c", "parent-cycle"),
            ],
        )


class TestInvalidInput(unittest.TestCase):
    def test_empty_entity_id(self) -> None:
        with self.assertRaises(ValueError):
            entity("  ")

    def test_non_string_kind(self) -> None:
        with self.assertRaises(TypeError):
            entity("a", kind=3)

    def test_empty_parent(self) -> None:
        with self.assertRaises(ValueError):
            entity("a", parent="")

    def test_unknown_provenance_source(self) -> None:
        with self.assertRaises(ValueError):
            Provenance(source="somewhere", recorded_at=STAMP)

    def test_non_string_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            Provenance(source="public repo", recorded_at=1700000000)

    def test_links_must_be_tuple_of_links(self) -> None:
        with self.assertRaises(TypeError):
            OntologyEntity("a", "module", Provenance("public repo", STAMP), links=[("uses", "b")])

    def test_empty_link_target(self) -> None:
        with self.assertRaises(ValueError):
            OntologyLink("uses", "")

    def test_non_entity_in_input(self) -> None:
        with self.assertRaises(TypeError):
            validate_ontology([{"id": "a"}])

    def test_rule_kinds_as_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            validate_ontology([], relation_rules={"verifies": "requirement"})

    def test_rule_with_empty_kind(self) -> None:
        with self.assertRaises(ValueError):
            validate_ontology([], relation_rules={"verifies": [""]})


class TestEntityFromMapping(unittest.TestCase):
    def test_full_record(self) -> None:
        built = entity_from_mapping(
            {
                "id": "svc.api",
                "kind": "module",
                "parent": "svc",
                "links": [{"relation": "implements", "target": "req-1"}],
                "provenance": {"source": "private repo", "recorded_at": STAMP},
            }
        )
        self.assertEqual(
            built,
            entity("svc.api", parent="svc", links=[("implements", "req-1")], source="private repo"),
        )

    def test_minimal_record(self) -> None:
        built = entity_from_mapping(
            {"id": "a", "kind": "module", "provenance": {"source": "public repo", "recorded_at": STAMP}}
        )
        self.assertIsNone(built.parent_id)
        self.assertEqual(built.links, ())

    def test_non_mapping_record(self) -> None:
        with self.assertRaises(TypeError):
            entity_from_mapping(["a"])

    def test_missing_provenance(self) -> None:
        with self.assertRaises(TypeError):
            entity_from_mapping({"id": "a", "kind": "module"})

    def test_missing_id(self) -> None:
        with self.assertRaises(TypeError):
            entity_from_mapping({"kind": "module", "provenance": {"source": "public repo", "recorded_at": STAMP}})

    def test_links_as_string(self) -> None:
        with self.assertRaises(TypeError):
            entity_from_mapping(
                {
                    "id": "a",
                    "kind": "module",
                    "links": "b",
                    "provenance": {"source": "public repo", "recorded_at": STAMP},
                }
            )

    def test_link_not_mapping(self) -> None:
        with self.assertRaises(TypeError):
            entity_from_mapping(
                {
                    "id": "a",
                    "kind": "module",
                    "links": [("uses", "b")],
                    "provenance": {"source": "public repo", "recorded_at": STAMP},
                }
            )


if __name__ == "__main__":
    unittest.main()
