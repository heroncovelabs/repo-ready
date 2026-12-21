import copy
import unittest

from repo_ready.ontology_utils_export_redaction_policy import (
    DEFAULT_POLICY,
    RedactionPolicy,
    RedactionResult,
    redact_ontology_export,
)

TENANT = "tenant-public-repo"
OTHER_TENANT = "tenant-private-repo"
LEASE = "hunter2"


def sample_export() -> dict:
    return {
        "tenant_id": TENANT,
        "ontology": {
            "name": "Graded catalog",
            "classes": [
                {"id": "c1", "label": "Public repo", "trace_id": "t-1", "_shard_hint": 3},
                {"id": "c2", "label": "Private repo", "tenant_id": TENANT, "worker_id": "w-9"},
                {"id": "c3", "label": "Foreign", "tenant_id": OTHER_TENANT},
            ],
            "Internal-Notes": "ops only",
        },
        "artifacts": [{"id": "a1", "description": "Customer schema", "tags": ["graded", None, 1.5, True]}],
        "lease_token": LEASE,
        "ops_queue_depth": 4,
    }


class TestRedactOntologyExport(unittest.TestCase):
    def test_strips_internal_fields_and_preserves_customer_artifacts(self) -> None:
        result = redact_ontology_export(sample_export(), TENANT)
        self.assertEqual(
            result.export,
            {
                "tenant_id": TENANT,
                "ontology": {
                    "name": "Graded catalog",
                    "classes": [
                        {"id": "c1", "label": "Public repo"},
                        {"id": "c2", "label": "Private repo", "tenant_id": TENANT},
                    ],
                },
                "artifacts": [{"id": "a1", "description": "Customer schema", "tags": ["graded", None, 1.5, True]}],
            },
        )

    def test_reports_sorted_json_pointers(self) -> None:
        result = redact_ontology_export(sample_export(), TENANT)
        self.assertEqual(
            result.removed_fields,
            (
                "/lease_token",
                "/ontology/Internal-Notes",
                "/ontology/classes/0/_shard_hint",
                "/ontology/classes/0/trace_id",
                "/ontology/classes/1/worker_id",
                "/ops_queue_depth",
            ),
        )
        self.assertEqual(result.dropped_foreign, ("/ontology/classes/2",))
        self.assertTrue(result.changed)

    def test_does_not_mutate_input_and_is_deterministic(self) -> None:
        export = sample_export()
        snapshot = copy.deepcopy(export)
        first = redact_ontology_export(export, TENANT)
        second = redact_ontology_export(export, TENANT)
        self.assertEqual(export, snapshot)
        self.assertEqual(first, second)
        self.assertIsNot(first.export["artifacts"], export["artifacts"])

    def test_clean_export_is_unchanged(self) -> None:
        export = {"tenant_id": TENANT, "artifacts": [{"id": "a1"}], "summary": "Graded"}
        result = redact_ontology_export(export, TENANT)
        self.assertEqual(result, RedactionResult(export=export, removed_fields=(), dropped_foreign=()))
        self.assertFalse(result.changed)

    def test_foreign_tenant_mapping_value_is_dropped(self) -> None:
        export = {"tenant_id": TENANT, "linked": {"tenant_id": OTHER_TENANT, "id": "x"}, "keep": {"id": "y"}}
        result = redact_ontology_export(export, TENANT)
        self.assertEqual(result.export, {"tenant_id": TENANT, "keep": {"id": "y"}})
        self.assertEqual(result.dropped_foreign, ("/linked",))

    def test_tuples_become_lists(self) -> None:
        result = redact_ontology_export({"tenant_id": TENANT, "ids": ("a", "b")}, TENANT)
        self.assertEqual(result.export["ids"], ["a", "b"])

    def test_pointer_escapes_special_characters(self) -> None:
        export = {"tenant_id": TENANT, "a/b": {"_x~y": 1}}
        result = redact_ontology_export(export, TENANT)
        self.assertEqual(result.removed_fields, ("/a~1b/_x~0y",))


class TestRedactionPolicy(unittest.TestCase):
    def test_matching_is_case_and_separator_insensitive(self) -> None:
        self.assertTrue(DEFAULT_POLICY.is_internal("Trace-ID"))
        self.assertTrue(DEFAULT_POLICY.is_internal("INTERNAL_flag"))
        self.assertFalse(DEFAULT_POLICY.is_internal("label"))
        self.assertFalse(DEFAULT_POLICY.is_internal("tenant_id"))

    def test_customer_fields_override_internal_matches(self) -> None:
        policy = RedactionPolicy(customer_fields=frozenset({"_id", "Queue"}))
        export = {"tenant_id": TENANT, "_id": "a1", "queue": "customer-defined", "_rev": 2}
        result = redact_ontology_export(export, TENANT, policy)
        self.assertEqual(result.export, {"tenant_id": TENANT, "_id": "a1", "queue": "customer-defined"})
        self.assertEqual(result.removed_fields, ("/_rev",))

    def test_custom_internal_fields_and_prefixes(self) -> None:
        policy = RedactionPolicy(internal_fields=frozenset({"Build-Host"}), internal_prefixes=("tmp_",))
        export = {"tenant_id": TENANT, "build_host": "h1", "TMP_cache": 1, "_kept": True, "trace_id": "t"}
        result = redact_ontology_export(export, TENANT, policy)
        self.assertEqual(result.export, {"tenant_id": TENANT, "_kept": True, "trace_id": "t"})
        self.assertEqual(policy.internal_prefixes, ("tmp_",))

    def test_invalid_policy_entries_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RedactionPolicy(internal_fields=frozenset({""}))
        with self.assertRaises(ValueError):
            RedactionPolicy(internal_prefixes=("ok_", "  "))
        with self.assertRaises(ValueError):
            RedactionPolicy(customer_fields=frozenset({3}))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RedactionPolicy(internal_prefixes="ops_")  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def test_rejects_bad_tenant_id(self) -> None:
        for tenant in ("", "   ", None, 7):
            with self.subTest(tenant=tenant), self.assertRaises(ValueError):
                redact_ontology_export({"tenant_id": TENANT}, tenant)  # type: ignore[arg-type]

    def test_rejects_non_mapping_export(self) -> None:
        with self.assertRaises(TypeError):
            redact_ontology_export([{"tenant_id": TENANT}], TENANT)  # type: ignore[arg-type]

    def test_rejects_tenant_mismatch_or_missing(self) -> None:
        with self.assertRaises(ValueError):
            redact_ontology_export({"tenant_id": OTHER_TENANT}, TENANT)
        with self.assertRaises(ValueError):
            redact_ontology_export({"artifacts": []}, TENANT)

    def test_rejects_bad_policy(self) -> None:
        with self.assertRaises(TypeError):
            redact_ontology_export({"tenant_id": TENANT}, TENANT, {"trace_id"})  # type: ignore[arg-type]

    def test_rejects_non_string_keys(self) -> None:
        with self.assertRaises(TypeError):
            redact_ontology_export({"tenant_id": TENANT, "data": {1: "x"}}, TENANT)

    def test_rejects_unsupported_values(self) -> None:
        for bad in ({"a"}, b"bytes", object()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_ontology_export({"tenant_id": TENANT, "data": bad}, TENANT)

    def test_rejects_non_finite_numbers(self) -> None:
        for bad in (float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_ontology_export({"tenant_id": TENANT, "score": bad}, TENANT)

    def test_rejects_invalid_nested_tenant_id(self) -> None:
        for bad in ("", None, 5):
            export = {"tenant_id": TENANT, "items": [{"tenant_id": bad}]}
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_ontology_export(export, TENANT)

    def test_rejects_circular_references(self) -> None:
        loop: list = []
        loop.append(loop)
        with self.assertRaises(ValueError):
            redact_ontology_export({"tenant_id": TENANT, "loop": loop}, TENANT)

    def test_shared_non_circular_references_are_allowed(self) -> None:
        shared = {"id": "s"}
        result = redact_ontology_export({"tenant_id": TENANT, "a": shared, "b": [shared]}, TENANT)
        self.assertEqual(result.export, {"tenant_id": TENANT, "a": {"id": "s"}, "b": [{"id": "s"}]})


if __name__ == "__main__":
    unittest.main()
