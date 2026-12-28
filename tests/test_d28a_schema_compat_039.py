import unittest
from dataclasses import FrozenInstanceError
from types import MappingProxyType

from repo_ready.d28a_schema_compat_039 import (
    CompatIssue,
    CompatReport,
    SchemaCompatError,
    check_schema_compat,
)


def kinds(report: CompatReport) -> list[tuple[str, str]]:
    return [(issue.key, issue.kind) for issue in report.issues]


class TestCheckSchemaCompat(unittest.TestCase):
    def test_identical_maps_are_compatible(self) -> None:
        props = {"id": {"type": "integer", "required": True}, "name": {"type": "string"}}
        report = check_schema_compat(props, props)
        self.assertTrue(report.compatible)
        self.assertEqual(report.issues, ())

    def test_empty_maps(self) -> None:
        self.assertTrue(check_schema_compat({}, {}).compatible)
        self.assertTrue(check_schema_compat({}, {"id": {"type": "string", "required": True}}).compatible)
        report = check_schema_compat({"id": {"required": True}, "note": {}}, {})
        self.assertEqual(kinds(report), [("id", "removed_required")])

    def test_removed_required_key(self) -> None:
        report = check_schema_compat({"id": {"type": "string", "required": True}}, {})
        self.assertEqual(
            report.issues,
            (CompatIssue("removed_required", "id", "required property 'id' was removed"),),
        )
        self.assertFalse(report.compatible)

    def test_removed_optional_key_is_compatible(self) -> None:
        old = {"id": {"type": "string"}, "tag": {"type": "string", "required": False}}
        self.assertTrue(check_schema_compat(old, {}).compatible)

    def test_required_flag_changes_are_not_flagged(self) -> None:
        self.assertTrue(check_schema_compat({"id": {"required": True}}, {"id": {}}).compatible)
        self.assertTrue(check_schema_compat({"id": {}}, {"id": {"required": True}}).compatible)

    def test_narrowed_type(self) -> None:
        old = {"value": {"type": ["string", "null", "boolean"]}}
        new = {"value": {"type": "string"}}
        self.assertEqual(
            check_schema_compat(old, new).issues,
            (CompatIssue("narrowed_type", "value", "property 'value' no longer accepts boolean, null"),),
        )

    def test_changed_type_is_narrowing(self) -> None:
        report = check_schema_compat({"n": {"type": "string"}}, {"n": {"type": "boolean"}})
        self.assertEqual(kinds(report), [("n", "narrowed_type")])

    def test_widened_type_is_compatible(self) -> None:
        old = {"value": {"type": "string"}}
        self.assertTrue(check_schema_compat(old, {"value": {"type": ["string", "null"]}}).compatible)
        self.assertTrue(check_schema_compat(old, {"value": {}}).compatible)

    def test_integer_number_boundary(self) -> None:
        self.assertTrue(check_schema_compat({"n": {"type": "integer"}}, {"n": {"type": "number"}}).compatible)
        report = check_schema_compat({"n": {"type": "number"}}, {"n": {"type": "integer"}})
        self.assertEqual(report.issues[0].detail, "property 'n' no longer accepts number")

    def test_untyped_to_typed_is_narrowing(self) -> None:
        report = check_schema_compat({"n": {}}, {"n": {"type": "string"}})
        self.assertEqual(
            report.issues,
            (CompatIssue("narrowed_type", "n", "property 'n' no longer accepts any type"),),
        )

    def test_type_order_does_not_matter(self) -> None:
        old = {"n": {"type": ["null", "string"]}}
        new = {"n": {"type": ["string", "null"]}}
        self.assertTrue(check_schema_compat(old, new).compatible)

    def test_issues_sorted_by_key_and_independent_of_input_order(self) -> None:
        old = {
            "zeta": {"required": True},
            "alpha": {"type": ["string", "null"]},
            "mid": {"type": "object", "required": True},
        }
        new = {"mid": {"type": "array"}, "alpha": {"type": "string"}}
        forward = check_schema_compat(old, new)
        backward = check_schema_compat(dict(reversed(old.items())), dict(reversed(new.items())))
        self.assertEqual(forward, backward)
        self.assertEqual(
            kinds(forward),
            [("alpha", "narrowed_type"), ("mid", "narrowed_type"), ("zeta", "removed_required")],
        )

    def test_accepts_any_mapping(self) -> None:
        old = MappingProxyType({"id": MappingProxyType({"required": True})})
        self.assertEqual(kinds(check_schema_compat(old, MappingProxyType({}))), [("id", "removed_required")])

    def test_does_not_mutate_inputs(self) -> None:
        old = {"id": {"type": ["string", "null"], "required": True}}
        new = {"id": {"type": "string"}}
        snapshot = (repr(old), repr(new))
        check_schema_compat(old, new)
        self.assertEqual((repr(old), repr(new)), snapshot)

    def test_results_are_frozen(self) -> None:
        report = check_schema_compat({"id": {"required": True}}, {})
        with self.assertRaises(FrozenInstanceError):
            report.issues = ()  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            report.issues[0].kind = "other"  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def assert_rejected(self, old: object, new: object, message: str) -> None:
        with self.assertRaises(SchemaCompatError) as ctx:
            check_schema_compat(old, new)  # type: ignore[arg-type]
        self.assertIn(message, str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SchemaCompatError, ValueError))

    def test_non_mapping_maps(self) -> None:
        self.assert_rejected(None, {}, "old: property map must be a mapping, got NoneType")
        self.assert_rejected({}, [("id", {})], "new: property map must be a mapping, got list")

    def test_bad_property_names(self) -> None:
        for bad in ("", "  ", 3, None):
            with self.subTest(bad=bad):
                self.assert_rejected({bad: {}}, {}, "old: property names must be non-empty strings")

    def test_non_mapping_spec(self) -> None:
        self.assert_rejected({}, {"id": "string"}, "new.id: property spec must be a mapping, got str")

    def test_unknown_spec_keys(self) -> None:
        self.assert_rejected({"id": {"typ": "string"}}, {}, "old.id: unknown spec keys ['typ']")

    def test_required_must_be_bool(self) -> None:
        for bad in (1, "yes", None):
            with self.subTest(bad=bad):
                self.assert_rejected({"id": {"required": bad}}, {}, "old.id.required: must be a bool")

    def test_bad_types(self) -> None:
        for bad in ([], (), 5, {"string": True}):
            with self.subTest(bad=bad):
                self.assert_rejected(
                    {"id": {"type": bad}}, {}, "old.id.type: must be a type name or a non-empty list"
                )

    def test_unknown_type_names(self) -> None:
        for bad in ("str", ["string", "int"], [["string"]], [None]):
            with self.subTest(bad=bad):
                self.assert_rejected({}, {"id": {"type": bad}}, "new.id.type: unknown type")

    def test_duplicate_type_names(self) -> None:
        self.assert_rejected({"id": {"type": ["string", "string"]}}, {}, "old.id.type: duplicate type names")

    def test_new_map_validated_even_when_old_is_empty(self) -> None:
        self.assert_rejected({}, {"id": {"required": "no"}}, "new.id.required")


if __name__ == "__main__":
    unittest.main()
