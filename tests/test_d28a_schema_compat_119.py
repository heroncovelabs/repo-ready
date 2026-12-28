import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28a_schema_compat_119 import (
    JSON_TYPES,
    CompatFinding,
    check_schema_compat,
)


def kinds(old: dict, new: dict) -> list[tuple[str, str]]:
    return [(f.name, f.kind) for f in check_schema_compat(old, new).findings]


class TestHappyPaths(unittest.TestCase):
    def test_identical_maps_are_compatible(self) -> None:
        props = {"id": {"type": "integer", "required": True}, "tag": {"type": "string"}}
        report = check_schema_compat(props, props)
        self.assertTrue(report.compatible)
        self.assertEqual(report.findings, ())

    def test_removed_required_key_is_flagged(self) -> None:
        old = {"id": {"type": "integer", "required": True}}
        report = check_schema_compat(old, {})
        self.assertFalse(report.compatible)
        self.assertEqual(report.findings, (CompatFinding("id", "required_removed"),))
        self.assertEqual(report.findings[0].message, "required property 'id' was removed")

    def test_removed_optional_key_is_compatible(self) -> None:
        old = {"note": {"type": "string"}, "flag": {"type": "boolean", "required": False}}
        self.assertTrue(check_schema_compat(old, {}).compatible)

    def test_narrowed_type_is_flagged(self) -> None:
        old = {"v": {"type": ["string", "null", "boolean"]}}
        new = {"v": {"type": "string"}}
        (finding,) = check_schema_compat(old, new).findings
        self.assertEqual(finding.kind, "type_narrowed")
        self.assertEqual(finding.lost_types, ("boolean", "null"))
        self.assertEqual(finding.message, "property 'v' no longer accepts: boolean, null")

    def test_widened_type_is_compatible(self) -> None:
        old = {"v": {"type": "string"}}
        new = {"v": {"type": ["string", "null"]}}
        self.assertTrue(check_schema_compat(old, new).compatible)

    def test_added_properties_are_compatible(self) -> None:
        new = {"extra": {"type": "string", "required": True}}
        self.assertTrue(check_schema_compat({}, new).compatible)

    def test_other_spec_keys_are_ignored(self) -> None:
        old = {"v": {"type": "string", "description": "old"}}
        new = {"v": {"type": "string", "format": "email"}}
        self.assertTrue(check_schema_compat(old, new).compatible)


class TestEdgeCases(unittest.TestCase):
    def test_empty_maps(self) -> None:
        self.assertTrue(check_schema_compat({}, {}).compatible)

    def test_integer_is_covered_by_number(self) -> None:
        self.assertEqual(kinds({"n": {"type": "integer"}}, {"n": {"type": "number"}}), [])

    def test_number_to_integer_narrows(self) -> None:
        (finding,) = check_schema_compat({"n": {"type": "number"}}, {"n": {"type": "integer"}}).findings
        self.assertEqual(finding.lost_types, ("number",))

    def test_missing_type_accepts_everything(self) -> None:
        self.assertEqual(kinds({"a": {"type": "string"}}, {"a": {}}), [])
        (finding,) = check_schema_compat({"a": {}}, {"a": {"type": "string"}}).findings
        self.assertEqual(finding.lost_types, tuple(sorted(JSON_TYPES - {"string"})))

    def test_missing_type_to_number_does_not_report_integer(self) -> None:
        (finding,) = check_schema_compat({"a": {}}, {"a": {"type": "number"}}).findings
        self.assertNotIn("integer", finding.lost_types)

    def test_required_kept_but_type_narrowed(self) -> None:
        old = {"id": {"type": ["integer", "string"], "required": True}}
        new = {"id": {"type": "integer", "required": False}}
        self.assertEqual(kinds(old, new), [("id", "type_narrowed")])

    def test_tuple_type_list_is_accepted(self) -> None:
        old = {"a": {"type": ("string", "null")}}
        self.assertEqual(kinds(old, {"a": {"type": "string"}}), [("a", "type_narrowed")])

    def test_output_order_is_deterministic(self) -> None:
        old = {
            "zeta": {"type": "string", "required": True},
            "alpha": {"type": ["string", "null"]},
            "mid": {"type": "boolean", "required": True},
        }
        new = {"alpha": {"type": "string"}}
        expected = [("alpha", "type_narrowed"), ("mid", "required_removed"), ("zeta", "required_removed")]
        self.assertEqual(kinds(old, new), expected)
        reversed_old = dict(reversed(list(old.items())))
        self.assertEqual(kinds(reversed_old, new), expected)

    def test_lost_types_are_sorted(self) -> None:
        old = {"a": {"type": ["string", "object", "array"]}}
        (finding,) = check_schema_compat(old, {"a": {"type": "object"}}).findings
        self.assertEqual(finding.lost_types, ("array", "string"))

    def test_results_are_frozen(self) -> None:
        report = check_schema_compat({"a": {"required": True}}, {})
        with self.assertRaises(FrozenInstanceError):
            report.findings[0].name = "b"  # type: ignore[misc]

    def test_inputs_are_not_mutated(self) -> None:
        old = {"a": {"type": ["string", "null"], "required": True}}
        new = {"a": {"type": "string"}}
        snapshot = (repr(old), repr(new))
        check_schema_compat(old, new)
        self.assertEqual((repr(old), repr(new)), snapshot)


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, old: object, new: object, fragment: str) -> None:
        with self.assertRaises(ValueError) as ctx:
            check_schema_compat(old, new)  # type: ignore[arg-type]
        self.assertIn(fragment, str(ctx.exception))

    def test_non_mapping_container(self) -> None:
        with self.assertRaisesRegex(TypeError, "old property map must be a mapping, got list"):
            check_schema_compat([], {})  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "new property map must be a mapping, got NoneType"):
            check_schema_compat({}, None)  # type: ignore[arg-type]

    def test_bad_property_names(self) -> None:
        self.assert_invalid({"": {}}, {}, "old: property names must be non-empty strings")
        self.assert_invalid({}, {1: {}}, "new: property names must be non-empty strings")

    def test_spec_must_be_mapping(self) -> None:
        self.assert_invalid({"a": "string"}, {}, "old property 'a': spec must be a mapping, got str")

    def test_required_must_be_boolean(self) -> None:
        self.assert_invalid({"a": {"required": "yes"}}, {}, "'required' must be a boolean")
        self.assert_invalid({}, {"a": {"required": 1}}, "new property 'a': 'required' must be a boolean")

    def test_unknown_type_name(self) -> None:
        self.assert_invalid({"a": {"type": "str"}}, {}, "old property 'a': unknown type 'str'")
        self.assert_invalid({"a": {"type": ["string", 3]}}, {}, "unknown type 3")

    def test_empty_or_wrong_type_container(self) -> None:
        self.assert_invalid({"a": {"type": []}}, {}, "'type' must be a type name or a non-empty list")
        self.assert_invalid({"a": {"type": None}}, {}, "'type' must be a type name or a non-empty list")

    def test_duplicate_types(self) -> None:
        self.assert_invalid({}, {"a": {"type": ["string", "string"]}}, "duplicate entries in 'type'")


if __name__ == "__main__":
    unittest.main()
