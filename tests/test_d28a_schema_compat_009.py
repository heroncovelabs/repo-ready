import dataclasses
import unittest

from repo_ready.d28a_schema_compat_009 import (
    BREAKING_FINDING_KINDS,
    FINDING_KINDS,
    JSON_TYPES,
    SchemaCompatFinding,
    SchemaCompatResult,
    check_schema_compat,
)


def kinds(result: SchemaCompatResult) -> list[tuple[str, str]]:
    return [(f.property, f.kind) for f in result.findings]


class TestEmptyAndIdentical(unittest.TestCase):
    def test_both_empty_is_compatible(self) -> None:
        result = check_schema_compat({}, {})
        self.assertEqual(result.findings, ())
        self.assertTrue(result.is_compatible)
        self.assertEqual(result.breaking, ())

    def test_identical_schemas_have_no_findings(self) -> None:
        props = {"id": {"type": "integer"}, "name": {"type": "string"}}
        result = check_schema_compat(props, props, ["id"], ["id"])
        self.assertEqual(result.findings, ())
        self.assertTrue(result.is_compatible)

    def test_empty_old_with_new_properties_is_compatible(self) -> None:
        result = check_schema_compat({}, {"a": {"type": "string"}})
        self.assertEqual(result.findings, ())

    def test_new_required_key_alone_is_not_flagged(self) -> None:
        old = {"a": {"type": "string"}}
        new = {"a": {"type": "string"}, "b": {"type": "string"}}
        result = check_schema_compat(old, new, [], ["b"])
        self.assertEqual(result.findings, ())


class TestRequiredKeyRemoved(unittest.TestCase):
    def test_removed_required_key_is_breaking(self) -> None:
        result = check_schema_compat({"id": {"type": "integer"}}, {}, ["id"])
        self.assertEqual(kinds(result), [("id", "required_key_removed")])
        self.assertFalse(result.is_compatible)
        self.assertEqual(len(result.breaking), 1)

    def test_removed_optional_key_is_not_flagged(self) -> None:
        result = check_schema_compat({"note": {"type": "string"}}, {}, [])
        self.assertEqual(result.findings, ())

    def test_required_key_still_declared_but_made_optional_is_not_flagged(self) -> None:
        old = {"id": {"type": "integer"}}
        new = {"id": {"type": "integer"}}
        result = check_schema_compat(old, new, ["id"], [])
        self.assertEqual(result.findings, ())

    def test_required_name_undeclared_on_both_sides_is_flagged(self) -> None:
        result = check_schema_compat({}, {}, ["ghost"])
        self.assertEqual(kinds(result), [("ghost", "required_key_removed")])

    def test_each_removed_required_key_is_reported(self) -> None:
        old = {"a": {}, "b": {}, "c": {}}
        new = {"c": {}}
        result = check_schema_compat(old, new, ["a", "b", "c"])
        self.assertEqual(
            kinds(result),
            [("a", "required_key_removed"), ("b", "required_key_removed")],
        )

    def test_duplicate_required_entries_report_once(self) -> None:
        result = check_schema_compat({"a": {}}, {}, ["a", "a"])
        self.assertEqual(kinds(result), [("a", "required_key_removed")])


class TestTypeNarrowing(unittest.TestCase):
    def test_string_to_integer_is_narrowed_and_widened(self) -> None:
        old = {"v": {"type": "string"}}
        new = {"v": {"type": "integer"}}
        result = check_schema_compat(old, new)
        self.assertEqual(
            kinds(result), [("v", "type_narrowed"), ("v", "type_widened")]
        )
        self.assertEqual(
            [f.kind for f in result.breaking], ["type_narrowed"]
        )

    def test_list_loses_member_is_narrowed(self) -> None:
        old = {"v": {"type": ["string", "null"]}}
        new = {"v": {"type": "string"}}
        result = check_schema_compat(old, new)
        self.assertEqual(kinds(result), [("v", "type_narrowed")])
        self.assertIn("null", result.findings[0].detail)

    def test_missing_type_to_explicit_type_is_narrowed(self) -> None:
        result = check_schema_compat({"v": {}}, {"v": {"type": "string"}})
        self.assertEqual(kinds(result), [("v", "type_narrowed")])

    def test_explicit_type_to_missing_type_is_widened(self) -> None:
        result = check_schema_compat({"v": {"type": "string"}}, {"v": {}})
        self.assertEqual(kinds(result), [("v", "type_widened")])
        self.assertTrue(result.is_compatible)

    def test_integer_to_number_is_widened_not_narrowed(self) -> None:
        result = check_schema_compat(
            {"v": {"type": "integer"}}, {"v": {"type": "number"}}
        )
        self.assertEqual(kinds(result), [("v", "type_widened")])
        self.assertTrue(result.is_compatible)

    def test_number_to_integer_is_narrowed(self) -> None:
        result = check_schema_compat(
            {"v": {"type": "number"}}, {"v": {"type": "integer"}}
        )
        self.assertEqual(kinds(result), [("v", "type_narrowed")])
        self.assertIn("number", result.breaking[0].detail)

    def test_same_type_list_in_different_order_is_not_flagged(self) -> None:
        old = {"v": {"type": ["string", "null"]}}
        new = {"v": {"type": ["null", "string"]}}
        self.assertEqual(check_schema_compat(old, new).findings, ())

    def test_type_gained_member_is_widened(self) -> None:
        old = {"v": {"type": "string"}}
        new = {"v": {"type": ["string", "null"]}}
        result = check_schema_compat(old, new)
        self.assertEqual(kinds(result), [("v", "type_widened")])
        self.assertIn("null", result.findings[0].detail)

    def test_unchanged_shared_key_next_to_added_key_is_not_flagged(self) -> None:
        old = {"a": {"type": "string"}}
        new = {"a": {"type": "string"}, "b": {"type": "integer"}}
        self.assertEqual(check_schema_compat(old, new).findings, ())


class TestOrderingAndDeterminism(unittest.TestCase):
    def test_findings_sorted_by_property_then_kind(self) -> None:
        old = {
            "z": {"type": "string"},
            "m": {"type": "string"},
            "a": {"type": "string"},
        }
        new = {
            "z": {"type": "integer"},
            "m": {"type": "integer"},
            "a": {"type": ["string", "integer"]},
        }
        result = check_schema_compat(old, new)
        names = [f.property for f in result.findings]
        self.assertEqual(names, sorted(names))
        self.assertEqual(kinds(result)[0], ("a", "type_widened"))
        self.assertEqual(
            kinds(result)[1:],
            [("m", "type_narrowed"), ("m", "type_widened"),
             ("z", "type_narrowed"), ("z", "type_widened")],
        )

    def test_output_independent_of_input_order(self) -> None:
        old_a = {"b": {"type": "string"}, "a": {"type": "string"}}
        old_b = {"a": {"type": "string"}, "b": {"type": "string"}}
        new = {"a": {"type": "integer"}, "b": {"type": "integer"}}
        first = check_schema_compat(old_a, new, ["b", "a"])
        second = check_schema_compat(old_b, new, ("a", "b"))
        self.assertEqual(first, second)

    def test_repeated_calls_are_identical(self) -> None:
        old = {"a": {"type": "string"}}
        new = {"a": {"type": "integer"}}
        self.assertEqual(
            check_schema_compat(old, new, ["a"]),
            check_schema_compat(old, new, ["a"]),
        )

    def test_inputs_are_not_mutated(self) -> None:
        old = {"a": {"type": ["string", "null"]}}
        new = {"a": {"type": "string"}}
        required = ["a"]
        check_schema_compat(old, new, required)
        self.assertEqual(old, {"a": {"type": ["string", "null"]}})
        self.assertEqual(new, {"a": {"type": "string"}})
        self.assertEqual(required, ["a"])


class TestContainers(unittest.TestCase):
    def test_required_accepts_tuple_and_set(self) -> None:
        old = {"a": {}, "b": {}}
        for required in (("a",), {"a"}, frozenset({"a"}), iter(["a"])):
            with self.subTest(required=type(required).__name__):
                result = check_schema_compat(old, {"b": {}}, required)
                self.assertEqual(kinds(result), [("a", "required_key_removed")])

    def test_bare_string_required_is_rejected(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            check_schema_compat({}, {}, "abc")
        self.assertIn("old_required", str(ctx.exception))

    def test_new_required_bare_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            check_schema_compat({}, {}, [], "abc")
        self.assertIn("new_required", str(ctx.exception))

    def test_bytes_required_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat({}, {}, b"ab")

    def test_non_iterable_required_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat({}, {}, 5)  # type: ignore[arg-type]

    def test_required_entry_non_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            check_schema_compat({}, {}, ["ok", 3])  # type: ignore[list-item]
        self.assertIn("old_required[1]", str(ctx.exception))


class TestMalformedPropertyMaps(unittest.TestCase):
    def test_old_properties_not_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            check_schema_compat([("a", {})], {})  # type: ignore[arg-type]
        self.assertIn("old_properties must be a mapping", str(ctx.exception))

    def test_new_properties_not_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            check_schema_compat({}, None)  # type: ignore[arg-type]
        self.assertIn("new_properties must be a mapping", str(ctx.exception))

    def test_non_string_key_rejected(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            check_schema_compat({1: {}}, {})  # type: ignore[dict-item]
        self.assertIn("keys must be str", str(ctx.exception))

    def test_non_mapping_property_schema_rejected(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            check_schema_compat({"a": "string"}, {})  # type: ignore[dict-item]
        self.assertIn("old_properties['a'] must be a mapping", str(ctx.exception))

    def test_new_non_mapping_property_schema_rejected(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            check_schema_compat({}, {"b": None})  # type: ignore[dict-item]
        self.assertIn("new_properties['b']", str(ctx.exception))


class TestInvalidTypeKeyword(unittest.TestCase):
    def test_unknown_type_name_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            check_schema_compat({"a": {"type": "str"}}, {})
        self.assertIn("unknown JSON type 'str'", str(ctx.exception))

    def test_unknown_type_on_removed_property_still_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_schema_compat({"a": {"type": "bogus"}}, {})

    def test_unknown_type_on_added_property_still_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_schema_compat({}, {"a": {"type": "bogus"}})

    def test_empty_type_list_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            check_schema_compat({"a": {"type": []}}, {"a": {"type": "string"}})
        self.assertIn("must not be an empty list", str(ctx.exception))

    def test_duplicate_type_entries_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            check_schema_compat({"a": {"type": ["string", "string"]}}, {})
        self.assertIn("more than once", str(ctx.exception))

    def test_non_string_type_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat({"a": {"type": ["string", 1]}}, {})

    def test_type_wrong_container_rejected(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            check_schema_compat({"a": {"type": 5}}, {})
        self.assertIn("must be a str or a list", str(ctx.exception))

    def test_all_json_types_are_accepted(self) -> None:
        for name in sorted(JSON_TYPES):
            with self.subTest(type=name):
                result = check_schema_compat({"a": {"type": name}}, {"a": {"type": name}})
                self.assertEqual(result.findings, ())


class TestPublicTypes(unittest.TestCase):
    def test_finding_is_frozen_dataclass(self) -> None:
        finding = SchemaCompatFinding(property="a", kind="type_narrowed", detail="x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.kind = "type_widened"  # type: ignore[misc]

    def test_breaking_property_matches_kind_table(self) -> None:
        for kind in FINDING_KINDS:
            with self.subTest(kind=kind):
                finding = SchemaCompatFinding(property="a", kind=kind, detail="")
                self.assertEqual(finding.breaking, kind in BREAKING_FINDING_KINDS)

    def test_breaking_kinds_are_exactly_removed_and_narrowed(self) -> None:
        self.assertEqual(
            BREAKING_FINDING_KINDS, frozenset({"required_key_removed", "type_narrowed"})
        )

    def test_result_is_compatible_only_without_breaking_findings(self) -> None:
        widened = check_schema_compat({"a": {"type": "integer"}}, {"a": {"type": "number"}})
        narrowed = check_schema_compat({"a": {"type": "number"}}, {"a": {"type": "integer"}})
        self.assertTrue(widened.is_compatible)
        self.assertFalse(narrowed.is_compatible)


if __name__ == "__main__":
    unittest.main()
