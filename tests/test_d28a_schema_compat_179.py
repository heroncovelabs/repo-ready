import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28a_schema_compat_179 import (
    JSON_TYPES,
    CompatIssue,
    CompatReport,
    check_schema_compat,
)


def kinds(report: CompatReport) -> list[tuple[str, str]]:
    return [(issue.name, issue.kind) for issue in report.issues]


class TestHappyPaths(unittest.TestCase):
    def test_identical_maps_are_compatible(self) -> None:
        properties = {"id": {"type": "integer"}, "name": {"type": "string"}}
        report = check_schema_compat(properties, properties, old_required=["id"], new_required=["id"])
        self.assertEqual(report.issues, ())
        self.assertTrue(report.is_compatible)

    def test_removed_required_property_is_flagged(self) -> None:
        report = check_schema_compat(
            {"id": {"type": "integer"}, "name": {"type": "string"}},
            {"name": {"type": "string"}},
            old_required=["id"],
        )
        self.assertFalse(report.is_compatible)
        self.assertEqual(
            report.issues,
            (CompatIssue("required_removed", "id", ("integer",), (), "required property 'id' was removed"),),
        )

    def test_removed_optional_property_is_not_flagged(self) -> None:
        report = check_schema_compat({"id": {}, "note": {"type": "string"}}, {"id": {}})
        self.assertTrue(report.is_compatible)

    def test_narrowed_type_is_flagged(self) -> None:
        report = check_schema_compat(
            {"value": {"type": ["string", "null"]}},
            {"value": {"type": "string"}},
        )
        self.assertEqual(
            report.issues,
            (
                CompatIssue(
                    "type_narrowed", "value", ("null", "string"), ("string",),
                    "property 'value' no longer accepts type null",
                ),
            ),
        )

    def test_widened_type_is_compatible(self) -> None:
        report = check_schema_compat({"v": {"type": "string"}}, {"v": {"type": ["string", "null"]}})
        self.assertTrue(report.is_compatible)

    def test_integer_to_number_is_compatible(self) -> None:
        report = check_schema_compat({"v": {"type": "integer"}}, {"v": {"type": "number"}})
        self.assertTrue(report.is_compatible)

    def test_number_to_integer_is_narrowing(self) -> None:
        report = check_schema_compat({"v": {"type": "number"}}, {"v": {"type": "integer"}})
        self.assertEqual(kinds(report), [("v", "type_narrowed")])
        self.assertIn("number", report.issues[0].message)

    def test_untyped_to_typed_is_narrowing(self) -> None:
        report = check_schema_compat({"v": {}}, {"v": {"type": "string"}})
        issue = report.issues[0]
        self.assertEqual((issue.kind, issue.old_types, issue.new_types), ("type_narrowed", (), ("string",)))
        self.assertEqual(
            issue.message,
            "property 'v' no longer accepts type array, boolean, integer, null, number, object",
        )

    def test_typed_to_untyped_is_compatible(self) -> None:
        report = check_schema_compat({"v": {"type": "string"}}, {"v": {"description": "any"}})
        self.assertTrue(report.is_compatible)

    def test_added_property_and_new_requirement_are_ignored(self) -> None:
        report = check_schema_compat({}, {"v": {"type": "string"}}, new_required=["v"])
        self.assertTrue(report.is_compatible)

    def test_required_dropped_but_property_kept_is_compatible(self) -> None:
        report = check_schema_compat({"v": {}}, {"v": {}}, old_required=["v"])
        self.assertTrue(report.is_compatible)


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(check_schema_compat({}, {}), CompatReport(()))

    def test_everything_removed(self) -> None:
        report = check_schema_compat({"b": {}, "a": {}}, {}, old_required={"a", "b"})
        self.assertEqual(kinds(report), [("a", "required_removed"), ("b", "required_removed")])
        self.assertEqual(report.issues[0].old_types, ())

    def test_output_is_sorted_and_deterministic(self) -> None:
        old = {"z": {"type": ["string", "null"]}, "m": {}, "a": {"type": "number"}}
        new = {"a": {"type": "integer"}, "z": {"type": "string"}}
        first = check_schema_compat(old, new, old_required=("z", "m"))
        second = check_schema_compat(dict(reversed(list(old.items()))), new, old_required=["m", "z"])
        self.assertEqual(
            kinds(first), [("a", "type_narrowed"), ("m", "required_removed"), ("z", "type_narrowed")]
        )
        self.assertEqual(first, second)

    def test_type_order_does_not_matter(self) -> None:
        report = check_schema_compat(
            {"v": {"type": ["null", "string"]}}, {"v": {"type": ["string", "null"]}}
        )
        self.assertTrue(report.is_compatible)
        report = check_schema_compat({"v": {"type": ["string", "null"]}}, {"v": {"type": "boolean"}})
        self.assertEqual(report.issues[0].old_types, ("null", "string"))

    def test_all_types_to_untyped_is_compatible(self) -> None:
        report = check_schema_compat({"v": {"type": sorted(JSON_TYPES)}}, {"v": {}})
        self.assertTrue(report.is_compatible)

    def test_inputs_are_not_mutated(self) -> None:
        old = {"v": {"type": ["string", "null"]}}
        new = {"v": {"type": "string"}}
        required = ["v"]
        check_schema_compat(old, new, old_required=required)
        self.assertEqual(old, {"v": {"type": ["string", "null"]}})
        self.assertEqual(new, {"v": {"type": "string"}})
        self.assertEqual(required, ["v"])

    def test_results_are_frozen(self) -> None:
        report = check_schema_compat({"v": {}}, {}, old_required=["v"])
        with self.assertRaises(FrozenInstanceError):
            report.issues[0].name = "other"  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_property_map_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, "old_properties must be a mapping, got list"):
            check_schema_compat([], {})  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "new_properties must be a mapping, got NoneType"):
            check_schema_compat({}, None)  # type: ignore[arg-type]

    def test_property_names_must_be_non_empty_strings(self) -> None:
        with self.assertRaisesRegex(ValueError, "keys must be non-empty strings, got ''"):
            check_schema_compat({"": {}}, {})
        with self.assertRaisesRegex(ValueError, "keys must be non-empty strings, got 1"):
            check_schema_compat({}, {1: {}})  # type: ignore[dict-item]

    def test_sub_schema_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, r"old_properties\['v'\] must be a mapping, got str"):
            check_schema_compat({"v": "string"}, {})  # type: ignore[dict-item]

    def test_malformed_type(self) -> None:
        for bad in ([], 3, ("string",), {"string": True}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "non-empty list of type names"):
                check_schema_compat({"v": {"type": bad}}, {})

    def test_unknown_type(self) -> None:
        with self.assertRaisesRegex(ValueError, r"new_properties\['v'\]\['type'\] has unknown type 'str'"):
            check_schema_compat({}, {"v": {"type": "str"}})
        with self.assertRaisesRegex(ValueError, "unknown type 1"):
            check_schema_compat({"v": {"type": ["string", 1]}}, {})
        with self.assertRaisesRegex(ValueError, r"unknown type \['string'\]"):
            check_schema_compat({"v": {"type": [["string"]]}}, {})

    def test_duplicate_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "lists a type more than once"):
            check_schema_compat({"v": {"type": ["string", "string"]}}, {})

    def test_required_must_be_collection_of_strings(self) -> None:
        with self.assertRaisesRegex(TypeError, "old_required must be a collection of property names, got str"):
            check_schema_compat({"v": {}}, {}, old_required="v")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "got int"):
            check_schema_compat({}, {}, new_required=5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "new_required entries must be strings, got 1"):
            check_schema_compat({}, {}, new_required=[1])  # type: ignore[list-item]
        with self.assertRaisesRegex(TypeError, r"old_required entries must be strings, got \['v'\]"):
            check_schema_compat({"v": {}}, {}, old_required=[["v"]])  # type: ignore[list-item]

    def test_required_must_name_declared_properties(self) -> None:
        with self.assertRaisesRegex(ValueError, "old_required names undeclared property 'ghost'"):
            check_schema_compat({"v": {}}, {}, old_required=["ghost"])


if __name__ == "__main__":
    unittest.main()
