import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28a_schema_compat_099 import (
    CompatIssue,
    CompatReport,
    check_schema_compat,
)


def kinds(report: CompatReport) -> list[tuple[str, str]]:
    return [(issue.key, issue.kind) for issue in report.issues]


class TestCheckSchemaCompat(unittest.TestCase):
    def test_identical_maps_are_compatible(self) -> None:
        props = {"id": {"type": "integer"}, "name": {"type": ["string", "null"]}}
        report = check_schema_compat(props, props, old_required=["id"], new_required=["id"])
        self.assertEqual(report, CompatReport(()))
        self.assertTrue(report.is_compatible)

    def test_empty_inputs(self) -> None:
        self.assertTrue(check_schema_compat({}, {}).is_compatible)
        self.assertTrue(check_schema_compat({}, {"a": {"type": "string"}}).is_compatible)

    def test_removed_required_key_is_flagged(self) -> None:
        report = check_schema_compat(
            {"id": {"type": "integer"}, "name": {}}, {"name": {}}, old_required=["id"]
        )
        self.assertFalse(report.is_compatible)
        self.assertEqual(
            report.issues,
            (CompatIssue("required_removed", "id", ("integer",), None, "required property 'id' was removed"),),
        )

    def test_removed_optional_key_is_compatible(self) -> None:
        report = check_schema_compat({"id": {}, "note": {"type": "string"}}, {"id": {}}, old_required=["id"])
        self.assertTrue(report.is_compatible)

    def test_required_dropped_but_property_kept_is_compatible(self) -> None:
        props = {"id": {"type": "string"}}
        self.assertTrue(check_schema_compat(props, props, old_required=["id"]).is_compatible)

    def test_type_narrowed(self) -> None:
        report = check_schema_compat(
            {"name": {"type": ["null", "string"]}}, {"name": {"type": "string"}}
        )
        (issue,) = report.issues
        self.assertEqual(issue.kind, "type_narrowed")
        self.assertEqual(issue.old_types, ("null", "string"))
        self.assertEqual(issue.new_types, ("string",))
        self.assertEqual(issue.message, "property 'name' no longer accepts type null")

    def test_type_changed_is_narrowing(self) -> None:
        report = check_schema_compat({"n": {"type": "string"}}, {"n": {"type": "boolean"}})
        self.assertEqual(kinds(report), [("n", "type_narrowed")])

    def test_type_widened_is_compatible(self) -> None:
        cases = (
            ({"type": "string"}, {"type": ["string", "null"]}),
            ({"type": "integer"}, {"type": "number"}),
            ({"type": "string"}, {}),
        )
        for old, new in cases:
            with self.subTest(old=old, new=new):
                self.assertTrue(check_schema_compat({"x": old}, {"x": new}).is_compatible)

    def test_number_to_integer_narrows(self) -> None:
        report = check_schema_compat({"x": {"type": "number"}}, {"x": {"type": "integer"}})
        self.assertEqual(report.issues[0].message, "property 'x' no longer accepts type number")

    def test_untyped_to_typed_narrows(self) -> None:
        (issue,) = check_schema_compat({"x": {}}, {"x": {"type": "number"}}).issues
        self.assertIsNone(issue.old_types)
        self.assertEqual(issue.new_types, ("number",))
        self.assertEqual(
            issue.message,
            "property 'x' no longer accepts type array, boolean, null, object, string",
        )

    def test_type_order_in_input_is_irrelevant(self) -> None:
        report = check_schema_compat(
            {"x": {"type": ["string", "null"]}}, {"x": {"type": ["null", "string"]}}
        )
        self.assertTrue(report.is_compatible)

    def test_output_is_sorted_and_deterministic(self) -> None:
        old = {
            "b": {"type": ["string", "null"]},
            "a": {"type": "integer"},
            "c": {"type": "string"},
            "d": {},
        }
        new = {"d": {"type": "string"}, "b": {"type": "string"}}
        first = check_schema_compat(old, new, old_required=["c", "a"])
        reordered = dict(reversed(list(old.items())))
        second = check_schema_compat(reordered, new, old_required=("a", "c"))
        self.assertEqual(first, second)
        self.assertEqual(
            kinds(first),
            [("a", "required_removed"), ("b", "type_narrowed"), ("c", "required_removed"), ("d", "type_narrowed")],
        )

    def test_required_accepts_any_iterable(self) -> None:
        report = check_schema_compat({"a": {}}, {}, old_required=(n for n in ["a"]))
        self.assertEqual(kinds(report), [("a", "required_removed")])

    def test_inputs_are_not_mutated(self) -> None:
        old = {"a": {"type": ["string", "null"]}}
        new = {"a": {"type": ["string"]}}
        check_schema_compat(old, new, old_required=["a"])
        self.assertEqual(old, {"a": {"type": ["string", "null"]}})
        self.assertEqual(new, {"a": {"type": ["string"]}})

    def test_required_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat({}, {}, [])  # type: ignore[misc]

    def test_issue_is_frozen(self) -> None:
        (issue,) = check_schema_compat({"a": {}}, {}, old_required=["a"]).issues
        with self.assertRaises(FrozenInstanceError):
            issue.kind = "other"  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_property_map(self) -> None:
        for bad in (None, [], "props"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "old_properties must be a mapping"):
                    check_schema_compat(bad, {})  # type: ignore[arg-type]
                with self.assertRaisesRegex(TypeError, "new_properties must be a mapping"):
                    check_schema_compat({}, bad)  # type: ignore[arg-type]

    def test_bad_property_keys(self) -> None:
        for bad in ({"": {}}, {1: {}}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "keys must be non-empty strings"):
                check_schema_compat(bad, {})  # type: ignore[arg-type]

    def test_non_mapping_property_schema(self) -> None:
        with self.assertRaisesRegex(TypeError, r"new_properties\['a'\] must be a mapping, got str"):
            check_schema_compat({}, {"a": "string"})  # type: ignore[dict-item]

    def test_malformed_type(self) -> None:
        cases = (
            ({"type": []}, "non-empty list"),
            ({"type": 3}, "non-empty list"),
            ({"type": "text"}, "unknown type 'text'"),
            ({"type": ["string", 1]}, "unknown type 1"),
            ({"type": [{}]}, r"unknown type \{\}"),
            ({"type": ["string", "string"]}, "more than once"),
        )
        for schema, message in cases:
            with self.subTest(schema=schema), self.assertRaisesRegex(ValueError, message):
                check_schema_compat({"a": schema}, {})

    def test_bad_required_container(self) -> None:
        for bad in ("a", None, 5):
            with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, "old_required must be an iterable"):
                check_schema_compat({"a": {}}, {}, old_required=bad)  # type: ignore[arg-type]

    def test_bad_required_entries(self) -> None:
        with self.assertRaisesRegex(ValueError, "new_required entries must be non-empty strings"):
            check_schema_compat({}, {"a": {}}, new_required=["a", ""])
        with self.assertRaisesRegex(ValueError, "old_required names 'ghost'"):
            check_schema_compat({"a": {}}, {}, old_required=["ghost"])


if __name__ == "__main__":
    unittest.main()
