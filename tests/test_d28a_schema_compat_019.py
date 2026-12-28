import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28a_schema_compat_019 import (
    CompatIssue,
    CompatReport,
    check_schema_compat,
)


def kinds(report: CompatReport) -> list[tuple[str, str]]:
    return [(issue.key, issue.kind) for issue in report.issues]


class TestCheckSchemaCompat(unittest.TestCase):
    def test_identical_maps_are_compatible(self) -> None:
        properties = {"id": {"type": "integer"}, "name": {"type": ["string", "null"]}}
        report = check_schema_compat(properties, dict(properties), required=["id"])
        self.assertEqual(report, CompatReport(()))
        self.assertTrue(report.is_compatible)

    def test_empty_inputs(self) -> None:
        self.assertTrue(check_schema_compat({}, {}).is_compatible)
        self.assertTrue(check_schema_compat({}, {"new": {"type": "string"}}).is_compatible)

    def test_removed_required_key(self) -> None:
        old = {"id": {"type": "integer"}, "email": {"type": "string"}}
        report = check_schema_compat(old, {"email": {"type": "string"}}, required=["id"])
        self.assertEqual(
            report.issues,
            (CompatIssue("removed_required", "id", ("integer",), None, "required key 'id' was removed"),),
        )
        self.assertFalse(report.is_compatible)

    def test_removed_optional_key_is_compatible(self) -> None:
        old = {"id": {"type": "integer"}, "nickname": {"type": "string"}}
        report = check_schema_compat(old, {"id": {"type": "integer"}}, required=["id"])
        self.assertTrue(report.is_compatible)

    def test_narrowed_type(self) -> None:
        report = check_schema_compat(
            {"name": {"type": ["string", "null"]}}, {"name": {"type": "string"}}
        )
        self.assertEqual(
            report.issues,
            (
                CompatIssue(
                    "narrowed_type", "name", ("null", "string"), ("string",),
                    "key 'name' no longer accepts type null",
                ),
            ),
        )

    def test_widened_and_changed_type(self) -> None:
        widened = check_schema_compat({"n": {"type": "string"}}, {"n": {"type": ["string", "null"]}})
        self.assertTrue(widened.is_compatible)
        changed = check_schema_compat({"n": {"type": "string"}}, {"n": {"type": "boolean"}})
        self.assertEqual(kinds(changed), [("n", "narrowed_type")])
        self.assertEqual(changed.issues[0].message, "key 'n' no longer accepts type string")

    def test_integer_is_covered_by_number(self) -> None:
        self.assertTrue(check_schema_compat({"n": {"type": "integer"}}, {"n": {"type": "number"}}).is_compatible)
        narrowed = check_schema_compat({"n": {"type": "number"}}, {"n": {"type": "integer"}})
        self.assertEqual(kinds(narrowed), [("n", "narrowed_type")])

    def test_missing_type_accepts_everything(self) -> None:
        self.assertTrue(check_schema_compat({"x": {"type": "string"}}, {"x": {}}).is_compatible)
        (issue,) = check_schema_compat({"x": {}}, {"x": {"type": "string"}}).issues
        self.assertIsNone(issue.old_types)
        self.assertEqual(issue.new_types, ("string",))
        self.assertEqual(
            issue.message,
            "key 'x' no longer accepts type array, boolean, integer, null, number, object",
        )

    def test_duplicate_type_names_are_collapsed(self) -> None:
        report = check_schema_compat({"x": {"type": ["string", "string"]}}, {"x": {"type": "string"}})
        self.assertTrue(report.is_compatible)

    def test_other_keywords_are_ignored(self) -> None:
        report = check_schema_compat(
            {"x": {"type": "string", "maxLength": 10}}, {"x": {"type": "string", "maxLength": 1}}
        )
        self.assertTrue(report.is_compatible)

    def test_deterministic_ordering(self) -> None:
        old = {
            "b": {"type": ["string", "null"]},
            "a": {"type": "integer"},
            "c": {"type": "string"},
            "d": {"type": "string"},
        }
        new = {"b": {"type": "string"}, "d": {"type": "null"}}
        forward = check_schema_compat(old, new, required=["c", "a"])
        backward = check_schema_compat(
            dict(reversed(old.items())), dict(reversed(new.items())), required=("a", "c")
        )
        self.assertEqual(forward, backward)
        self.assertEqual(
            kinds(forward),
            [("a", "removed_required"), ("b", "narrowed_type"), ("c", "removed_required"), ("d", "narrowed_type")],
        )

    def test_required_accepts_generator_and_duplicates(self) -> None:
        old = {"id": {"type": "integer"}}
        report = check_schema_compat(old, {}, required=(key for key in ["id", "id"]))
        self.assertEqual(kinds(report), [("id", "removed_required")])

    def test_does_not_mutate_inputs(self) -> None:
        old = {"x": {"type": ["string", "null"]}}
        new = {"x": {"type": ["null"]}}
        required = ["x"]
        check_schema_compat(old, new, required=required)
        self.assertEqual(old, {"x": {"type": ["string", "null"]}})
        self.assertEqual(new, {"x": {"type": ["null"]}})
        self.assertEqual(required, ["x"])

    def test_required_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat({}, {}, [])  # type: ignore[misc]

    def test_report_is_frozen(self) -> None:
        (issue,) = check_schema_compat({"x": {"type": "string"}}, {"x": {"type": "null"}}).issues
        with self.assertRaises(FrozenInstanceError):
            issue.kind = "removed_required"  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_property_maps(self) -> None:
        for old, new in (([], {}), ({}, None), ("{}", {})):
            with self.subTest(old=old, new=new), self.assertRaises(TypeError):
                check_schema_compat(old, new)  # type: ignore[arg-type]

    def test_bad_keys(self) -> None:
        for properties in ({"": {}}, {"  ": {}}, {1: {}}):
            with self.subTest(properties=properties), self.assertRaises(ValueError) as raised:
                check_schema_compat(properties, {})  # type: ignore[arg-type]
            self.assertIn("old_properties keys must be non-empty strings", str(raised.exception))

    def test_non_mapping_sub_schema(self) -> None:
        with self.assertRaises(TypeError) as raised:
            check_schema_compat({}, {"x": "string"})  # type: ignore[dict-item]
        self.assertEqual(str(raised.exception), "new_properties['x'] must be a mapping, got str")

    def test_malformed_type_shapes(self) -> None:
        for bad in ([], 3, ("string",), ["string", 1], True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                check_schema_compat({"x": {"type": bad}}, {})

    def test_unknown_type_name(self) -> None:
        with self.assertRaises(ValueError) as raised:
            check_schema_compat({"x": {"type": "str"}}, {})
        self.assertIn("old_properties['x'].type has unknown type 'str'", str(raised.exception))

    def test_bad_required(self) -> None:
        for bad in ("id", b"id", 5, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                check_schema_compat({"id": {}}, {}, required=bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_schema_compat({"id": {}}, {}, required=[1])  # type: ignore[list-item]

    def test_required_key_must_be_declared(self) -> None:
        with self.assertRaises(ValueError) as raised:
            check_schema_compat({}, {}, required=["ghost"])
        self.assertEqual(str(raised.exception), "required key 'ghost' is not declared in old_properties")


if __name__ == "__main__":
    unittest.main()
