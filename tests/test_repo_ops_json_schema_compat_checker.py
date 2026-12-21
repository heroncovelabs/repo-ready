"""Tests for the required-field and type-narrowing schema compatibility check."""

import json
import unittest

from repo_ready.repo_ops_json_schema_compat_checker import check_schema_compat, render_text


def obj(properties=None, required=None, **extra):
    schema = {"type": "object", **extra}
    if properties is not None:
        schema["properties"] = properties
    if required is not None:
        schema["required"] = required
    return schema


def found(old, new):
    return [(item.kind, item.path) for item in check_schema_compat(old, new).findings]


STRING = {"type": "string"}


class TestRequiredFieldAdded(unittest.TestCase):
    def test_existing_and_new_fields_becoming_required(self) -> None:
        old = obj({"a": STRING})
        new = obj({"a": STRING, "b": STRING}, ["b", "a"])
        self.assertEqual(
            found(old, new),
            [
                ("required_field_added", "#/properties/a"),
                ("required_field_added", "#/properties/b"),
            ],
        )

    def test_required_removed_and_optional_added_are_compatible(self) -> None:
        report = check_schema_compat(obj({"a": STRING}, ["a"]), obj({"a": STRING, "b": STRING}))
        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.is_backward_compatible)

    def test_nested_in_properties_items_and_additional_properties(self) -> None:
        def build(required):
            inner = obj({"id": STRING}, required)
            return obj(
                {"list": {"type": "array", "items": inner}, "one": inner},
                additionalProperties=inner,
            )

        self.assertEqual(
            found(build([]), build(["id"])),
            [
                ("required_field_added", "#/additionalProperties/properties/id"),
                ("required_field_added", "#/properties/list/items/properties/id"),
                ("required_field_added", "#/properties/one/properties/id"),
            ],
        )

    def test_ignored_when_objects_were_never_accepted(self) -> None:
        self.assertEqual(found({"type": "string"}, {"type": "string", "required": ["a"]}), [])


class TestTypeNarrowed(unittest.TestCase):
    def assert_narrowed(self, old_type, new_type, narrowed) -> None:
        old = obj({"a": {} if old_type is None else {"type": old_type}})
        new = obj({"a": {} if new_type is None else {"type": new_type}})
        expected = [("type_narrowed", "#/properties/a")] if narrowed else []
        self.assertEqual(found(old, new), expected, (old_type, new_type))

    def test_type_matrix(self) -> None:
        cases = [
            (["string", "null"], "string", True),
            ("string", "integer", True),
            ("number", "integer", True),
            (None, "string", True),
            ("integer", "number", False),
            ("string", ["string", "null"], False),
            ("string", None, False),
            (["null", "string"], ["string", "null"], False),
        ]
        for old_type, new_type, narrowed in cases:
            with self.subTest(old=old_type, new=new_type):
                self.assert_narrowed(old_type, new_type, narrowed)

    def test_root_type(self) -> None:
        self.assertEqual(found({"type": ["object", "null"]}, obj()), [("type_narrowed", "#")])

    def test_false_schemas(self) -> None:
        self.assertEqual(found(obj({"a": True}), obj({"a": False})), [("type_narrowed", "#/properties/a")])
        self.assertEqual(found(obj({"a": False}), obj({"a": STRING})), [])

    def test_closing_additional_properties(self) -> None:
        self.assertEqual(
            found(obj(), obj(additionalProperties=False)),
            [("type_narrowed", "#/additionalProperties")],
        )

    def test_removed_property_falls_back_to_additional_properties(self) -> None:
        old = obj({"a": STRING}, additionalProperties=False)
        self.assertEqual(
            found(old, obj(additionalProperties=False)), [("type_narrowed", "#/properties/a")]
        )
        self.assertEqual(found(obj({"a": STRING}), obj()), [])

    def test_new_property_narrowing_typed_additional_or_required_name(self) -> None:
        narrowed = [("type_narrowed", "#/properties/a")]
        self.assertEqual(
            found(
                obj(additionalProperties=STRING),
                obj({"a": {"type": "null"}}, additionalProperties=STRING),
            ),
            narrowed,
        )
        self.assertEqual(found(obj(required=["a"]), obj({"a": STRING}, ["a"])), narrowed)

    def test_newly_typed_items(self) -> None:
        old = obj({"a": {"type": "array"}})
        new = obj({"a": {"type": "array", "items": STRING}})
        self.assertEqual(found(old, new), [("type_narrowed", "#/properties/a/items")])


class TestUnchecked(unittest.TestCase):
    def test_changed_ref_needs_review(self) -> None:
        report = check_schema_compat(obj({"a": {"$ref": "#/x"}}), obj({"a": {"$ref": "#/y"}}))
        self.assertEqual(report.status, "REVIEW")
        self.assertFalse(report.is_backward_compatible)
        self.assertEqual(report.unchecked, ("#/properties/a/$ref",))

    def test_unchanged_ref_passes(self) -> None:
        schema = obj({"a": {"$ref": "#/x"}})
        self.assertEqual(check_schema_compat(schema, schema).status, "PASS")

    def test_changed_tuple_items_need_review(self) -> None:
        old = obj({"a": {"type": "array", "items": [STRING]}})
        new = obj({"a": {"type": "array", "items": [{"type": "null"}]}})
        self.assertEqual(check_schema_compat(old, new).unchecked, ("#/properties/a/items",))


class TestInputAndOutput(unittest.TestCase):
    def test_json_text_and_escaped_pointer(self) -> None:
        old = json.dumps(obj({"a/b~c": STRING}))
        new = json.dumps(obj({"a/b~c": STRING}, ["a/b~c"]))
        self.assertEqual(found(old, new), [("required_field_added", "#/properties/a~1b~0c")])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            check_schema_compat("[]", {})
        for bad in (
            "{",
            {"type": "text"},
            {"type": []},
            {"required": "a"},
            {"properties": []},
            {"properties": {"a": 1}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_schema_compat({}, bad)

    def test_deterministic_across_key_order(self) -> None:
        old = obj({"a": STRING, "b": STRING})
        first = obj({"a": {"type": "null"}, "b": {"type": "null"}}, ["a", "b"])
        second = obj({"b": {"type": "null"}, "a": {"type": "null"}}, ["b", "a"])
        self.assertEqual(
            check_schema_compat(old, first).to_dict(), check_schema_compat(old, second).to_dict()
        )

    def test_to_dict_and_render_text(self) -> None:
        report = check_schema_compat(obj(), obj(required=["id"]))
        self.assertEqual(
            report.to_dict(),
            {
                "status": "FAIL",
                "is_backward_compatible": False,
                "findings": [
                    {
                        "kind": "required_field_added",
                        "path": "#/properties/id",
                        "message": "#/properties/id is now required",
                    }
                ],
                "unchecked": [],
            },
        )
        self.assertEqual(
            render_text(report),
            "Graded schema compatibility: FAIL\n"
            "[required_field_added] #/properties/id is now required\n"
            "Scope: required field additions and type narrowing only.\n"
            "The Ormas team\n",
        )


if __name__ == "__main__":
    unittest.main()
