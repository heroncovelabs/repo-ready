import unittest

from repo_ready.json_schema_compat_checker import (
    RULE_ENUM_NARROWED,
    RULE_PROPERTY_REMOVED,
    RULE_REQUIRED_ADDED,
    check_schema_compat,
    is_backward_compatible,
    render_report,
)


def obj(props, required=()):
    return {"type": "object", "properties": props, "required": list(required)}


class TestCompat(unittest.TestCase):
    def test_identical_is_compatible(self) -> None:
        s = obj({"a": {"type": "string"}}, ["a"])
        self.assertEqual(check_schema_compat(s, s), [])
        self.assertTrue(is_backward_compatible(s, s))

    def test_newly_required(self) -> None:
        old = obj({"a": {}, "b": {}}, ["a"])
        new = obj({"a": {}, "b": {}}, ["a", "b"])
        issues = check_schema_compat(old, new)
        self.assertEqual([(i.rule, i.path) for i in issues],
                         [(RULE_REQUIRED_ADDED, "#/required/b")])

    def test_required_removed_is_fine(self) -> None:
        old = obj({"a": {}}, ["a"])
        new = obj({"a": {}}, [])
        self.assertEqual(check_schema_compat(old, new), [])

    def test_new_optional_property_is_fine(self) -> None:
        self.assertEqual(check_schema_compat(obj({"a": {}}), obj({"a": {}, "b": {}})), [])

    def test_removed_property(self) -> None:
        issues = check_schema_compat(obj({"a": {}, "b": {}}), obj({"a": {}}))
        self.assertEqual([(i.rule, i.path) for i in issues],
                         [(RULE_PROPERTY_REMOVED, "#/properties/b")])

    def test_enum_narrowed(self) -> None:
        old = obj({"k": {"enum": ["x", "y", "z"]}})
        new = obj({"k": {"enum": ["x"]}})
        issues = check_schema_compat(old, new)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].rule, RULE_ENUM_NARROWED)
        self.assertEqual(issues[0].path, "#/properties/k/enum")
        self.assertIn('"y"', issues[0].message)
        self.assertIn('"z"', issues[0].message)

    def test_enum_widened_or_reordered_is_fine(self) -> None:
        old = {"enum": [1, 2]}
        self.assertEqual(check_schema_compat(old, {"enum": [2, 1, 3]}), [])

    def test_enum_distinguishes_types(self) -> None:
        issues = check_schema_compat({"enum": [1]}, {"enum": ["1"]})
        self.assertEqual(len(issues), 1)

    def test_nested_and_items_and_defs(self) -> None:
        old = {
            "type": "array",
            "items": obj({"id": {}, "tag": {"enum": ["a", "b"]}}),
            "$defs": {"D": obj({"q": {}})},
        }
        new = {
            "type": "array",
            "items": obj({"tag": {"enum": ["a"]}}, ["tag"]),
            "$defs": {"D": obj({})},
        }
        got = [(i.rule, i.path) for i in check_schema_compat(old, new)]
        self.assertEqual(got, [
            (RULE_PROPERTY_REMOVED, "#/$defs/D/properties/q"),
            (RULE_PROPERTY_REMOVED, "#/items/properties/id"),
            (RULE_ENUM_NARROWED, "#/items/properties/tag/enum"),
            (RULE_REQUIRED_ADDED, "#/items/required/tag"),
        ])

    def test_deterministic(self) -> None:
        old = obj({"a": {}, "b": {}, "c": {}})
        new = obj({})
        self.assertEqual(check_schema_compat(old, new), check_schema_compat(old, new))
        paths = [i.path for i in check_schema_compat(old, new)]
        self.assertEqual(paths, sorted(paths))

    def test_non_mapping_inputs_are_ignored(self) -> None:
        self.assertEqual(check_schema_compat(True, {"required": ["a"]}), [])
        self.assertEqual(check_schema_compat(None, None), [])
        self.assertEqual(check_schema_compat({"required": "a"}, {"required": ["a"]})[0].rule,
                         RULE_REQUIRED_ADDED)

    def test_report_and_to_dict(self) -> None:
        self.assertEqual(render_report([]), "Schema is backwards compatible.")
        issues = check_schema_compat(obj({"a": {}}), obj({}))
        text = render_report(issues)
        self.assertIn("1 breaking change(s):", text)
        self.assertIn("[property-removed]", text)
        self.assertEqual(issues[0].to_dict()["rule"], RULE_PROPERTY_REMOVED)


if __name__ == "__main__":
    unittest.main()
