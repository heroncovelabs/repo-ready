import dataclasses
import unittest

from repo_ready.schema_compat import SchemaChange, diff_json_schemas


def _keys(before, after) -> list[tuple[str, str, bool]]:
    return [(c.path, c.kind, c.breaking) for c in diff_json_schemas(before, after)]


def _obj(properties=None, required=None, **extra) -> dict:
    schema = {"type": "object", "properties": properties or {}}
    if required is not None:
        schema["required"] = required
    schema.update(extra)
    return schema


class TestSchemaChange(unittest.TestCase):
    def test_change_is_frozen(self) -> None:
        change = SchemaChange("#", "type_widened", False, "m")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            change.kind = "x"  # type: ignore[misc]

    def test_identical_schemas_have_no_changes(self) -> None:
        schema = _obj({"a": {"type": "string", "maxLength": 5}}, ["a"])
        self.assertEqual(diff_json_schemas(schema, dict(schema)), ())

    def test_empty_schemas_have_no_changes(self) -> None:
        self.assertEqual(diff_json_schemas({}, {}), ())


class TestProperties(unittest.TestCase):
    def test_new_required_property_is_breaking(self) -> None:
        before = _obj({"a": {"type": "string"}})
        after = _obj({"a": {"type": "string"}, "b": {"type": "string"}}, ["b"])
        self.assertEqual(_keys(before, after), [("#/properties/b", "required_added", True)])

    def test_existing_property_becoming_required_is_breaking(self) -> None:
        before = _obj({"a": {}})
        after = _obj({"a": {}}, ["a"])
        self.assertEqual(_keys(before, after), [("#/properties/a", "required_added", True)])

    def test_new_optional_property_is_safe(self) -> None:
        before = _obj({"a": {}})
        after = _obj({"a": {}, "b": {}})
        self.assertEqual(_keys(before, after), [("#/properties/b", "property_added", False)])

    def test_removed_optional_property_is_breaking(self) -> None:
        before = _obj({"a": {}, "b": {}})
        after = _obj({"a": {}})
        changes = diff_json_schemas(before, after)
        self.assertEqual(
            [(c.path, c.kind, c.breaking) for c in changes],
            [("#/properties/b", "property_removed", True)],
        )
        self.assertIn("optional property 'b'", changes[0].message)

    def test_removed_required_property_is_reported_once(self) -> None:
        before = _obj({"a": {}}, ["a"])
        after = _obj({})
        self.assertEqual(_keys(before, after), [("#/properties/a", "property_removed", True)])

    def test_dropping_required_is_safe(self) -> None:
        before = _obj({"a": {}}, ["a"])
        after = _obj({"a": {}})
        self.assertEqual(_keys(before, after), [("#/properties/a", "required_removed", False)])

    def test_property_names_are_json_pointer_escaped(self) -> None:
        self.assertEqual(
            _keys(_obj({}), _obj({"a/b~c": {}})),
            [("#/properties/a~1b~0c", "property_added", False)],
        )


class TestTypes(unittest.TestCase):
    def test_narrowed_type_is_breaking(self) -> None:
        before = {"type": ["string", "null"]}
        after = {"type": "string"}
        changes = diff_json_schemas(before, after)
        self.assertEqual(
            [(c.path, c.kind, c.breaking) for c in changes],
            [("#/type", "type_narrowed", True)],
        )
        self.assertIn("null", changes[0].message)

    def test_widened_type_is_safe(self) -> None:
        self.assertEqual(
            _keys({"type": "string"}, {"type": ["string", "null"]}),
            [("#/type", "type_widened", False)],
        )

    def test_integer_is_subsumed_by_number(self) -> None:
        self.assertEqual(
            _keys({"type": "integer"}, {"type": "number"}),
            [("#/type", "type_widened", False)],
        )
        self.assertEqual(
            _keys({"type": "number"}, {"type": "integer"}),
            [("#/type", "type_narrowed", True)],
        )

    def test_adding_or_removing_type_constraint(self) -> None:
        self.assertEqual(_keys({}, {"type": "string"}), [("#/type", "type_narrowed", True)])
        self.assertEqual(_keys({"type": "string"}, {}), [("#/type", "type_widened", False)])

    def test_swapped_type_is_both_narrowed_and_widened(self) -> None:
        self.assertEqual(
            _keys({"type": "string"}, {"type": "boolean"}),
            [("#/type", "type_narrowed", True), ("#/type", "type_widened", False)],
        )


class TestEnums(unittest.TestCase):
    def test_removed_enum_value_is_breaking(self) -> None:
        self.assertEqual(
            _keys({"enum": ["a", "b"]}, {"enum": ["a"]}),
            [("#/enum", "enum_narrowed", True)],
        )

    def test_added_enum_value_is_safe(self) -> None:
        self.assertEqual(
            _keys({"enum": ["a"]}, {"enum": ["b", "a"]}),
            [("#/enum", "enum_widened", False)],
        )

    def test_introducing_and_dropping_enum(self) -> None:
        self.assertEqual(_keys({}, {"enum": [1]}), [("#/enum", "enum_narrowed", True)])
        self.assertEqual(_keys({"enum": [1]}, {}), [("#/enum", "enum_widened", False)])

    def test_reordered_and_unhashable_values_are_equal(self) -> None:
        before = {"enum": [{"x": 1, "y": [2]}, None, 3]}
        after = {"enum": [3, None, {"y": [2], "x": 1}]}
        self.assertEqual(diff_json_schemas(before, after), ())

    def test_enum_values_are_not_echoed(self) -> None:
        secret = "hunter2"
        changes = diff_json_schemas({"enum": [secret, "ok"]}, {"enum": ["ok"]})
        self.assertEqual(len(changes), 1)
        self.assertNotIn(secret, changes[0].message)
        self.assertIn("1 value(s)", changes[0].message)


class TestBounds(unittest.TestCase):
    def test_tightened_max_length_is_breaking(self) -> None:
        changes = diff_json_schemas({"maxLength": 10}, {"maxLength": 5})
        self.assertEqual(
            changes,
            (
                SchemaChange(
                    "#/maxLength",
                    "constraint_tightened",
                    True,
                    "maxLength changed from 10 to 5",
                ),
            ),
        )

    def test_relaxed_max_length_is_safe(self) -> None:
        self.assertEqual(
            _keys({"maxLength": 5}, {"maxLength": 10}),
            [("#/maxLength", "constraint_relaxed", False)],
        )

    def test_tightened_minimum_is_breaking(self) -> None:
        self.assertEqual(
            _keys({"minimum": 0}, {"minimum": 1.5}),
            [("#/minimum", "constraint_tightened", True)],
        )

    def test_relaxed_minimum_is_safe(self) -> None:
        self.assertEqual(
            _keys({"minimum": 1}, {"minimum": -1}),
            [("#/minimum", "constraint_relaxed", False)],
        )

    def test_adding_and_removing_bounds(self) -> None:
        self.assertEqual(
            _keys({}, {"maximum": 3, "minLength": 1}),
            [
                ("#/maximum", "constraint_tightened", True),
                ("#/minLength", "constraint_tightened", True),
            ],
        )
        self.assertEqual(
            _keys({"maximum": 3, "minLength": 1}, {}),
            [
                ("#/maximum", "constraint_relaxed", False),
                ("#/minLength", "constraint_relaxed", False),
            ],
        )

    def test_equal_numeric_bounds_across_int_and_float(self) -> None:
        self.assertEqual(diff_json_schemas({"maximum": 1}, {"maximum": 1.0}), ())


class TestNesting(unittest.TestCase):
    def test_nested_properties_and_items(self) -> None:
        before = _obj(
            {
                "user": _obj({"name": {"type": "string", "maxLength": 50}}),
                "tags": {"type": "array", "items": {"enum": ["a", "b"]}},
            }
        )
        after = _obj(
            {
                "user": _obj({"name": {"type": "string", "maxLength": 20}}, ["name"]),
                "tags": {"type": "array", "items": {"enum": ["a"]}},
            }
        )
        self.assertEqual(
            _keys(before, after),
            [
                ("#/properties/tags/items/enum", "enum_narrowed", True),
                ("#/properties/user/properties/name", "required_added", True),
                ("#/properties/user/properties/name/maxLength", "constraint_tightened", True),
            ],
        )

    def test_boolean_subschema_is_unconstrained(self) -> None:
        before = _obj({"a": True})
        after = _obj({"a": {"type": "string"}})
        self.assertEqual(_keys(before, after), [("#/properties/a/type", "type_narrowed", True)])


class TestMalformedInput(unittest.TestCase):
    def test_non_mapping_arguments_raise_type_error(self) -> None:
        for bad in (None, [], "schema", 3):
            with self.assertRaises(TypeError):
                diff_json_schemas(bad, {})  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                diff_json_schemas({}, bad)  # type: ignore[arg-type]

    def test_malformed_keywords_are_ignored(self) -> None:
        before = {
            "type": 7,
            "properties": ["a"],
            "required": "a",
            "enum": "a",
            "maxLength": "10",
            "minimum": True,
            "maximum": float("nan"),
        }
        after = {
            "type": [None],
            "properties": {1: {}, "a": "bogus"},
            "required": [1, None],
            "enum": None,
            "maxLength": None,
            "minimum": False,
            "maximum": float("inf"),
        }
        self.assertEqual(_keys(before, after), [("#/properties/a", "property_added", False)])

    def test_unserializable_enum_values_do_not_crash(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        changes = diff_json_schemas({"enum": [cyclic, {1, 2}]}, {"enum": [cyclic]})
        self.assertEqual([c.kind for c in changes], ["enum_narrowed"])

    def test_cyclic_schema_terminates(self) -> None:
        before: dict = {"type": "object", "properties": {}}
        before["properties"]["self"] = before
        after: dict = {"type": "object", "properties": {}}
        after["properties"]["self"] = after
        self.assertEqual(diff_json_schemas(before, after), ())


class TestDeterminism(unittest.TestCase):
    def test_output_is_sorted_and_repeatable(self) -> None:
        before = _obj({"z": {}, "a": {"maxLength": 3}, "m": {"enum": [1, 2]}})
        after = _obj({"b": {}, "a": {"maxLength": 1}, "m": {"enum": [2]}}, ["b"])
        first = diff_json_schemas(before, after)
        self.assertIsInstance(first, tuple)
        self.assertTrue(all(isinstance(c, SchemaChange) for c in first))
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(first, diff_json_schemas(dict(reversed(before.items())), after))
        self.assertEqual(first, diff_json_schemas(before, after))
        self.assertEqual(
            [(c.path, c.kind) for c in first],
            [
                ("#/properties/a/maxLength", "constraint_tightened"),
                ("#/properties/b", "required_added"),
                ("#/properties/m/enum", "enum_narrowed"),
                ("#/properties/z", "property_removed"),
            ],
        )

    def test_inputs_are_not_mutated(self) -> None:
        before = _obj({"a": {"enum": ["x"]}}, ["a"])
        after = _obj({"a": {"enum": ["x", "y"]}})
        snapshot = (repr(before), repr(after))
        diff_json_schemas(before, after)
        self.assertEqual((repr(before), repr(after)), snapshot)


if __name__ == "__main__":
    unittest.main()
