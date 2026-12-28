import copy

import pytest

from repo_ready.d28a_schema_compat_189 import (
    NARROWED_TYPE,
    REMOVED_REQUIRED,
    CompatIssue,
    PropertySpec,
    check_compat,
    parse_property_map,
)


def test_identical_maps_are_compatible():
    schema = {"id": {"type": "integer", "required": True}, "name": {"type": "string"}}
    report = check_compat(schema, schema)
    assert report.compatible
    assert report.issues == ()


def test_empty_maps_are_compatible():
    assert check_compat({}, {}).compatible


def test_adding_properties_is_compatible():
    old = {}
    new = {"id": {"type": "integer", "required": True}}
    assert check_compat(old, new).compatible


def test_removed_required_key_is_flagged():
    old = {"id": {"type": "integer", "required": True}}
    report = check_compat(old, {})
    assert not report.compatible
    assert report.issues == (
        CompatIssue(REMOVED_REQUIRED, "id", "required property was removed"),
    )


def test_removed_optional_key_is_allowed():
    old = {"nick": {"type": "string"}, "alias": {"type": "string", "required": False}}
    assert check_compat(old, {}).compatible


def test_required_flag_change_alone_is_not_flagged():
    old = {"id": {"type": "integer", "required": True}}
    new = {"id": {"type": "integer"}}
    assert check_compat(old, new).compatible


def test_narrowed_type_is_flagged_with_lost_types_sorted():
    old = {"value": {"type": ["string", "null", "array"]}}
    new = {"value": {"type": "string"}}
    assert check_compat(old, new).issues == (
        CompatIssue(NARROWED_TYPE, "value", "no longer accepts array, null"),
    )


def test_changed_type_is_flagged():
    old = {"count": {"type": "string"}}
    new = {"count": {"type": "boolean"}}
    assert check_compat(old, new).issues == (
        CompatIssue(NARROWED_TYPE, "count", "no longer accepts string"),
    )


def test_widened_type_is_compatible():
    old = {"value": {"type": "string"}}
    new = {"value": {"type": ["null", "string"]}}
    assert check_compat(old, new).compatible


def test_integer_to_number_is_widening():
    old = {"n": {"type": "integer"}}
    new = {"n": {"type": "number"}}
    assert check_compat(old, new).compatible


def test_number_to_integer_is_narrowing():
    old = {"n": {"type": "number"}}
    new = {"n": {"type": "integer"}}
    assert check_compat(old, new).issues == (
        CompatIssue(NARROWED_TYPE, "n", "no longer accepts number"),
    )


def test_type_list_order_does_not_matter():
    old = {"v": {"type": ["string", "null"]}}
    new = {"v": {"type": ("null", "string")}}
    assert check_compat(old, new).compatible


def test_extra_schema_keys_are_ignored():
    old = {"v": {"type": "string", "description": "old", "maxLength": 3}}
    new = {"v": {"type": "string", "title": "new"}}
    assert check_compat(old, new).compatible


def test_issues_are_sorted_by_key_then_kind():
    old = {
        "zeta": {"type": "string", "required": True},
        "alpha": {"type": ["string", "null"]},
        "mid": {"type": "object", "required": True},
    }
    new = {"alpha": {"type": "string"}, "mid": {"type": "array", "required": True}}
    report = check_compat(old, new)
    assert [(i.key, i.kind) for i in report.issues] == [
        ("alpha", NARROWED_TYPE),
        ("mid", NARROWED_TYPE),
        ("zeta", REMOVED_REQUIRED),
    ]


def test_output_is_deterministic_regardless_of_insertion_order():
    old_a = {"b": {"type": "string", "required": True}, "a": {"type": "number"}}
    old_b = dict(reversed(list(old_a.items())))
    new = {"a": {"type": "integer"}}
    assert check_compat(old_a, new) == check_compat(old_b, new)


def test_inputs_are_not_mutated():
    old = {"a": {"type": ["string", "null"], "required": True}}
    new = {"a": {"type": "string"}}
    old_copy, new_copy = copy.deepcopy(old), copy.deepcopy(new)
    check_compat(old, new)
    assert old == old_copy
    assert new == new_copy


def test_parse_property_map_returns_specs():
    parsed = parse_property_map({"a": {"type": ["string", "null"], "required": True}})
    assert parsed == {"a": PropertySpec(frozenset({"string", "null"}), True)}


def test_report_is_immutable():
    report = check_compat({}, {})
    with pytest.raises(AttributeError):
        report.issues = ()


@pytest.mark.parametrize("bad", [None, [], "schema", 3])
def test_non_mapping_schema_raises_type_error(bad):
    with pytest.raises(TypeError, match="old schema must be a mapping"):
        check_compat(bad, {})


def test_new_schema_is_validated_too():
    with pytest.raises(TypeError, match="new schema must be a mapping"):
        check_compat({}, None)


def test_non_string_key_raises():
    with pytest.raises(TypeError, match="property names must be strings"):
        check_compat({1: {"type": "string"}}, {})


def test_empty_key_raises():
    with pytest.raises(ValueError, match="property names must be non-empty"):
        check_compat({"": {"type": "string"}}, {})


def test_non_mapping_spec_raises():
    with pytest.raises(TypeError, match="property 'a' must be a mapping"):
        check_compat({"a": "string"}, {})


def test_missing_type_raises():
    with pytest.raises(ValueError, match="property 'a' is missing 'type'"):
        check_compat({"a": {"required": True}}, {})


@pytest.mark.parametrize("bad", [1, None, {"string": True}])
def test_bad_type_container_raises(bad):
    with pytest.raises(TypeError, match="'type' must be a string or a list"):
        check_compat({"a": {"type": bad}}, {})


def test_empty_type_list_raises():
    with pytest.raises(ValueError, match="'type' must not be empty"):
        check_compat({"a": {"type": []}}, {})


def test_non_string_type_entry_raises():
    with pytest.raises(TypeError, match="'type' entries must be strings"):
        check_compat({"a": {"type": ["string", 1]}}, {})


@pytest.mark.parametrize("bad", ["str", "", "String", ["string", "date"]])
def test_unknown_type_raises(bad):
    with pytest.raises(ValueError, match="unknown type"):
        check_compat({"a": {"type": bad}}, {})


def test_duplicate_type_entries_raise():
    with pytest.raises(ValueError, match="must not repeat entries"):
        check_compat({"a": {"type": ["string", "string"]}}, {})


@pytest.mark.parametrize("bad", [1, 0, "yes", None])
def test_non_bool_required_raises(bad):
    with pytest.raises(TypeError, match="'required' must be a boolean"):
        check_compat({"a": {"type": "string", "required": bad}}, {})


def test_custom_label_appears_in_errors():
    with pytest.raises(TypeError, match="payload must be a mapping"):
        parse_property_map(None, label="payload")
