import copy
from types import MappingProxyType

import pytest

from repo_ready.d28a_schema_compat_049 import (
    JSON_TYPES,
    NARROWED_TYPE,
    REMOVED_REQUIRED,
    CompatIssue,
    CompatReport,
    check_schema_compat,
)


def test_identical_maps_are_compatible():
    props = {"id": {"type": "integer", "required": True}, "name": {"type": "string"}}
    report = check_schema_compat(props, props)
    assert report == CompatReport(issues=())
    assert report.compatible


def test_empty_maps_are_compatible():
    assert check_schema_compat({}, {}).compatible


def test_adding_properties_is_compatible():
    old = {}
    new = {"id": {"type": "integer", "required": True}}
    assert check_schema_compat(old, new).compatible


def test_removed_required_property_is_flagged():
    old = {"id": {"type": "integer", "required": True}}
    report = check_schema_compat(old, {})
    assert report.issues == (
        CompatIssue(
            kind=REMOVED_REQUIRED,
            key="id",
            message="required property 'id' was removed",
            old_types=("integer",),
            new_types=(),
        ),
    )
    assert not report.compatible


def test_removed_optional_property_is_compatible():
    old = {"note": {"type": "string"}, "tag": {"type": "string", "required": False}}
    assert check_schema_compat(old, {}).compatible


def test_narrowed_type_is_flagged():
    old = {"value": {"type": ["string", "null"]}}
    new = {"value": {"type": "string"}}
    (issue,) = check_schema_compat(old, new).issues
    assert issue.kind == NARROWED_TYPE
    assert issue.key == "value"
    assert issue.old_types == ("null", "string")
    assert issue.new_types == ("string",)
    assert issue.message == "property 'value' no longer accepts type(s) null"


def test_changed_type_is_flagged_as_narrowing():
    old = {"count": {"type": "string"}}
    new = {"count": {"type": "boolean"}}
    (issue,) = check_schema_compat(old, new).issues
    assert issue.kind == NARROWED_TYPE
    assert issue.message == "property 'count' no longer accepts type(s) string"


def test_widened_type_is_compatible():
    old = {"value": {"type": "string"}}
    new = {"value": {"type": ["null", "string"]}}
    assert check_schema_compat(old, new).compatible


def test_integer_to_number_widens():
    old = {"n": {"type": "integer"}}
    new = {"n": {"type": "number"}}
    assert check_schema_compat(old, new).compatible


def test_number_to_integer_narrows():
    old = {"n": {"type": "number"}}
    new = {"n": {"type": "integer"}}
    (issue,) = check_schema_compat(old, new).issues
    assert issue.kind == NARROWED_TYPE
    assert issue.old_types == ("number",)
    assert issue.new_types == ("integer",)


def test_untyped_to_typed_narrows():
    old = {"any": {}}
    new = {"any": {"type": "string"}}
    (issue,) = check_schema_compat(old, new).issues
    assert issue.old_types == tuple(sorted(JSON_TYPES))
    assert issue.message == (
        "property 'any' no longer accepts type(s) "
        "array, boolean, integer, null, number, object"
    )


def test_typed_to_untyped_is_compatible():
    old = {"any": {"type": "string"}}
    new = {"any": {}}
    assert check_schema_compat(old, new).compatible


def test_type_tuple_and_extra_spec_keys_are_accepted():
    old = {"x": {"type": ("string", "null"), "description": "ignored"}}
    new = {"x": {"type": ["null", "string"], "format": "date"}}
    assert check_schema_compat(old, new).compatible


def test_required_flag_change_alone_is_compatible():
    old = {"x": {"type": "string", "required": True}}
    new = {"x": {"type": "string", "required": False}}
    assert check_schema_compat(old, new).compatible


def test_issues_are_sorted_by_key_then_kind():
    old = {
        "zeta": {"type": "string", "required": True},
        "alpha": {"type": ["string", "null"]},
        "mid": {"type": "number", "required": True},
    }
    new = {"alpha": {"type": "string"}, "mid": {"type": "integer"}}
    report = check_schema_compat(old, new)
    assert [(i.key, i.kind) for i in report.issues] == [
        ("alpha", NARROWED_TYPE),
        ("mid", NARROWED_TYPE),
        ("zeta", REMOVED_REQUIRED),
    ]


def test_output_is_independent_of_input_order():
    old_a = {"b": {"type": "string", "required": True}, "a": {"type": "number"}}
    old_b = dict(reversed(list(old_a.items())))
    new = {"a": {"type": "integer"}}
    assert check_schema_compat(old_a, new) == check_schema_compat(old_b, new)


def test_inputs_are_not_mutated():
    old = {"a": {"type": ["string", "null"], "required": True}}
    new = {"a": {"type": ["string"]}}
    old_copy, new_copy = copy.deepcopy(old), copy.deepcopy(new)
    check_schema_compat(old, new)
    assert old == old_copy
    assert new == new_copy


def test_read_only_mappings_are_accepted():
    old = MappingProxyType({"a": MappingProxyType({"type": "string", "required": True})})
    assert check_schema_compat(old, MappingProxyType({})).issues[0].kind == REMOVED_REQUIRED


@pytest.mark.parametrize("bad", [None, [], "props", 3])
def test_non_mapping_property_map_raises_type_error(bad):
    with pytest.raises(TypeError, match="old properties must be a mapping"):
        check_schema_compat(bad, {})
    with pytest.raises(TypeError, match="new properties must be a mapping"):
        check_schema_compat({}, bad)


def test_non_string_property_name_raises_type_error():
    with pytest.raises(TypeError, match="old property names must be strings, got int"):
        check_schema_compat({1: {"type": "string"}}, {})


def test_empty_property_name_raises_value_error():
    with pytest.raises(ValueError, match="new property names must not be empty"):
        check_schema_compat({}, {"": {"type": "string"}})


@pytest.mark.parametrize("bad", [None, "string", ["string"]])
def test_non_mapping_spec_raises_type_error(bad):
    with pytest.raises(TypeError, match="old property 'a' spec must be a mapping"):
        check_schema_compat({"a": bad}, {})


@pytest.mark.parametrize("bad", [1, "yes", None])
def test_non_bool_required_raises_type_error(bad):
    with pytest.raises(TypeError, match="'required' must be a bool"):
        check_schema_compat({"a": {"type": "string", "required": bad}}, {})


@pytest.mark.parametrize("bad", [None, 5, {"string"}, {"t": "string"}])
def test_invalid_type_container_raises_type_error(bad):
    with pytest.raises(TypeError, match="'type' must be a string or a list"):
        check_schema_compat({"a": {"type": bad}}, {})


def test_non_string_type_entry_raises_type_error():
    with pytest.raises(TypeError, match="'type' entries must be strings, got int"):
        check_schema_compat({"a": {"type": ["string", 1]}}, {})


@pytest.mark.parametrize("bad", ["", [], ()])
def test_empty_type_raises_value_error(bad):
    with pytest.raises(ValueError, match="old property 'a'"):
        check_schema_compat({"a": {"type": bad}}, {})


def test_unknown_type_raises_value_error():
    with pytest.raises(ValueError, match="new property 'a' has unknown type 'str'"):
        check_schema_compat({}, {"a": {"type": "str"}})


def test_duplicate_type_raises_value_error():
    with pytest.raises(ValueError, match="lists type 'string' more than once"):
        check_schema_compat({"a": {"type": ["string", "string"]}}, {})
