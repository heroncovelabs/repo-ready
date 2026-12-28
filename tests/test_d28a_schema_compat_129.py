"""Tests for the schema backward-compatibility checker (variant d28a-129)."""

import copy
from types import MappingProxyType

import pytest

from repo_ready.d28a_schema_compat_129 import (
    JSON_TYPES,
    NARROWED_TYPE,
    REMOVED_REQUIRED,
    CompatIssue,
    CompatReport,
    check_schema_compat,
)


def kinds(report: CompatReport) -> list[tuple[str, str]]:
    return [(issue.key, issue.kind) for issue in report.issues]


class TestHappyPaths:
    def test_identical_maps_are_compatible(self) -> None:
        props = {"id": {"type": "integer", "required": True}, "name": {"type": "string"}}
        report = check_schema_compat(props, props)
        assert report.compatible
        assert report.issues == ()

    def test_removed_required_key_is_flagged(self) -> None:
        report = check_schema_compat(
            {"id": {"type": "integer", "required": True}}, {}
        )
        assert report.issues == (
            CompatIssue(
                key="id",
                kind=REMOVED_REQUIRED,
                old_types=("integer",),
                new_types=(),
                message="required property 'id' was removed",
            ),
        )
        assert not report.compatible

    def test_removed_optional_key_is_compatible(self) -> None:
        report = check_schema_compat(
            {"note": {"type": "string"}, "tag": {"type": "string", "required": False}},
            {},
        )
        assert report.compatible

    def test_added_keys_are_compatible(self) -> None:
        report = check_schema_compat(
            {"id": {"type": "integer"}},
            {"id": {"type": "integer"}, "extra": {"type": "string", "required": True}},
        )
        assert report.compatible

    def test_narrowed_type_is_flagged(self) -> None:
        report = check_schema_compat(
            {"value": {"type": ["string", "null"]}},
            {"value": {"type": "string"}},
        )
        (issue,) = report.issues
        assert issue.kind == NARROWED_TYPE
        assert issue.old_types == ("null", "string")
        assert issue.new_types == ("string",)
        assert issue.message == "property 'value' no longer accepts type(s) null"

    def test_changed_type_is_narrowing(self) -> None:
        report = check_schema_compat(
            {"value": {"type": "string"}}, {"value": {"type": "boolean"}}
        )
        assert kinds(report) == [("value", NARROWED_TYPE)]

    def test_widened_type_is_compatible(self) -> None:
        report = check_schema_compat(
            {"value": {"type": "string"}},
            {"value": {"type": ["string", "null"]}},
        )
        assert report.compatible

    def test_integer_to_number_is_widening(self) -> None:
        report = check_schema_compat(
            {"n": {"type": "integer"}}, {"n": {"type": "number"}}
        )
        assert report.compatible

    def test_number_to_integer_is_narrowing(self) -> None:
        report = check_schema_compat(
            {"n": {"type": "number"}}, {"n": {"type": "integer"}}
        )
        (issue,) = report.issues
        assert issue.kind == NARROWED_TYPE
        assert issue.message == "property 'n' no longer accepts type(s) number"

    def test_untyped_to_typed_is_narrowing(self) -> None:
        report = check_schema_compat({"any": {}}, {"any": {"type": "string"}})
        (issue,) = report.issues
        assert issue.old_types == tuple(sorted(JSON_TYPES))
        assert issue.new_types == ("string",)

    def test_typed_to_untyped_is_widening(self) -> None:
        report = check_schema_compat({"x": {"type": "object"}}, {"x": {}})
        assert report.compatible

    def test_required_to_optional_is_compatible(self) -> None:
        report = check_schema_compat(
            {"id": {"type": "string", "required": True}},
            {"id": {"type": "string"}},
        )
        assert report.compatible

    def test_extra_record_keys_are_ignored(self) -> None:
        report = check_schema_compat(
            {"id": {"type": "string", "description": "old", "format": "uuid"}},
            {"id": {"type": "string", "description": "new"}},
        )
        assert report.compatible

    def test_tuple_type_list_is_accepted(self) -> None:
        report = check_schema_compat(
            {"v": {"type": ("string", "null")}}, {"v": {"type": ["null", "string"]}}
        )
        assert report.compatible

    def test_any_mapping_is_accepted(self) -> None:
        old = MappingProxyType({"id": MappingProxyType({"required": True})})
        report = check_schema_compat(old, MappingProxyType({}))
        assert kinds(report) == [("id", REMOVED_REQUIRED)]


class TestEdgeCases:
    def test_both_empty(self) -> None:
        report = check_schema_compat({}, {})
        assert report == CompatReport(issues=())
        assert report.compatible

    def test_empty_old_is_always_compatible(self) -> None:
        assert check_schema_compat({}, {"a": {"required": True}}).compatible

    def test_all_types_to_single_type_lists_every_lost_type(self) -> None:
        report = check_schema_compat(
            {"v": {"type": sorted(JSON_TYPES)}}, {"v": {"type": "null"}}
        )
        (issue,) = report.issues
        assert issue.message == (
            "property 'v' no longer accepts type(s) "
            "array, boolean, integer, number, object, string"
        )

    def test_output_is_sorted_by_key(self) -> None:
        old = {
            "zeta": {"type": "string", "required": True},
            "alpha": {"type": "number"},
            "mid": {"required": True},
        }
        new = {"alpha": {"type": "integer"}}
        assert kinds(check_schema_compat(old, new)) == [
            ("alpha", NARROWED_TYPE),
            ("mid", REMOVED_REQUIRED),
            ("zeta", REMOVED_REQUIRED),
        ]

    def test_output_does_not_depend_on_insertion_order(self) -> None:
        old = {"b": {"required": True}, "a": {"type": "string", "required": True}}
        reversed_old = dict(reversed(list(old.items())))
        assert check_schema_compat(old, {}) == check_schema_compat(reversed_old, {})

    def test_inputs_are_not_mutated(self) -> None:
        old = {"a": {"type": ["string", "null"], "required": True}}
        new = {"a": {"type": ["string"]}}
        old_copy, new_copy = copy.deepcopy(old), copy.deepcopy(new)
        check_schema_compat(old, new)
        assert old == old_copy
        assert new == new_copy

    def test_results_are_frozen(self) -> None:
        report = check_schema_compat({"a": {"required": True}}, {})
        with pytest.raises(AttributeError):
            report.issues = ()  # type: ignore[misc]
        with pytest.raises(AttributeError):
            report.issues[0].key = "b"  # type: ignore[misc]


class TestInvalidInput:
    @pytest.mark.parametrize("bad", [None, [], "props", 3])
    def test_map_must_be_mapping(self, bad: object) -> None:
        with pytest.raises(TypeError, match="old must be a mapping"):
            check_schema_compat(bad, {})  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="new must be a mapping"):
            check_schema_compat({}, bad)  # type: ignore[arg-type]

    def test_property_name_must_be_string(self) -> None:
        with pytest.raises(TypeError, match="property names must be strings, got int"):
            check_schema_compat({1: {}}, {})  # type: ignore[dict-item]

    def test_property_name_must_be_non_empty(self) -> None:
        with pytest.raises(ValueError, match="new property names must be non-empty"):
            check_schema_compat({}, {"": {}})

    @pytest.mark.parametrize("bad", [None, "string", ["string"], 0])
    def test_record_must_be_mapping(self, bad: object) -> None:
        with pytest.raises(TypeError, match=r"old\['id'\] must be a mapping"):
            check_schema_compat({"id": bad}, {})  # type: ignore[dict-item]

    @pytest.mark.parametrize("bad", [1, 0, "yes", None])
    def test_required_must_be_bool(self, bad: object) -> None:
        with pytest.raises(TypeError, match=r"\['required'\] must be a bool"):
            check_schema_compat({"id": {"required": bad}}, {})

    @pytest.mark.parametrize("bad", [None, 5, {"string"}, {"a": "b"}])
    def test_type_must_be_string_or_list(self, bad: object) -> None:
        with pytest.raises(TypeError, match="must be a string or a list of strings"):
            check_schema_compat({"id": {"type": bad}}, {})

    def test_type_entries_must_be_strings(self) -> None:
        with pytest.raises(TypeError, match="entries must be strings, got int"):
            check_schema_compat({}, {"id": {"type": ["string", 1]}})

    def test_empty_type_list_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="must not be an empty list"):
            check_schema_compat({"id": {"type": []}}, {})

    @pytest.mark.parametrize("bad", ["str", "String", "", "float"])
    def test_unknown_type_is_rejected(self, bad: str) -> None:
        with pytest.raises(ValueError, match="unknown JSON type"):
            check_schema_compat({"id": {"type": bad}}, {})

    def test_duplicate_type_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="lists a type more than once"):
            check_schema_compat({"id": {"type": ["string", "string"]}}, {})
