import copy
import math
from types import MappingProxyType

import pytest

from repo_ready.d28a_manifest_diff_141 import (
    FieldChange,
    ManifestDiff,
    ManifestError,
    diff_manifests,
)


def test_identical_manifests_have_no_changes():
    manifest = {"name": "app", "version": "1.2.0", "build": {"sha": "abc", "tags": ["a"]}}
    diff = diff_manifests(manifest, copy.deepcopy(manifest))
    assert diff == ManifestDiff((), (), ())
    assert diff.is_empty
    assert diff.entries == ()


def test_empty_manifests():
    assert diff_manifests({}, {}).is_empty


def test_all_fields_added_from_empty():
    diff = diff_manifests({}, {"version": "1.0.0", "name": "app"})
    assert diff.added == (
        FieldChange(("name",), "added", None, "app"),
        FieldChange(("version",), "added", None, "1.0.0"),
    )
    assert diff.removed == ()
    assert diff.changed == ()


def test_all_fields_removed_to_empty():
    diff = diff_manifests({"version": "1.0.0", "name": "app"}, {})
    assert diff.removed == (
        FieldChange(("name",), "removed", "app", None),
        FieldChange(("version",), "removed", "1.0.0", None),
    )
    assert diff.added == ()


def test_added_removed_and_changed_fields():
    before = {"name": "app", "version": "1.0.0", "channel": "beta"}
    after = {"name": "app", "version": "1.1.0", "notes": "fixes"}
    diff = diff_manifests(before, after)
    assert diff.added == (FieldChange(("notes",), "added", None, "fixes"),)
    assert diff.removed == (FieldChange(("channel",), "removed", "beta", None),)
    assert diff.changed == (FieldChange(("version",), "changed", "1.0.0", "1.1.0"),)
    assert not diff.is_empty


def test_entries_are_sorted_by_path_across_kinds():
    before = {"b": 1, "d": 1, "a": {"y": 1}}
    after = {"c": 1, "d": 2, "a": {"x": 1}}
    diff = diff_manifests(before, after)
    assert [(c.field, c.kind) for c in diff.entries] == [
        ("a.x", "added"),
        ("a.y", "removed"),
        ("b", "removed"),
        ("c", "added"),
        ("d", "changed"),
    ]


def test_output_is_independent_of_key_insertion_order():
    before = {"z": 1, "a": 1, "m": {"q": 1, "b": 2}}
    after = {"a": 2, "z": 3, "m": {"b": 3, "q": 4}, "k": 0}
    reordered_before = dict(reversed(list(before.items())))
    reordered_after = dict(reversed(list(after.items())))
    assert diff_manifests(before, after) == diff_manifests(reordered_before, reordered_after)
    assert [c.field for c in diff_manifests(before, after).entries] == [
        "a",
        "k",
        "m.b",
        "m.q",
        "z",
    ]


def test_nested_mappings_are_reported_by_path():
    before = {"release": {"version": "1.0.0", "artifacts": {"linux": "a.tar"}}}
    after = {"release": {"version": "1.0.0", "artifacts": {"linux": "b.tar"}}}
    diff = diff_manifests(before, after)
    assert diff.entries == (
        FieldChange(("release", "artifacts", "linux"), "changed", "a.tar", "b.tar"),
    )
    assert diff.entries[0].field == "release.artifacts.linux"


def test_sorting_uses_path_segments_not_joined_strings():
    # "a.b" joined would sort after "a-b" by string, but ("a", "b") sorts before ("a-b",).
    diff = diff_manifests({}, {"a-b": 1, "a": {"b": 2}})
    assert [c.path for c in diff.entries] == [("a", "b"), ("a-b",)]


def test_mapping_replaced_by_scalar():
    diff = diff_manifests({"meta": {"owner": "x"}}, {"meta": "none"})
    assert diff.entries == (
        FieldChange(("meta",), "added", None, "none"),
        FieldChange(("meta", "owner"), "removed", "x", None),
    )


def test_empty_nested_mapping_is_a_leaf_value():
    diff = diff_manifests({"extra": {}}, {})
    assert diff.removed == (FieldChange(("extra",), "removed", {}, None),)
    assert diff_manifests({"extra": {}}, {"extra": {}}).is_empty


def test_lists_are_compared_as_whole_values():
    diff = diff_manifests({"tags": ["a", "b"]}, {"tags": ["b", "a"]})
    assert diff.changed == (FieldChange(("tags",), "changed", ["a", "b"], ["b", "a"]),)
    assert diff_manifests({"tags": ["a", {"k": 1}]}, {"tags": ["a", {"k": 1}]}).is_empty


def test_list_and_tuple_with_same_items_are_equal():
    assert diff_manifests({"tags": ["a", 1]}, {"tags": ("a", 1)}).is_empty


@pytest.mark.parametrize(
    "old, new",
    [
        (1, 1.0),
        (1, True),
        (0, False),
        (0, None),
        ("1", 1),
        ([1], [True]),
        ({}, []),
    ],
)
def test_values_are_compared_strictly_by_type(old, new):
    diff = diff_manifests({"v": old}, {"v": new})
    assert diff.changed == (FieldChange(("v",), "changed", old, new),)


def test_none_values_are_distinguished_from_missing_fields():
    diff = diff_manifests({}, {"notes": None})
    assert diff.added == (FieldChange(("notes",), "added", None, None),)
    assert diff_manifests({"notes": None}, {"notes": None}).is_empty


@pytest.mark.parametrize("value", [0, -1, 2**63, -(2**63), 0.0, -0.0, 1e308, "", "é"])
def test_boundary_scalar_values_are_accepted(value):
    assert diff_manifests({"v": value}, {"v": value}).is_empty


def test_non_dict_mappings_are_accepted():
    before = MappingProxyType({"version": "1"})
    after = MappingProxyType({"version": "2"})
    assert diff_manifests(before, after).changed == (
        FieldChange(("version",), "changed", "1", "2"),
    )


def test_inputs_are_not_mutated():
    before = {"a": {"b": [1, 2]}, "c": 1}
    after = {"a": {"b": [1]}, "d": 2}
    snapshot = copy.deepcopy((before, after))
    diff_manifests(before, after)
    assert (before, after) == snapshot


def test_repeated_calls_are_deterministic():
    before = {"x": 1, "y": {"z": [1, 2]}}
    after = {"x": 2, "w": 0}
    assert diff_manifests(before, after) == diff_manifests(before, after)


@pytest.mark.parametrize("manifest", [None, [], "name=app", 3, [("a", 1)]])
def test_non_mapping_manifest_is_rejected(manifest):
    with pytest.raises(ManifestError, match=r"^before: manifest must be a mapping"):
        diff_manifests(manifest, {})
    with pytest.raises(ManifestError, match=r"^after: manifest must be a mapping"):
        diff_manifests({}, manifest)


@pytest.mark.parametrize("key", ["", 1, None, ("a",)])
def test_invalid_top_level_keys_are_rejected(key):
    with pytest.raises(ManifestError, match=r"^before: keys must be non-empty strings"):
        diff_manifests({key: 1}, {})


def test_invalid_nested_key_reports_its_location():
    with pytest.raises(ManifestError, match=r"^after\.release: keys must be non-empty strings"):
        diff_manifests({}, {"release": {"": 1}})


@pytest.mark.parametrize("value", [{1, 2}, b"bytes", object(), 1 + 2j])
def test_unsupported_value_types_are_rejected(value):
    with pytest.raises(ManifestError, match=r"^before\.meta\.v: unsupported value type"):
        diff_manifests({"meta": {"v": value}}, {})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_floats_are_rejected(value):
    with pytest.raises(ManifestError, match=r"^after\.score: float values must be finite"):
        diff_manifests({}, {"score": value})


def test_invalid_values_inside_lists_report_their_index():
    with pytest.raises(ManifestError, match=r"^before\.tags\[1\]: unsupported value type set"):
        diff_manifests({"tags": ["ok", {"bad"}]}, {})
    with pytest.raises(ManifestError, match=r"^after\.files\[0\]\.size: float values"):
        diff_manifests({}, {"files": [{"size": math.nan}]})
    with pytest.raises(ManifestError, match=r"^after\.files\[0\]: keys must be non-empty"):
        diff_manifests({}, {"files": [{3: "x"}]})


def test_manifest_error_is_a_value_error():
    with pytest.raises(ValueError):
        diff_manifests({}, None)
