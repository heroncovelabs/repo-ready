import copy
from types import MappingProxyType

import pytest

from repo_ready.d28a_manifest_diff_011 import FieldChange, ManifestDiffError, diff_manifests


def test_identical_manifests_have_no_changes():
    manifest = {"name": "app", "version": "1.2.0", "build": {"target": "linux"}}
    assert diff_manifests(manifest, copy.deepcopy(manifest)) == []


def test_empty_manifests_have_no_changes():
    assert diff_manifests({}, {}) == []


def test_empty_before_reports_every_field_added():
    assert diff_manifests({}, {"version": "1.0.0", "name": "app"}) == [
        FieldChange("name", "added", after="app"),
        FieldChange("version", "added", after="1.0.0"),
    ]


def test_empty_after_reports_every_field_removed():
    assert diff_manifests({"version": "1.0.0", "name": "app"}, {}) == [
        FieldChange("name", "removed", before="app"),
        FieldChange("version", "removed", before="1.0.0"),
    ]


def test_added_removed_and_changed_fields_sorted_by_path():
    before = {"version": "1.0.0", "channel": "beta", "name": "app"}
    after = {"version": "1.1.0", "name": "app", "artifacts": ["app.tar.gz"]}
    assert diff_manifests(before, after) == [
        FieldChange("artifacts", "added", after=["app.tar.gz"]),
        FieldChange("channel", "removed", before="beta"),
        FieldChange("version", "changed", before="1.0.0", after="1.1.0"),
    ]


def test_output_order_is_independent_of_insertion_order():
    before = {"b": 1, "a": 1, "c": {"y": 1, "x": 1}}
    after = {"c": {"x": 2, "y": 2}, "a": 2, "b": 2}
    reordered_before = {"c": {"x": 1, "y": 1}, "b": 1, "a": 1}
    reordered_after = {"a": 2, "b": 2, "c": {"y": 2, "x": 2}}
    result = diff_manifests(before, after)
    assert [change.path for change in result] == ["a", "b", "c.x", "c.y"]
    assert result == diff_manifests(reordered_before, reordered_after)


def test_nested_mappings_are_flattened_to_dotted_paths():
    before = {"build": {"target": "linux", "flags": {"debug": False}}}
    after = {"build": {"target": "darwin", "flags": {"debug": False, "lto": True}}}
    assert diff_manifests(before, after) == [
        FieldChange("build.flags.lto", "added", after=True),
        FieldChange("build.target", "changed", before="linux", after="darwin"),
    ]


def test_scalar_replaced_by_mapping_reports_removed_and_added():
    assert diff_manifests({"build": "default"}, {"build": {"target": "linux"}}) == [
        FieldChange("build", "removed", before="default"),
        FieldChange("build.target", "added", after="linux"),
    ]


def test_empty_mapping_is_compared_as_a_value():
    assert diff_manifests({"extras": {}}, {"extras": {}}) == []
    assert diff_manifests({"extras": {}}, {"extras": {"a": 1}}) == [
        FieldChange("extras", "removed", before={}),
        FieldChange("extras.a", "added", after=1),
    ]


def test_lists_are_compared_as_whole_values():
    assert diff_manifests({"files": ["a", "b"]}, {"files": ["a", "b"]}) == []
    assert diff_manifests({"files": ["a", "b"]}, {"files": ["b", "a"]}) == [
        FieldChange("files", "changed", before=["a", "b"], after=["b", "a"]),
    ]


def test_mappings_inside_lists_compare_by_content():
    before = {"assets": [{"name": "a", "size": 1}]}
    after = {"assets": [MappingProxyType({"size": 1, "name": "a"})]}
    assert diff_manifests(before, after) == []


def test_comparison_is_type_aware():
    before = {"a": 1, "b": 1, "c": 0, "d": "1"}
    after = {"a": 1.0, "b": True, "c": False, "d": 1}
    assert [change.path for change in diff_manifests(before, after)] == ["a", "b", "c", "d"]


def test_none_values_are_distinct_from_missing_fields():
    assert diff_manifests({"notes": None}, {"notes": None}) == []
    assert diff_manifests({}, {"notes": None}) == [FieldChange("notes", "added")]
    assert diff_manifests({"notes": None}, {"notes": ""}) == [
        FieldChange("notes", "changed", before=None, after=""),
    ]


def test_boundary_values_are_supported():
    big = 2**63
    before = {"size": 0, "count": -1, "big": big, "ratio": 0.0, "label": ""}
    after = {"size": 0, "count": -1, "big": big + 1, "ratio": 1e-300, "label": ""}
    assert diff_manifests(before, after) == [
        FieldChange("big", "changed", before=big, after=big + 1),
        FieldChange("ratio", "changed", before=0.0, after=1e-300),
    ]


def test_unicode_keys_sort_deterministically():
    result = diff_manifests({}, {"é": 1, "z": 2, "A": 3})
    assert [change.path for change in result] == ["A", "z", "é"]


def test_accepts_read_only_mappings():
    before = MappingProxyType({"version": "1.0.0", "build": MappingProxyType({"os": "linux"})})
    after = MappingProxyType({"version": "1.0.1", "build": MappingProxyType({"os": "linux"})})
    assert diff_manifests(before, after) == [
        FieldChange("version", "changed", before="1.0.0", after="1.0.1"),
    ]


def test_inputs_are_not_mutated():
    before = {"version": "1.0.0", "build": {"flags": ["-O2"]}}
    after = {"version": "2.0.0", "build": {"flags": ["-O3"]}, "extra": {}}
    before_copy = copy.deepcopy(before)
    after_copy = copy.deepcopy(after)
    diff_manifests(before, after)
    assert before == before_copy
    assert after == after_copy


def test_field_change_is_immutable():
    change = FieldChange("version", "added", after="1.0.0")
    with pytest.raises(AttributeError):
        change.path = "other"  # type: ignore[misc]


@pytest.mark.parametrize("manifest", [None, [], "version=1", 42, [("a", 1)]])
def test_rejects_non_mapping_before(manifest):
    with pytest.raises(ManifestDiffError, match="before manifest must be a mapping"):
        diff_manifests(manifest, {})  # type: ignore[arg-type]


def test_rejects_non_mapping_after():
    with pytest.raises(ManifestDiffError, match="after manifest must be a mapping, got list"):
        diff_manifests({}, [])  # type: ignore[arg-type]


def test_rejects_non_string_key():
    with pytest.raises(ManifestDiffError, match="before manifest key must be a string, got int"):
        diff_manifests({1: "x"}, {})  # type: ignore[dict-item]


def test_rejects_non_string_nested_key_with_location():
    with pytest.raises(ManifestDiffError, match="after manifest key under 'build' must be a string"):
        diff_manifests({}, {"build": {None: "x"}})


def test_rejects_empty_key():
    with pytest.raises(ManifestDiffError, match="before manifest key must not be empty"):
        diff_manifests({"": 1}, {})


def test_rejects_key_containing_path_separator():
    with pytest.raises(ManifestDiffError, match="key 'build.os' must not contain '.'"):
        diff_manifests({}, {"build.os": "linux"})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_floats(value):
    with pytest.raises(ManifestDiffError, match="field 'ratio' must be a finite number"):
        diff_manifests({"ratio": value}, {})


@pytest.mark.parametrize("value", [("a", "b"), {"a"}, b"raw", object()])
def test_rejects_unsupported_value_types(value):
    with pytest.raises(ManifestDiffError, match="after manifest field 'files' has unsupported type"):
        diff_manifests({}, {"files": value})


def test_rejects_unsupported_value_inside_list_with_index():
    with pytest.raises(ManifestDiffError, match=r"field 'files\[1\]' has unsupported type tuple"):
        diff_manifests({"files": ["a", ("b",)]}, {})


def test_rejects_malformed_mapping_inside_list():
    with pytest.raises(ManifestDiffError, match=r"key under 'assets\[0\]' must be a string"):
        diff_manifests({"assets": [{1: "a"}]}, {})


def test_validates_fields_even_when_both_sides_match():
    with pytest.raises(ManifestDiffError, match="before manifest field 'blob'"):
        diff_manifests({"blob": b"x"}, {"blob": b"x"})
