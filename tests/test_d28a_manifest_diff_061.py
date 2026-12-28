import copy

import pytest

from repo_ready.d28a_manifest_diff_061 import (
    FieldChange,
    ManifestDiffError,
    diff_manifests,
)


def test_empty_manifests_have_no_changes():
    assert diff_manifests({}, {}) == []


def test_identical_manifests_have_no_changes():
    manifest = {"name": "app", "version": "1.2.0", "files": ["a", "b"], "meta": {"x": 1}}
    assert diff_manifests(manifest, copy.deepcopy(manifest)) == []


def test_reports_added_removed_and_changed_fields():
    before = {"name": "app", "version": "1.0.0", "channel": "beta"}
    after = {"name": "app", "version": "1.1.0", "notes": "fixes"}

    assert diff_manifests(before, after) == [
        FieldChange(("channel",), "removed", before="beta"),
        FieldChange(("notes",), "added", after="fixes"),
        FieldChange(("version",), "changed", before="1.0.0", after="1.1.0"),
    ]


def test_everything_added_from_empty_and_removed_to_empty():
    manifest = {"b": 2, "a": 1}
    assert diff_manifests({}, manifest) == [
        FieldChange(("a",), "added", after=1),
        FieldChange(("b",), "added", after=2),
    ]
    assert diff_manifests(manifest, {}) == [
        FieldChange(("a",), "removed", before=1),
        FieldChange(("b",), "removed", before=2),
    ]


def test_nested_mappings_are_diffed_per_field():
    before = {"build": {"os": "linux", "arch": "x86_64"}, "name": "app"}
    after = {"build": {"os": "linux", "arch": "arm64", "libc": "musl"}, "name": "app"}

    changes = diff_manifests(before, after)

    assert changes == [
        FieldChange(("build", "arch"), "changed", before="x86_64", after="arm64"),
        FieldChange(("build", "libc"), "added", after="musl"),
    ]
    assert [change.field for change in changes] == ["build.arch", "build.libc"]


def test_mapping_replaced_by_scalar_is_a_single_change():
    before = {"build": {"os": "linux"}}
    after = {"build": "linux"}
    assert diff_manifests(before, after) == [
        FieldChange(("build",), "changed", before={"os": "linux"}, after="linux"),
    ]


def test_empty_nested_mappings_produce_no_changes():
    assert diff_manifests({"meta": {}}, {"meta": {}}) == []


def test_lists_are_compared_as_whole_values():
    before = {"files": ["a", "b"]}
    after = {"files": ["b", "a"]}
    assert diff_manifests(before, after) == [
        FieldChange(("files",), "changed", before=["a", "b"], after=["b", "a"]),
    ]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (1, True),
        (0, False),
        (1, 1.0),
        ("1", 1),
        ([1], [True]),
        ([{"a": 1}], [{"a": 1.0}]),
        (None, False),
        (None, ""),
    ],
)
def test_comparison_is_type_strict(old, new):
    assert diff_manifests({"v": old}, {"v": new}) == [
        FieldChange(("v",), "changed", before=old, after=new),
    ]


def test_none_values_are_distinguished_from_missing_fields():
    assert diff_manifests({"v": None}, {"v": None}) == []
    assert diff_manifests({}, {"v": None}) == [FieldChange(("v",), "added")]
    assert diff_manifests({"v": None}, {}) == [FieldChange(("v",), "removed")]


@pytest.mark.parametrize(
    "value", [0, -1, 2**63, -(2**63), 0.0, -0.0, 1e308, 5e-324, "", "é", [], True]
)
def test_boundary_values_are_accepted_and_equal_to_themselves(value):
    assert diff_manifests({"v": value}, {"v": value}) == []


def test_output_order_is_independent_of_insertion_order():
    before = {"z": 1, "a": {"y": 1, "b": 2}, "m": 3}
    after = {"m": 4, "a": {"b": 3, "y": 2}, "k": 0}
    reordered_before = dict(reversed(list(before.items())))
    reordered_after = dict(reversed(list(after.items())))

    expected = [
        FieldChange(("a", "b"), "changed", before=2, after=3),
        FieldChange(("a", "y"), "changed", before=1, after=2),
        FieldChange(("k",), "added", after=0),
        FieldChange(("m",), "changed", before=3, after=4),
        FieldChange(("z",), "removed", before=1),
    ]
    assert diff_manifests(before, after) == expected
    assert diff_manifests(reordered_before, reordered_after) == expected


def test_parent_path_sorts_before_its_children():
    before = {"a": {"b": 1}, "a.b": 1}
    after = {"a": {"b": 2}}
    changes = diff_manifests(before, after)
    assert [change.path for change in changes] == [("a", "b"), ("a.b",)]


def test_inputs_are_not_modified():
    before = {"a": {"b": [1, 2]}, "c": "x"}
    after = {"a": {"b": [1, 3]}, "d": None}
    before_copy, after_copy = copy.deepcopy(before), copy.deepcopy(after)

    diff_manifests(before, after)

    assert before == before_copy
    assert after == after_copy


def test_field_change_is_immutable():
    change = FieldChange(("a",), "added", after=1)
    with pytest.raises(AttributeError):
        change.kind = "removed"


@pytest.mark.parametrize("bad", [None, [], "manifest", 3, [("a", 1)]])
def test_rejects_non_mapping_manifest(bad):
    with pytest.raises(ManifestDiffError, match=r"^before: manifest must be a mapping"):
        diff_manifests(bad, {})
    with pytest.raises(ManifestDiffError, match=r"^after: manifest must be a mapping"):
        diff_manifests({}, bad)


def test_rejects_non_string_field_name():
    with pytest.raises(ManifestDiffError, match=r"^after\.build: field names must be strings, got int 1"):
        diff_manifests({}, {"build": {1: "x"}})


def test_rejects_empty_field_name():
    with pytest.raises(ManifestDiffError, match=r"^before: field names must not be empty"):
        diff_manifests({"": 1}, {})


@pytest.mark.parametrize("bad", [object(), b"bytes", (1, 2), {1, 2}])
def test_rejects_unsupported_value_types(bad):
    with pytest.raises(ManifestDiffError, match=r"^before\.v: unsupported value type"):
        diff_manifests({"v": bad}, {})


def test_rejects_unsupported_value_nested_in_list():
    with pytest.raises(ManifestDiffError, match=r"^after\.files\[1\]\.size: unsupported value type"):
        diff_manifests({}, {"files": ["ok", {"size": b"1"}]})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_floats(bad):
    with pytest.raises(ManifestDiffError, match=r"^after\.v: float values must be finite"):
        diff_manifests({"v": 1.0}, {"v": bad})


def test_validates_unchanged_fields_too():
    manifest = {"v": object()}
    with pytest.raises(ManifestDiffError):
        diff_manifests(manifest, manifest)


def test_error_is_a_value_error():
    assert issubclass(ManifestDiffError, ValueError)
