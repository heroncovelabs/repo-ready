import copy

import pytest

from repo_ready.d28f_json_patch_173 import (
    SUPPORTED_OPS,
    JsonPatchError,
    PatchOperation,
    PatchTestFailed,
    apply_patch,
    format_pointer,
    parse_patch,
    parse_pointer,
)


def test_supported_ops_are_the_rfc_subset():
    assert SUPPORTED_OPS == ("add", "remove", "replace", "test")


# --- pointers ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("pointer", "tokens"),
    [
        ("", ()),
        ("/", ("",)),
        ("/foo", ("foo",)),
        ("/foo/0", ("foo", "0")),
        ("/a~1b", ("a/b",)),
        ("/m~0n", ("m~n",)),
        ("/~01", ("~1",)),
        ("//x", ("", "x")),
    ],
)
def test_parse_pointer(pointer, tokens):
    assert parse_pointer(pointer) == tokens
    assert format_pointer(tokens) == pointer


@pytest.mark.parametrize("pointer", ["foo", "/a~2", "/a~", "/~x/b"])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


def test_parse_pointer_rejects_non_string():
    with pytest.raises(JsonPatchError, match="must be a string"):
        parse_pointer(None)


def test_format_pointer_rejects_bad_input():
    with pytest.raises(JsonPatchError):
        format_pointer("abc")
    with pytest.raises(JsonPatchError):
        format_pointer(["a", 1])


# --- parse_patch ------------------------------------------------------------


def test_parse_patch_returns_typed_operations_in_order():
    ops = parse_patch(
        [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "remove", "path": "/b", "extra": "ignored"},
        ]
    )
    assert ops == (
        PatchOperation(op="add", path="/a", tokens=("a",), value=1),
        PatchOperation(op="remove", path="/b", tokens=("b",)),
    )


def test_parse_patch_empty():
    assert parse_patch([]) == ()
    assert parse_patch(()) == ()


def test_parse_patch_copies_values():
    value = {"x": [1]}
    (operation,) = parse_patch([{"op": "add", "path": "/a", "value": value}])
    value["x"].append(2)
    assert operation.value == {"x": [1]}


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"op": "add"}, "must be a list"),
        ("[]", "must be a list"),
        (None, "must be a list"),
        ([42], "must be an object"),
        ([{"path": "/a"}], "string 'op'"),
        ([{"op": 1, "path": "/a"}], "string 'op'"),
        ([{"op": "move", "from": "/a", "path": "/b"}], "unsupported op 'move'"),
        ([{"op": "copy", "from": "/a", "path": "/b"}], "unsupported op 'copy'"),
        ([{"op": "ADD", "path": "/a", "value": 1}], "unsupported op"),
        ([{"op": "add", "value": 1}], "string 'path'"),
        ([{"op": "add", "path": 3, "value": 1}], "string 'path'"),
        ([{"op": "add", "path": "a", "value": 1}], "start with '/'"),
        ([{"op": "add", "path": "/a"}], "needs a 'value'"),
        ([{"op": "replace", "path": "/a"}], "needs a 'value'"),
        ([{"op": "test", "path": "/a"}], "needs a 'value'"),
        ([{"op": "add", "path": "/a", "value": float("nan")}], "non-finite"),
        ([{"op": "add", "path": "/a", "value": float("inf")}], "non-finite"),
        ([{"op": "add", "path": "/a", "value": {1: "x"}}], "non-string key"),
        ([{"op": "add", "path": "/a", "value": {1, 2}}], "non-JSON value"),
        ([{"op": "add", "path": "/a", "value": [b"x"]}], "non-JSON value"),
    ],
)
def test_parse_patch_rejects_malformed(patch, message):
    with pytest.raises(JsonPatchError, match=message):
        parse_patch(patch)


def test_malformed_record_error_names_its_index():
    with pytest.raises(JsonPatchError, match="operation 1"):
        parse_patch([{"op": "test", "path": "", "value": 1}, {"op": "nope", "path": ""}])


# --- add --------------------------------------------------------------------


def test_add_object_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}


def test_add_replaces_existing_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [3]}]) == {"a": [3]}


def test_add_empty_key():
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_add_escaped_key():
    result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": None}])
    assert result == {"a/b~c": None}


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/0", ["x", 1, 2]),
        ("/1", [1, "x", 2]),
        ("/2", [1, 2, "x"]),
        ("/-", [1, 2, "x"]),
    ],
)
def test_add_array_positions(path, expected):
    assert apply_patch([1, 2], [{"op": "add", "path": path, "value": "x"}]) == expected


def test_add_to_empty_array():
    assert apply_patch([], [{"op": "add", "path": "/0", "value": 1}]) == [1]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": 1}]) == [1]


def test_add_nested():
    doc = {"a": {"b": [{"c": 1}]}}
    result = apply_patch(doc, [{"op": "add", "path": "/a/b/0/d", "value": 2}])
    assert result == {"a": {"b": [{"c": 1, "d": 2}]}}


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


@pytest.mark.parametrize(
    ("doc", "path", "message"),
    [
        ([1, 2], "/3", "out of range"),
        ([1, 2], "/01", "invalid array index"),
        ([1, 2], "/-1", "invalid array index"),
        ([1, 2], "/x", "invalid array index"),
        ([1, 2], "/١", "invalid array index"),
        ({"a": 1}, "/missing/b", "does not exist"),
        ({"a": 1}, "/a/b", "not a container"),
        ({"a": "s"}, "/a/0", "not a container"),
        ({"a": 1}, "/a/b/c", "scalar"),
    ],
)
def test_add_errors(doc, path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(doc, [{"op": "add", "path": path, "value": 0}])


def test_add_value_is_copied_into_result():
    value = {"k": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
    value["k"].append(2)
    assert result == {"a": {"k": [1]}}


# --- remove -----------------------------------------------------------------


def test_remove_member_and_element():
    doc = {"a": 1, "b": [1, 2, 3]}
    patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
    assert apply_patch(doc, patch) == {"b": [1, 3]}


def test_remove_last_element_leaves_empty_array():
    assert apply_patch([7], [{"op": "remove", "path": "/0"}]) == []


@pytest.mark.parametrize(
    ("doc", "path", "message"),
    [
        ({"a": 1}, "/b", "does not exist"),
        ([1], "/1", "out of range"),
        ([1], "/-", "invalid array index"),
        ([], "/0", "out of range"),
        ({"a": 1}, "", "whole document"),
    ],
)
def test_remove_errors(doc, path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(doc, [{"op": "remove", "path": path}])


# --- replace ----------------------------------------------------------------


def test_replace_member_element_and_root():
    doc = {"a": 1, "b": [1, 2]}
    patch = [
        {"op": "replace", "path": "/a", "value": "x"},
        {"op": "replace", "path": "/b/1", "value": None},
    ]
    assert apply_patch(doc, patch) == {"a": "x", "b": [1, None]}
    assert apply_patch(doc, [{"op": "replace", "path": "", "value": 5}]) == 5


@pytest.mark.parametrize(
    ("doc", "path", "message"),
    [
        ({"a": 1}, "/b", "does not exist"),
        ([1], "/1", "out of range"),
        ([1], "/-", "invalid array index"),
    ],
)
def test_replace_errors(doc, path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch(doc, [{"op": "replace", "path": path, "value": 0}])


# --- test -------------------------------------------------------------------


def test_test_passes_for_equal_values():
    doc = {"a": {"b": [1, 2.0, "s", None, True]}, "c": {}}
    patch = [
        {"op": "test", "path": "/a/b", "value": [1.0, 2, "s", None, True]},
        {"op": "test", "path": "/a/b/4", "value": True},
        {"op": "test", "path": "/c", "value": {}},
        {"op": "test", "path": "", "value": copy.deepcopy(doc)},
    ]
    assert apply_patch(doc, patch) == doc


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (1, True),
        (True, 1),
        (0, False),
        (None, False),
        ("1", 1),
        ([1], [1, 2]),
        ({"a": 1}, {"a": 1, "b": 2}),
        ({"a": [True]}, {"a": [1]}),
        ([], {}),
    ],
)
def test_test_uses_json_equality(actual, expected):
    with pytest.raises(PatchTestFailed, match="operation 0"):
        apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])


def test_test_missing_path_is_an_error_not_a_test_failure():
    with pytest.raises(JsonPatchError, match="does not exist") as info:
        apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])
    assert not isinstance(info.value, PatchTestFailed)


def test_patch_test_failed_is_a_json_patch_error():
    assert issubclass(PatchTestFailed, JsonPatchError)
    assert issubclass(JsonPatchError, ValueError)


# --- atomicity and determinism ----------------------------------------------


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1, {"b": 2}]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_success_does_not_mutate_input():
    doc = {"a": [1, 2]}
    snapshot = copy.deepcopy(doc)
    apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 3}])
    assert doc == snapshot


def test_failure_rolls_back_all_operations():
    doc = {"a": [1, 2], "b": {"c": 1}}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/a/0", "value": 0},
        {"op": "remove", "path": "/b/c"},
        {"op": "replace", "path": "/missing", "value": 1},
    ]
    with pytest.raises(JsonPatchError, match=r"operation 2 \(replace '/missing'\)"):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_failed_test_rolls_back():
    doc = {"n": 1}
    patch = [
        {"op": "replace", "path": "/n", "value": 2},
        {"op": "test", "path": "/n", "value": 1},
    ]
    with pytest.raises(PatchTestFailed):
        apply_patch(doc, patch)
    assert doc == {"n": 1}


def test_operations_apply_in_order():
    patch = [
        {"op": "add", "path": "/-", "value": "a"},
        {"op": "add", "path": "/0", "value": "b"},
        {"op": "test", "path": "/0", "value": "b"},
        {"op": "remove", "path": "/1"},
        {"op": "replace", "path": "/0", "value": "c"},
    ]
    assert apply_patch([], patch) == ["c"]


def test_repeated_application_is_deterministic():
    doc = {"z": 1, "a": [3, 2, 1]}
    patch = [{"op": "add", "path": "/m", "value": {"y": 1, "x": 2}}]
    first = apply_patch(doc, patch)
    second = apply_patch(doc, patch)
    assert first == second
    assert list(first) == list(second) == ["z", "a", "m"]


def test_scalar_document_and_root_operations():
    assert apply_patch(5, [{"op": "test", "path": "", "value": 5.0}]) == 5
    assert apply_patch(None, [{"op": "replace", "path": "", "value": {}}]) == {}


@pytest.mark.parametrize("doc", [{1: "a"}, float("nan"), object(), (1, 2)])
def test_rejects_non_json_document(doc):
    with pytest.raises(JsonPatchError, match="document"):
        apply_patch(doc, [])


def test_large_index_boundary():
    doc = list(range(100))
    result = apply_patch(doc, [{"op": "remove", "path": "/99"}, {"op": "add", "path": "/99", "value": -1}])
    assert result[-1] == -1 and len(result) == 100
    with pytest.raises(JsonPatchError, match="out of range"):
        apply_patch(doc, [{"op": "replace", "path": "/100", "value": 0}])
