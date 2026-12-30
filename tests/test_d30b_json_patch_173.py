import copy

import pytest

from repo_ready.d30b_json_patch_173 import (
    SUPPORTED_OPS,
    PatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


# --- parse_pointer ---------------------------------------------------------


def test_parse_pointer_root_and_tokens():
    assert parse_pointer("") == ()
    assert parse_pointer("/") == ("",)
    assert parse_pointer("/a/b/0") == ("a", "b", "0")


def test_parse_pointer_decodes_escapes_in_order():
    assert parse_pointer("/a~1b/m~0n") == ("a/b", "m~n")
    assert parse_pointer("/~01") == ("~1",)


@pytest.mark.parametrize("pointer", ["a", "a/b", "/a~", "/a~2", "/~/x", " /a"])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(PatchError):
        parse_pointer(pointer)


@pytest.mark.parametrize("pointer", [None, 1, b"/a", ["/a"]])
def test_parse_pointer_rejects_non_string(pointer):
    with pytest.raises(PatchError, match="must be a string"):
        parse_pointer(pointer)


# --- parse_patch -----------------------------------------------------------


def test_parse_patch_returns_typed_operations():
    ops = parse_patch(
        [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "remove", "path": "/b~1c"},
        ]
    )
    assert ops == (
        PatchOperation(op="add", path="/a", tokens=("a",), value=1),
        PatchOperation(op="remove", path="/b~1c", tokens=("b/c",)),
    )
    assert SUPPORTED_OPS == ("add", "remove", "replace", "test")


def test_parse_patch_empty():
    assert parse_patch([]) == ()


@pytest.mark.parametrize("patch", [None, "[]", b"[]", {"op": "add"}, 5])
def test_parse_patch_rejects_non_list(patch):
    with pytest.raises(PatchError, match="must be a list"):
        parse_patch(patch)


@pytest.mark.parametrize(
    "raw, message",
    [
        ("add", "must be an object"),
        ({}, "missing or non-string 'op'"),
        ({"op": 1, "path": "/a"}, "missing or non-string 'op'"),
        ({"op": "move", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "copy", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "ADD", "path": "/a", "value": 1}, "unsupported op"),
        ({"op": "add", "value": 1}, "missing 'path'"),
        ({"op": "add", "path": "a", "value": 1}, "start with '/'"),
        ({"op": "add", "path": None, "value": 1}, "must be a string"),
        ({"op": "add", "path": "/a"}, "missing 'value'"),
        ({"op": "replace", "path": "/a"}, "missing 'value'"),
        ({"op": "test", "path": "/a"}, "missing 'value'"),
        ({"op": "remove", "path": "/a", "value": 1}, "unexpected member"),
        ({"op": "add", "path": "/a", "value": 1, "from": "/b"}, "unexpected member"),
        ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": float("inf")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "non-string object key"),
        ({"op": "add", "path": "/a", "value": (1, 2)}, "non-JSON value"),
        ({"op": "add", "path": "/a", "value": [{"x": {1, 2}}]}, "non-JSON value"),
    ],
)
def test_parse_patch_rejects_malformed_operations(raw, message):
    with pytest.raises(PatchError, match=message) as info:
        parse_patch([{"op": "test", "path": "", "value": None}, raw])
    assert info.value.index == 1
    assert str(info.value).startswith("operation 1: ")


# --- add -------------------------------------------------------------------


def test_add_object_member_and_replace_existing():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {
        "a": 1,
        "b": 2,
    }
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]) == {"a": 9}


def test_add_preserves_insertion_order():
    result = apply_patch(
        {},
        [
            {"op": "add", "path": "/z", "value": 1},
            {"op": "add", "path": "/a", "value": 2},
            {"op": "add", "path": "/m", "value": 3},
        ],
    )
    assert list(result) == ["z", "a", "m"]


def test_add_array_insert_boundaries():
    doc = {"xs": [1, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/xs/0", "value": 0}]) == {
        "xs": [0, 1, 2]
    }
    assert apply_patch(doc, [{"op": "add", "path": "/xs/2", "value": 3}]) == {
        "xs": [1, 2, 3]
    }
    assert apply_patch(doc, [{"op": "add", "path": "/xs/-", "value": 3}]) == {
        "xs": [1, 2, 3]
    }
    assert apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]) == ["x"]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]) == ["x"]


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_empty_key_and_escaped_keys():
    result = apply_patch(
        {},
        [
            {"op": "add", "path": "/", "value": "empty"},
            {"op": "add", "path": "/a~1b", "value": 1},
            {"op": "add", "path": "/m~0n", "value": 2},
        ],
    )
    assert result == {"": "empty", "a/b": 1, "m~n": 2}


def test_add_value_is_copied():
    value = {"nested": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
    result["v"]["nested"].append(2)
    assert value == {"nested": [1]}


@pytest.mark.parametrize(
    "path, message",
    [
        ("/xs/3", "out of range"),
        ("/xs/01", "invalid array index"),
        ("/xs/-1", "invalid array index"),
        ("/xs/1.0", "invalid array index"),
        ("/xs/ 1", "invalid array index"),
        ("/xs/", "invalid array index"),
        ("/xs/١", "invalid array index"),
        ("/missing/a", "does not exist"),
        ("/n/a", "not a container"),
        ("/n/a/b", "cannot traverse into scalar"),
    ],
)
def test_add_invalid_targets(path, message):
    with pytest.raises(PatchError, match=message) as info:
        apply_patch({"xs": [1, 2], "n": 5}, [{"op": "add", "path": path, "value": 0}])
    assert info.value.index == 0


# --- remove ----------------------------------------------------------------


def test_remove_object_member_and_array_elements():
    doc = {"a": 1, "b": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "remove", "path": "/a"}]) == {"b": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "remove", "path": "/b/0"}]) == {
        "a": 1,
        "b": [2, 3],
    }
    assert apply_patch(doc, [{"op": "remove", "path": "/b/2"}]) == {
        "a": 1,
        "b": [1, 2],
    }


@pytest.mark.parametrize(
    "doc, path, message",
    [
        ({"a": 1}, "/b", "does not exist"),
        ({"a": []}, "/a/0", "out of range"),
        ({"a": [1]}, "/a/1", "out of range"),
        ({"a": [1]}, "/a/-", "only valid as an 'add' target"),
        ({"a": 1}, "", "cannot remove the document root"),
    ],
)
def test_remove_invalid_targets(doc, path, message):
    with pytest.raises(PatchError, match=message):
        apply_patch(doc, [{"op": "remove", "path": path}])


# --- replace ---------------------------------------------------------------


def test_replace_member_element_and_root():
    doc = {"a": 1, "b": [1, 2]}
    assert apply_patch(doc, [{"op": "replace", "path": "/a", "value": None}]) == {
        "a": None,
        "b": [1, 2],
    }
    assert apply_patch(doc, [{"op": "replace", "path": "/b/1", "value": 7}]) == {
        "a": 1,
        "b": [1, 7],
    }
    assert apply_patch(doc, [{"op": "replace", "path": "", "value": "x"}]) == "x"


@pytest.mark.parametrize(
    "path, message",
    [
        ("/missing", "does not exist"),
        ("/b/2", "out of range"),
        ("/b/-", "only valid as an 'add' target"),
    ],
)
def test_replace_invalid_targets(path, message):
    with pytest.raises(PatchError, match=message):
        apply_patch({"b": [1, 2]}, [{"op": "replace", "path": path, "value": 0}])


# --- test ------------------------------------------------------------------


def test_test_op_success_leaves_document_unchanged():
    doc = {"a": {"b": [1, 2.0, "x", None, True]}}
    patch = [
        {"op": "test", "path": "/a/b", "value": [1.0, 2, "x", None, True]},
        {"op": "test", "path": "", "value": copy.deepcopy(doc)},
        {"op": "test", "path": "/a/b/4", "value": True},
    ]
    assert apply_patch(doc, patch) == doc


@pytest.mark.parametrize(
    "actual, expected",
    [
        (1, True),
        (0, False),
        (True, 1),
        (1, "1"),
        (None, False),
        ([1, 2], [2, 1]),
        ([1], [1, 1]),
        ({"a": 1}, {"a": 1, "b": 2}),
        ({"a": 1}, {"a": True}),
    ],
)
def test_test_op_uses_strict_json_equality(actual, expected):
    with pytest.raises(PatchError, match="test failed at '/v'"):
        apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])


def test_test_op_missing_path():
    with pytest.raises(PatchError, match="does not exist"):
        apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


# --- atomicity and document validation ------------------------------------


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_input_document_is_never_mutated_on_success():
    doc = {"a": [1, 2], "b": {"c": 1}}
    snapshot = copy.deepcopy(doc)
    apply_patch(
        doc,
        [
            {"op": "remove", "path": "/a/0"},
            {"op": "replace", "path": "/b/c", "value": 2},
        ],
    )
    assert doc == snapshot


def test_failure_rolls_back_all_prior_operations():
    doc = {"a": [1, 2], "b": {"c": 1}}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/a/-", "value": 3},
        {"op": "remove", "path": "/b/c"},
        {"op": "replace", "path": "/a/0", "value": 0},
        {"op": "test", "path": "/a/0", "value": 99},
    ]
    with pytest.raises(PatchError) as info:
        apply_patch(doc, patch)
    assert info.value.index == 3
    assert doc == snapshot


def test_validation_failure_happens_before_any_operation():
    doc = {"a": 1}
    with pytest.raises(PatchError) as info:
        apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
    assert info.value.index == 1
    assert doc == {"a": 1}


def test_operations_apply_sequentially():
    result = apply_patch(
        {"xs": []},
        [
            {"op": "add", "path": "/xs/-", "value": "a"},
            {"op": "add", "path": "/xs/0", "value": "b"},
            {"op": "add", "path": "/xs/1", "value": "c"},
            {"op": "test", "path": "/xs", "value": ["b", "c", "a"]},
            {"op": "remove", "path": "/xs/1"},
        ],
    )
    assert result == {"xs": ["b", "a"]}


@pytest.mark.parametrize(
    "doc, message",
    [
        ({"a": float("nan")}, "non-finite"),
        ({1: "a"}, "non-string object key"),
        ({"a": (1,)}, "non-JSON value"),
        (object(), "non-JSON value"),
    ],
)
def test_rejects_non_json_document(doc, message):
    with pytest.raises(PatchError, match=message) as info:
        apply_patch(doc, [])
    assert info.value.index is None


def test_scalar_documents_supported():
    assert apply_patch(None, [{"op": "test", "path": "", "value": None}]) is None
    assert apply_patch(3, [{"op": "replace", "path": "", "value": 4}]) == 4
    with pytest.raises(PatchError, match="not a container"):
        apply_patch(3, [{"op": "add", "path": "/a", "value": 1}])


def test_patch_error_is_value_error():
    assert issubclass(PatchError, ValueError)
