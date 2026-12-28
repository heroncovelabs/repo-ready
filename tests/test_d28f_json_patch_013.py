import copy

import pytest

from repo_ready.d28f_json_patch_013 import (
    SUPPORTED_OPS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


# --- pointers -------------------------------------------------------------


def test_parse_pointer_root_and_escapes():
    assert parse_pointer("") == ()
    assert parse_pointer("/") == ("",)
    assert parse_pointer("/a/b") == ("a", "b")
    assert parse_pointer("/a~1b/c~0d/~01") == ("a/b", "c~d", "~1")


@pytest.mark.parametrize("pointer", ["a", "/a~", "/a~2", "/~x"])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


def test_parse_pointer_rejects_non_string():
    with pytest.raises(JsonPatchError, match="string"):
        parse_pointer(None)


# --- parsing --------------------------------------------------------------


def test_parse_patch_preserves_order_and_copies_values():
    value = {"x": [1]}
    raw = [
        {"op": "add", "path": "/a", "value": value},
        {"op": "remove", "path": "/b"},
    ]
    ops = parse_patch(raw)
    assert ops == (
        PatchOperation("add", ("a",), {"x": [1]}),
        PatchOperation("remove", ("b",)),
    )
    value["x"].append(2)
    assert ops[0].value == {"x": [1]}


def test_parse_patch_empty_and_tuple():
    assert parse_patch([]) == ()
    assert parse_patch(({"op": "test", "path": "", "value": 1},)) == (
        PatchOperation("test", (), 1),
    )


def test_supported_ops():
    assert SUPPORTED_OPS == ("add", "remove", "replace", "test")


@pytest.mark.parametrize("patch", [None, {}, "[]", b"[]", 3])
def test_parse_patch_rejects_non_list(patch):
    with pytest.raises(JsonPatchError, match="list"):
        parse_patch(patch)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("add", "must be an object"),
        ({"path": "/a"}, "'op' must be a string"),
        ({"op": 1, "path": "/a"}, "'op' must be a string"),
        ({"op": "move", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "copy", "path": "/a", "from": "/b"}, "unsupported op"),
        ({"op": "add", "value": 1}, "missing 'path'"),
        ({"op": "add", "path": "/a"}, "missing 'value'"),
        ({"op": "replace", "path": "/a"}, "missing 'value'"),
        ({"op": "test", "path": "/a"}, "missing 'value'"),
        ({"op": "remove", "path": "/a", "value": 1}, "unexpected members"),
        ({"op": "add", "path": "/a", "value": 1, "extra": 0}, "unexpected members"),
        ({"op": "add", "path": "a", "value": 1}, "start with '/'"),
        ({"op": "add", "path": 5, "value": 1}, "path must be a string"),
        ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "non-string key"),
        ({"op": "add", "path": "/a", "value": {1, 2}}, "non-JSON type"),
        ({"op": "add", "path": "/a", "value": [object()]}, "non-JSON type"),
    ],
)
def test_parse_patch_rejects_malformed_operations(raw, message):
    with pytest.raises(JsonPatchError, match=message) as excinfo:
        parse_patch([{"op": "test", "path": "", "value": None}, raw])
    assert str(excinfo.value).startswith("operation 1")


# --- add ------------------------------------------------------------------


def test_add_object_member_and_overwrite():
    doc = {"a": 1}
    assert apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}
    assert apply_patch(doc, [{"op": "add", "path": "/a", "value": 9}]) == {"a": 9}


def test_add_array_positions():
    doc = {"xs": [1, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/xs/0", "value": 0}]) == {"xs": [0, 1, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/xs/2", "value": 3}]) == {"xs": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "add", "path": "/xs/-", "value": 3}]) == {"xs": [1, 2, 3]}
    assert apply_patch([], [{"op": "add", "path": "/-", "value": "a"}]) == ["a"]


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_empty_key():
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_add_value_is_not_aliased():
    value = {"n": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
    result["v"]["n"].append(2)
    assert value == {"n": [1]}


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("/xs/3", "out of range"),
        ("/xs/01", "invalid array index"),
        ("/xs/-1", "invalid array index"),
        ("/xs/a", "invalid array index"),
        ("/xs/١", "invalid array index"),
        ("/missing/a", "does not exist"),
        ("/n/a", "not a container"),
        ("/n/a/b", "non-container"),
    ],
)
def test_add_invalid_targets(path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch({"xs": [1, 2], "n": 5}, [{"op": "add", "path": path, "value": 0}])


# --- remove ---------------------------------------------------------------


def test_remove_member_and_element():
    doc = {"a": 1, "xs": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "remove", "path": "/a"}]) == {"xs": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "remove", "path": "/xs/1"}]) == {"a": 1, "xs": [1, 3]}


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("", "root"),
        ("/missing", "does not exist"),
        ("/xs/3", "out of range"),
        ("/xs/-", "invalid array index"),
    ],
)
def test_remove_invalid_targets(path, message):
    with pytest.raises(JsonPatchError, match=message):
        apply_patch({"xs": [1, 2, 3]}, [{"op": "remove", "path": path}])


def test_remove_from_empty_array_fails():
    with pytest.raises(JsonPatchError, match="out of range"):
        apply_patch([], [{"op": "remove", "path": "/0"}])


# --- replace --------------------------------------------------------------


def test_replace_member_element_and_root():
    doc = {"a": 1, "xs": [1, 2]}
    assert apply_patch(doc, [{"op": "replace", "path": "/a", "value": None}]) == {
        "a": None,
        "xs": [1, 2],
    }
    assert apply_patch(doc, [{"op": "replace", "path": "/xs/1", "value": 5}]) == {
        "a": 1,
        "xs": [1, 5],
    }
    assert apply_patch(doc, [{"op": "replace", "path": "", "value": "x"}]) == "x"


@pytest.mark.parametrize("path", ["/missing", "/xs/2", "/xs/-"])
def test_replace_requires_existing_target(path):
    with pytest.raises(JsonPatchError):
        apply_patch({"xs": [1, 2]}, [{"op": "replace", "path": path, "value": 0}])


# --- test -----------------------------------------------------------------


def test_test_operation_passes_on_equal_values():
    doc = {"a": {"b": [1, 2.0, "s", None, True]}, "~k/": 1}
    patch = [
        {"op": "test", "path": "/a", "value": {"b": [1, 2, "s", None, True]}},
        {"op": "test", "path": "/a/b/1", "value": 2},
        {"op": "test", "path": "/~0k~1", "value": 1},
        {"op": "test", "path": "", "value": copy.deepcopy(doc)},
    ]
    assert apply_patch(doc, patch) == doc


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (1, True),
        (False, 0),
        (1, "1"),
        ([1, 2], [2, 1]),
        ([1], [1, 1]),
        ({"a": 1}, {"a": 1, "b": 2}),
        ({"a": 1}, {"b": 1}),
        (None, False),
        ([True], [1]),
    ],
)
def test_test_operation_is_strict(actual, expected):
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])


def test_test_missing_target_fails():
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


# --- atomicity and determinism -------------------------------------------


def test_failure_rolls_back_and_input_is_never_mutated():
    doc = {"a": {"b": [1, 2]}, "c": 3}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/a/b/-", "value": 3},
        {"op": "remove", "path": "/c"},
        {"op": "replace", "path": "/a/b/0", "value": 0},
        {"op": "test", "path": "/a/b/0", "value": 99},
    ]
    with pytest.raises(JsonPatchError, match=r"^operation 3 \(test\)"):
        apply_patch(doc, patch)
    assert doc == snapshot

    result = apply_patch(doc, patch[:3])
    assert result == {"a": {"b": [0, 2, 3]}}
    assert doc == snapshot


def test_operations_apply_sequentially():
    patch = [
        {"op": "add", "path": "/xs", "value": []},
        {"op": "add", "path": "/xs/-", "value": 1},
        {"op": "add", "path": "/xs/0", "value": 0},
        {"op": "test", "path": "/xs", "value": [0, 1]},
        {"op": "remove", "path": "/xs/0"},
    ]
    assert apply_patch({}, patch) == {"xs": [1]}


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_repeated_application_is_deterministic():
    patch = [{"op": "add", "path": "/k", "value": {"z": 1, "a": 2}}]
    results = [apply_patch({"b": 0}, patch) for _ in range(3)]
    assert all(list(r) == ["b", "k"] and list(r["k"]) == ["z", "a"] for r in results)


@pytest.mark.parametrize("document", [{1: "a"}, (1, 2), float("inf"), {"a": {1, 2}}])
def test_rejects_non_json_document(document):
    with pytest.raises(JsonPatchError, match="document"):
        apply_patch(document, [])


@pytest.mark.parametrize("document", [None, 0, "", [], {}])
def test_scalar_and_empty_documents(document):
    assert apply_patch(document, [{"op": "test", "path": "", "value": document}]) == document
