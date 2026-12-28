import copy

import pytest

from repo_ready.d28f_json_patch_193 import (
    SUPPORTED_OPS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


def _doc():
    return {"name": "repo", "tags": ["a", "b"], "meta": {"stars": 3, "flag": True}}


# --- pointers ---------------------------------------------------------------


def test_parse_pointer_root_and_tokens():
    assert parse_pointer("") == ()
    assert parse_pointer("/") == ("",)
    assert parse_pointer("/a/0/b") == ("a", "0", "b")


def test_parse_pointer_unescapes_in_order():
    assert parse_pointer("/a~1b/c~0d/~01") == ("a/b", "c~d", "~1")


@pytest.mark.parametrize("pointer", ["a", "a/b", "/a~", "/a~2", "/~x"])
def test_parse_pointer_rejects_malformed(pointer):
    with pytest.raises(JsonPatchError):
        parse_pointer(pointer)


def test_parse_pointer_rejects_non_string():
    with pytest.raises(TypeError):
        parse_pointer(5)


# --- parsing ----------------------------------------------------------------


def test_parse_patch_empty():
    assert parse_patch([]) == ()


def test_parse_patch_builds_operations():
    ops = parse_patch(
        [
            {"op": "add", "path": "/x", "value": 1},
            {"op": "remove", "path": "/y"},
            {"op": "replace", "path": "/z", "value": None},
            {"op": "test", "path": "", "value": {}},
        ]
    )
    assert ops == (
        PatchOperation("add", "/x", 1),
        PatchOperation("remove", "/y"),
        PatchOperation("replace", "/z", None),
        PatchOperation("test", "", {}),
    )
    assert ops[0].tokens == ("x",)
    assert SUPPORTED_OPS == ("add", "remove", "replace", "test")


def test_parse_patch_copies_values():
    value = {"k": [1]}
    (op,) = parse_patch([{"op": "add", "path": "/v", "value": value}])
    value["k"].append(2)
    assert op.value == {"k": [1]}


@pytest.mark.parametrize("patch", ["add", b"x", {"op": "add"}, None, 3])
def test_parse_patch_rejects_non_sequence(patch):
    with pytest.raises(TypeError):
        parse_patch(patch)


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ("not a mapping", "must be a mapping"),
        ({"path": "/a"}, "'op' must be one of"),
        ({"op": "move", "path": "/a", "from": "/b"}, "'op' must be one of"),
        ({"op": 1, "path": "/a"}, "'op' must be one of"),
        ({"op": "remove"}, "missing 'path'"),
        ({"op": "remove", "path": 0}, "'path' must be a string"),
        ({"op": "remove", "path": "a"}, "must be empty or start with '/'"),
        ({"op": "remove", "path": "/a~9"}, "invalid '~' escape"),
        ({"op": "add", "path": "/a"}, "missing 'value'"),
        ({"op": "remove", "path": "/a", "value": 1}, "unexpected member(s): value"),
        ({"op": "add", "path": "/a", "value": 1, "vaule": 2}, "unexpected member(s): vaule"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "non-string object key"),
        ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": {1, 2}}, "unsupported type set"),
        ({"op": "test", "path": "/a", "value": (1,)}, "unsupported type tuple"),
    ],
)
def test_parse_patch_rejects_malformed_operations(operation, message):
    with pytest.raises(JsonPatchError) as excinfo:
        parse_patch([{"op": "test", "path": "", "value": None}, operation])
    assert excinfo.value.index == 1
    assert str(excinfo.value).startswith("operation 1: ")
    assert message in str(excinfo.value)


def test_json_patch_error_is_value_error():
    assert issubclass(JsonPatchError, ValueError)
    assert JsonPatchError("boom").index is None


# --- add --------------------------------------------------------------------


def test_add_object_member_appends_key_in_order():
    result = apply_patch({"b": 1}, [{"op": "add", "path": "/a", "value": 2}])
    assert list(result) == ["b", "a"]


def test_add_replaces_existing_member():
    result = apply_patch(_doc(), [{"op": "add", "path": "/name", "value": "new"}])
    assert result["name"] == "new"


def test_add_array_insert_boundaries():
    patch = [
        {"op": "add", "path": "/tags/0", "value": "first"},
        {"op": "add", "path": "/tags/3", "value": "end"},
        {"op": "add", "path": "/tags/-", "value": "dash"},
        {"op": "add", "path": "/tags/2", "value": "mid"},
    ]
    result = apply_patch(_doc(), patch)
    assert result["tags"] == ["first", "a", "mid", "b", "end", "dash"]


def test_add_to_empty_containers():
    assert apply_patch([], [{"op": "add", "path": "/0", "value": 1}]) == [1]
    assert apply_patch([], [{"op": "add", "path": "/-", "value": 1}]) == [1]
    assert apply_patch({}, [{"op": "add", "path": "/", "value": 1}]) == {"": 1}


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_escaped_key():
    result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
    assert result == {"a/b~c": 1}


def test_add_nested_value_is_independent_copy():
    value = {"x": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
    value["x"].append(2)
    assert result == {"v": {"x": [1]}}


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("/tags/3", "index out of range"),
        ("/tags/01", "invalid array index"),
        ("/tags/-1", "invalid array index"),
        ("/tags/x", "invalid array index"),
        ("/missing/a", "does not exist"),
        ("/name/a", "not a container"),
        ("/meta/stars/x", "not a container"),
    ],
)
def test_add_invalid_targets(path, message):
    with pytest.raises(JsonPatchError) as excinfo:
        apply_patch(_doc(), [{"op": "add", "path": path, "value": 0}])
    assert excinfo.value.index == 0
    assert message in str(excinfo.value)


# --- remove -----------------------------------------------------------------


def test_remove_member_and_element():
    patch = [
        {"op": "remove", "path": "/meta/flag"},
        {"op": "remove", "path": "/tags/0"},
    ]
    result = apply_patch(_doc(), patch)
    assert result["meta"] == {"stars": 3}
    assert result["tags"] == ["b"]


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("", "cannot remove the document root"),
        ("/missing", "does not exist"),
        ("/tags/2", "index out of range"),
        ("/tags/-", "'-' is only valid for add"),
        ("/tags/0/x", "not a container"),
    ],
)
def test_remove_invalid_targets(path, message):
    with pytest.raises(JsonPatchError, match="operation 0: ") as excinfo:
        apply_patch(_doc(), [{"op": "remove", "path": path}])
    assert message in str(excinfo.value)


# --- replace ----------------------------------------------------------------


def test_replace_member_element_and_root():
    patch = [
        {"op": "replace", "path": "/meta/stars", "value": 4},
        {"op": "replace", "path": "/tags/1", "value": "z"},
    ]
    result = apply_patch(_doc(), patch)
    assert result["meta"]["stars"] == 4
    assert result["tags"] == ["a", "z"]
    assert apply_patch(_doc(), [{"op": "replace", "path": "", "value": None}]) is None


@pytest.mark.parametrize("path", ["/missing", "/tags/2", "/tags/-"])
def test_replace_requires_existing_target(path):
    with pytest.raises(JsonPatchError):
        apply_patch(_doc(), [{"op": "replace", "path": path, "value": 1}])


# --- test -------------------------------------------------------------------


def test_test_operation_passes_on_equal_values():
    patch = [
        {"op": "test", "path": "", "value": _doc()},
        {"op": "test", "path": "/tags/1", "value": "b"},
        {"op": "test", "path": "/meta/stars", "value": 3.0},
        {"op": "test", "path": "/meta", "value": {"flag": True, "stars": 3}},
    ]
    assert apply_patch(_doc(), patch) == _doc()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("/meta/flag", 1),
        ("/meta/stars", True),
        ("/meta/stars", "3"),
        ("/tags", ["a"]),
        ("/tags", ["b", "a"]),
        ("/meta", {"stars": 3}),
        ("/name", None),
        ("", {}),
    ],
)
def test_test_operation_fails_on_mismatch(path, value):
    with pytest.raises(JsonPatchError, match="test failed"):
        apply_patch(_doc(), [{"op": "test", "path": path, "value": value}])


def test_test_missing_path_fails():
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch(_doc(), [{"op": "test", "path": "/nope", "value": None}])


# --- atomicity --------------------------------------------------------------


def test_input_document_is_never_mutated():
    doc = _doc()
    snapshot = copy.deepcopy(doc)
    result = apply_patch(doc, [{"op": "add", "path": "/tags/-", "value": "c"}])
    assert doc == snapshot
    assert result["tags"] == ["a", "b", "c"]


def test_failure_rolls_back_all_prior_operations():
    doc = _doc()
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/new", "value": 1},
        {"op": "remove", "path": "/tags/0"},
        {"op": "replace", "path": "/meta/stars", "value": 9},
        {"op": "test", "path": "/meta/stars", "value": 3},
    ]
    with pytest.raises(JsonPatchError) as excinfo:
        apply_patch(doc, patch)
    assert excinfo.value.index == 3
    assert doc == snapshot


def test_malformed_later_operation_prevents_any_application():
    doc = _doc()
    snapshot = copy.deepcopy(doc)
    with pytest.raises(JsonPatchError) as excinfo:
        apply_patch(doc, [{"op": "remove", "path": "/name"}, {"op": "copy", "path": "/a"}])
    assert excinfo.value.index == 1
    assert doc == snapshot


def test_empty_patch_returns_equal_copy():
    doc = _doc()
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc


def test_deterministic_results():
    patch = [
        {"op": "add", "path": "/z", "value": 1},
        {"op": "add", "path": "/a", "value": 2},
        {"op": "remove", "path": "/name"},
    ]
    first = apply_patch(_doc(), patch)
    second = apply_patch(_doc(), patch)
    assert first == second
    assert list(first) == list(second) == ["tags", "meta", "z", "a"]


@pytest.mark.parametrize(
    ("document", "error"),
    [({1: "a"}, TypeError), (object(), TypeError), ([float("inf")], ValueError)],
)
def test_rejects_non_json_document(document, error):
    with pytest.raises(error):
        apply_patch(document, [])


def test_scalar_documents_and_root_test():
    assert apply_patch(0, [{"op": "test", "path": "", "value": 0}]) == 0
    assert apply_patch("s", [{"op": "replace", "path": "", "value": "t"}]) == "t"
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch(5, [{"op": "test", "path": "/a/b", "value": 0}])
