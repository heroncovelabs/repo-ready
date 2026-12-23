import copy

import pytest

from repo_ready.schema_mask_redactor_a23p1 import REDACTED, redact


def test_key_name_redacted_at_any_depth():
    data = {
        "password": "a",
        "user": {"name": "bob", "password": "b"},
        "items": [{"token": "t", "id": 1}, {"nested": {"password": "c"}}],
    }
    assert redact(data, keys=["password", "token"]) == {
        "password": REDACTED,
        "user": {"name": "bob", "password": REDACTED},
        "items": [{"token": REDACTED, "id": 1}, {"nested": {"password": REDACTED}}],
    }


def test_dotted_path_only_matches_exact_location():
    data = {"user": {"password": "a"}, "admin": {"password": "b"}}
    assert redact(data, paths=["user.password"]) == {
        "user": {"password": REDACTED},
        "admin": {"password": "b"},
    }


def test_dotted_path_passes_through_arrays():
    data = {"users": [{"password": "a", "id": 1}, {"password": "b", "id": 2}]}
    assert redact(data, paths=["users.password"]) == {
        "users": [{"password": REDACTED, "id": 1}, {"password": REDACTED, "id": 2}]
    }


def test_path_to_object_masks_whole_subtree():
    data = {"auth": {"basic": {"user": "u", "pass": "p"}, "other": 1}}
    assert redact(data, paths=["auth.basic"]) == {
        "auth": {"basic": REDACTED, "other": 1}
    }


def test_key_and_path_combined():
    data = {"secret": 1, "a": {"secret": 2, "b": {"secret": 3}}}
    assert redact(data, keys=["secret"], paths=["a.b.secret"]) == {
        "secret": REDACTED,
        "a": {"secret": REDACTED, "b": {"secret": REDACTED}},
    }


def test_matching_is_case_sensitive():
    data = {"Password": "x", "password": "y"}
    assert redact(data, keys=["password"]) == {"Password": "x", "password": REDACTED}


def test_input_is_not_mutated():
    data = {"password": "a", "nested": {"token": ["x", {"password": "b"}]}}
    snapshot = copy.deepcopy(data)
    result = redact(data, keys=["password", "token"])
    assert data == snapshot
    assert result is not data
    assert result == {"password": REDACTED, "nested": {"token": REDACTED}}


def test_custom_mask_is_used():
    assert redact({"k": "v"}, keys=["k"], mask="<hidden>") == {"k": "<hidden>"}


def test_any_value_type_is_replaced_by_mask():
    data = {"a": None, "b": 0, "c": False, "d": [1, 2], "e": {"x": 1}}
    result = redact(data, keys=["a", "b", "c", "d", "e"])
    assert result == {k: REDACTED for k in "abcde"}


def test_no_keys_or_paths_returns_equal_copy():
    data = {"a": [1, {"b": "c"}], "d": None}
    result = redact(data)
    assert result == data
    assert result is not data
    assert result["a"] is not data["a"]


def test_missing_fields_are_ignored():
    data = {"a": {"b": 1}}
    assert redact(data, keys=["zzz"], paths=["a.c", "x.y"]) == {"a": {"b": 1}}


def test_scalar_and_tuple_roots():
    assert redact("text", keys=["password"]) == "text"
    assert redact(5, paths=["a"]) == 5
    assert redact(None) is None
    assert redact((1, {"password": 2}), keys=["password"]) == [1, {"password": REDACTED}]


def test_empty_keys_and_paths_accept_generators():
    data = {"password": 1}
    assert redact(data, keys=(k for k in []), paths=iter([])) == {"password": 1}
    assert redact(data, keys=(k for k in ["password"])) == {"password": REDACTED}


def test_keys_must_not_be_a_bare_string():
    with pytest.raises(TypeError):
        redact({"a": 1}, keys="a")


def test_paths_must_not_be_a_bare_string():
    with pytest.raises(TypeError):
        redact({"a": 1}, paths="a")


def test_non_string_key_name_rejected():
    with pytest.raises(TypeError):
        redact({"a": 1}, keys=[1])


def test_non_string_path_rejected():
    with pytest.raises(TypeError):
        redact({"a": 1}, paths=[("a",)])


def test_empty_key_name_rejected():
    with pytest.raises(ValueError):
        redact({"": 1}, keys=[""])


@pytest.mark.parametrize("path", ["", ".", ".a", "a.", "a..b"])
def test_empty_path_segments_rejected(path):
    with pytest.raises(ValueError):
        redact({"a": 1}, paths=[path])


def test_mask_must_be_string():
    with pytest.raises(TypeError):
        redact({"a": 1}, keys=["a"], mask=0)  # type: ignore[arg-type]


def test_non_string_object_key_rejected():
    with pytest.raises(TypeError, match="object keys must be str"):
        redact({"outer": {1: "x"}})


def test_unsupported_value_type_rejected_with_location():
    with pytest.raises(TypeError, match="outer.inner"):
        redact({"outer": {"inner": {1, 2}}})


def test_unsupported_root_type_rejected():
    with pytest.raises(TypeError, match="<root>"):
        redact(object())


def test_unsupported_value_inside_array_rejected():
    with pytest.raises(TypeError):
        redact({"items": [b"bytes"]})
