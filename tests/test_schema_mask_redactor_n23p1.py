import copy

import pytest

from repo_ready.schema_mask_redactor_n23p1 import DEFAULT_MASK, redact


def test_default_mask_is_three_stars() -> None:
    assert DEFAULT_MASK == "***"


def test_redacts_top_level_key() -> None:
    assert redact({"password": "x", "name": "a"}, keys=["password"]) == {
        "password": "***",
        "name": "a",
    }


def test_redacts_key_name_at_any_depth() -> None:
    data = {"token": "t1", "outer": {"token": "t2", "inner": [{"token": "t3"}]}}
    assert redact(data, keys={"token"}) == {
        "token": "***",
        "outer": {"token": "***", "inner": [{"token": "***"}]},
    }


def test_key_match_is_case_sensitive() -> None:
    assert redact({"Password": "x", "password": "y"}, keys=["password"]) == {
        "Password": "x",
        "password": "***",
    }


def test_key_match_is_exact_not_substring() -> None:
    data = {"password_hash": "h", "mypassword": "m", "password": "p"}
    assert redact(data, keys=["password"]) == {
        "password_hash": "h",
        "mypassword": "m",
        "password": "***",
    }


def test_dotted_path_matches_only_from_root() -> None:
    data = {"user": {"password": "p"}, "password": "root", "x": {"user": {"password": "q"}}}
    assert redact(data, paths=["user.password"]) == {
        "user": {"password": "***"},
        "password": "root",
        "x": {"user": {"password": "q"}},
    }


def test_dotted_path_through_list_elements() -> None:
    data = {"items": [{"secret": 1}, {"secret": 2, "ok": True}], "other": {"secret": 3}}
    assert redact(data, paths=["items.secret"]) == {
        "items": [{"secret": "***"}, {"secret": "***", "ok": True}],
        "other": {"secret": 3},
    }


def test_list_index_is_not_a_path_segment() -> None:
    data = {"items": [{"a": 1}]}
    assert redact(data, paths=["items.0.a"]) == {"items": [{"a": 1}]}


def test_path_redacts_whole_subtree_without_recursing() -> None:
    data = {"creds": {"user": "u", "pw": "p"}}
    assert redact(data, paths=["creds"]) == {"creds": "***"}


def test_keys_and_paths_combine() -> None:
    data = {"api_key": "k", "db": {"password": "p", "host": "h"}, "a": {"b": {"c": 1}}}
    assert redact(data, keys=["api_key"], paths=["db.password"]) == {
        "api_key": "***",
        "db": {"password": "***", "host": "h"},
        "a": {"b": {"c": 1}},
    }


def test_custom_mask_value() -> None:
    assert redact({"k": "v"}, keys=["k"], mask="HIDDEN") == {"k": "HIDDEN"}


def test_custom_mask_can_be_none_or_number() -> None:
    assert redact({"k": "v"}, keys=["k"], mask=None) == {"k": None}
    assert redact({"k": "v"}, keys=["k"], mask=0) == {"k": 0}


def test_mask_is_used_as_is_not_copied_per_field() -> None:
    mask = {"redacted": True}
    out = redact({"a": 1, "b": 2}, keys=["a", "b"], mask=mask)
    assert out == {"a": mask, "b": mask}


def test_no_keys_or_paths_returns_equal_copy() -> None:
    data = {"a": [1, {"b": None}], "c": "d"}
    out = redact(data)
    assert out == data
    assert out is not data
    assert out["a"] is not data["a"]


def test_input_is_not_mutated() -> None:
    data = {"password": "p", "nested": {"password": "q", "list": [{"password": "r"}]}}
    snapshot = copy.deepcopy(data)
    redact(data, keys=["password"], paths=["nested.list"])
    assert data == snapshot


def test_output_preserves_key_order() -> None:
    data = {"z": 1, "password": "p", "a": {"y": 2, "token": "t", "x": 3}}
    out = redact(data, keys=["password", "token"])
    assert list(out) == ["z", "password", "a"]
    assert list(out["a"]) == ["y", "token", "x"]


def test_output_is_deterministic() -> None:
    data = {"b": {"token": 1}, "a": [{"token": 2, "c": 3}]}
    first = redact(data, keys=["token"])
    second = redact(data, keys=["token"])
    assert first == second
    assert repr(first) == repr(second)


def test_scalars_pass_through_unchanged() -> None:
    assert redact("secret") == "secret"
    assert redact(42, keys=["x"]) == 42
    assert redact(3.5) == 3.5
    assert redact(True) is True
    assert redact(None) is None


def test_top_level_list_is_traversed() -> None:
    data = [{"token": "a"}, [{"token": "b"}], "token"]
    assert redact(data, keys=["token"]) == [{"token": "***"}, [{"token": "***"}], "token"]


def test_top_level_list_with_path_redacts_by_path() -> None:
    data = [{"user": {"pw": 1}}, {"pw": 2}]
    assert redact(data, paths=["user.pw"]) == [{"user": {"pw": "***"}}, {"pw": 2}]


def test_tuples_stay_tuples() -> None:
    data = {"t": ({"token": 1}, 2)}
    out = redact(data, keys=["token"])
    assert out == {"t": ({"token": "***"}, 2)}
    assert isinstance(out["t"], tuple)


def test_empty_containers_are_preserved() -> None:
    data = {"a": {}, "b": [], "c": ()}
    assert redact(data, keys=["a"]) == {"a": "***", "b": [], "c": ()}
    assert redact({"a": {}, "b": []}) == {"a": {}, "b": []}


def test_shared_non_cyclic_references_are_allowed() -> None:
    shared = {"token": "t"}
    data = {"x": shared, "y": shared}
    assert redact(data, keys=["token"]) == {
        "x": {"token": "***"},
        "y": {"token": "***"},
    }


def test_redacted_value_containing_cycle_is_not_traversed() -> None:
    cyc: dict[str, object] = {"a": 1}
    cyc["self"] = cyc
    assert redact({"secret": cyc}, keys=["secret"]) == {"secret": "***"}


def test_cycle_raises_value_error() -> None:
    cyc: dict[str, object] = {"a": 1}
    cyc["self"] = cyc
    with pytest.raises(ValueError):
        redact(cyc)


def test_cycle_through_list_raises_value_error() -> None:
    lst: list[object] = [1]
    lst.append(lst)
    with pytest.raises(ValueError):
        redact({"x": lst}, keys=["none"])


def test_unsupported_value_type_raises_type_error() -> None:
    with pytest.raises(TypeError):
        redact({"a": {1, 2}})


def test_unsupported_top_level_type_raises_type_error() -> None:
    with pytest.raises(TypeError):
        redact(object())


def test_non_string_mapping_key_raises_type_error() -> None:
    with pytest.raises(TypeError):
        redact({1: "x"}, keys=["x"])


def test_bare_string_keys_raise_type_error() -> None:
    with pytest.raises(TypeError):
        redact({"password": "x"}, keys="password")


def test_bare_string_paths_raise_type_error() -> None:
    with pytest.raises(TypeError):
        redact({"password": "x"}, paths="password")


def test_non_string_key_name_raises_type_error() -> None:
    with pytest.raises(TypeError):
        redact({"a": 1}, keys=[1])  # type: ignore[list-item]


def test_non_string_path_raises_type_error() -> None:
    with pytest.raises(TypeError):
        redact({"a": 1}, paths=[("a",)])  # type: ignore[list-item]


def test_empty_key_name_raises_value_error() -> None:
    with pytest.raises(ValueError):
        redact({"a": 1}, keys=[""])


@pytest.mark.parametrize("path", ["", ".", "a.", ".a", "a..b"])
def test_invalid_dotted_path_raises_value_error(path: str) -> None:
    with pytest.raises(ValueError):
        redact({"a": 1}, paths=[path])


def test_keys_accepts_generator_and_set() -> None:
    data = {"a": 1, "b": 2, "c": 3}
    assert redact(data, keys=(k for k in ["a", "c"])) == {"a": "***", "b": 2, "c": "***"}
    assert redact(data, keys={"b"}) == {"a": 1, "b": "***", "c": 3}


def test_empty_keys_and_paths_are_noops() -> None:
    data = {"password": "x"}
    assert redact(data, keys=[], paths=()) == data


def test_duplicate_keys_and_paths_are_harmless() -> None:
    data = {"token": 1, "a": {"token": 2}}
    assert redact(data, keys=["token", "token"], paths=["a.token", "a.token"]) == {
        "token": "***",
        "a": {"token": "***"},
    }


def test_nested_deep_structure() -> None:
    data: dict[str, object] = {"leaf": "v"}
    for i in range(50):
        data = {f"level{i}": data, "secret": i}
    out = redact(data, keys=["secret"])
    node: object = out
    for _ in range(50):
        assert isinstance(node, dict)
        assert node["secret"] == "***"
        node = node[next(k for k in node if k != "secret")]
    assert node == {"leaf": "v"}
