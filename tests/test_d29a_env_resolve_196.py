"""Deterministic unit tests for repo_ready.d29a_env_resolve_196."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.d29a_env_resolve_196 import (
    MAX_EXPANSION_DEPTH,
    MAX_NESTING,
    EnvCycleError,
    EnvInvalidLayerError,
    EnvMissingKeyError,
    EnvResolution,
    EnvResolveError,
    EnvSyntaxError,
    is_valid_name,
    resolve_env,
)


def test_plain_text_without_references_is_returned_unchanged() -> None:
    assert resolve_env("hello world") == EnvResolution("hello world", ())


def test_empty_template_and_no_layers_give_empty_value() -> None:
    assert resolve_env("") == EnvResolution("", ())


def test_reference_expands_from_layer() -> None:
    assert resolve_env("${HOST}", [{"HOST": "example"}]).value == "example"


def test_reference_inside_text_is_expanded() -> None:
    result = resolve_env("http://${HOST}:${PORT}/x", [{"HOST": "h", "PORT": "8080"}])
    assert result.value == "http://h:8080/x"


def test_default_used_when_name_is_undefined() -> None:
    result = resolve_env("${MODE:-dev}", [{}])
    assert result == EnvResolution("dev", ("MODE",))


def test_default_not_used_when_name_is_defined() -> None:
    result = resolve_env("${MODE:-dev}", [{"MODE": "prod"}])
    assert result == EnvResolution("prod", ())


def test_empty_defined_value_falls_back_to_default() -> None:
    assert resolve_env("${MODE:-dev}", [{"MODE": ""}]) == EnvResolution("dev", ("MODE",))


def test_empty_defined_value_without_default_is_empty_not_missing() -> None:
    assert resolve_env("[${MODE}]", [{"MODE": ""}]) == EnvResolution("[]", ())


def test_empty_default_is_allowed() -> None:
    assert resolve_env("a${X:-}b", [{}]) == EnvResolution("ab", ("X",))


def test_default_may_contain_text_and_stray_braces() -> None:
    assert resolve_env("${X:-a}b}c", [{}]).value == "ab}c"


def test_nested_default_reference_is_expanded() -> None:
    result = resolve_env("${A:-${B:-fallback}}", [{}])
    assert result == EnvResolution("fallback", ("A", "B"))


def test_nested_default_uses_defined_inner_value() -> None:
    assert resolve_env("${A:-${B:-fallback}}", [{"B": "bee"}]).value == "bee"


def test_defaults_used_are_unique_and_in_first_use_order() -> None:
    result = resolve_env("${B:-1}${A:-2}${B:-3}${A:-4}", [{}])
    assert result == EnvResolution("1234", ("B", "A"))


def test_earlier_layer_takes_precedence() -> None:
    result = resolve_env("${K}", [{"K": "first"}, {"K": "second", "Z": "z"}])
    assert result.value == "first"


def test_later_layer_supplies_names_missing_from_earlier_layers() -> None:
    assert resolve_env("${K}", [{}, {"K": "second"}]).value == "second"


def test_empty_value_in_earlier_layer_shadows_later_layer() -> None:
    assert resolve_env("${K:-d}", [{"K": ""}, {"K": "second"}]) == EnvResolution("d", ("K",))


def test_tuple_of_layers_is_accepted() -> None:
    assert resolve_env("${K}", ({"K": "v"},)).value == "v"


def test_layer_value_is_itself_a_template() -> None:
    result = resolve_env("${URL}", [{"URL": "${HOST:-localhost}/api"}])
    assert result == EnvResolution("localhost/api", ("HOST",))


def test_transitive_references_across_layers() -> None:
    result = resolve_env("${A}", [{"A": "${B}-a"}, {"B": "${C}-b"}, {"C": "c"}])
    assert result.value == "c-b-a"


def test_self_reference_is_a_cycle() -> None:
    with pytest.raises(EnvCycleError) as info:
        resolve_env("${A}", [{"A": "x${A}"}])
    assert info.value.chain == ("A", "A")


def test_two_name_cycle_reports_full_chain() -> None:
    with pytest.raises(EnvCycleError) as info:
        resolve_env("${A}", [{"A": "${B}", "B": "${A}"}])
    assert info.value.chain == ("A", "B", "A")


def test_cycle_through_default_is_detected() -> None:
    with pytest.raises(EnvCycleError):
        resolve_env("${A}", [{"A": "${B:-${A}}"}])


def test_cycle_error_is_a_resolve_error_and_value_error() -> None:
    with pytest.raises(ValueError):
        resolve_env("${A}", [{"A": "${A}"}])
    assert issubclass(EnvCycleError, EnvResolveError)


def test_repeated_reference_is_not_a_cycle() -> None:
    assert resolve_env("${A}${A}", [{"A": "x"}]).value == "xx"


def test_missing_key_lists_all_missing_names_in_first_use_order() -> None:
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_env("${Z} ${Y} ${Z} ${OK}", [{"OK": "1"}])
    assert info.value.keys == ("Z", "Y")
    assert "Z, Y" in str(info.value)


def test_missing_key_inside_layer_value_is_reported() -> None:
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_env("${A}", [{"A": "${DEEP}"}])
    assert info.value.keys == ("DEEP",)


def test_missing_key_without_layers_is_reported() -> None:
    with pytest.raises(EnvMissingKeyError):
        resolve_env("${A}")


def test_default_suppresses_missing_key() -> None:
    assert resolve_env("${A:-x}", []).value == "x"


def test_dollar_without_brace_is_literal() -> None:
    assert resolve_env("cost $5 and $HOME", []).value == "cost $5 and $HOME"


def test_dollar_at_end_is_literal() -> None:
    assert resolve_env("end$", []).value == "end$"


def test_dollar_before_reference_is_literal() -> None:
    assert resolve_env("$${A}", [{"A": "x"}]).value == "$x"


def test_unterminated_reference_is_syntax_error() -> None:
    with pytest.raises(EnvSyntaxError) as info:
        resolve_env("${A", [{"A": "x"}])
    assert info.value.position == 3


def test_unterminated_default_is_syntax_error() -> None:
    with pytest.raises(EnvSyntaxError):
        resolve_env("${A:-b", [])


def test_unterminated_nested_default_is_syntax_error() -> None:
    with pytest.raises(EnvSyntaxError):
        resolve_env("${A:-${B:-c}", [])


def test_empty_name_is_syntax_error() -> None:
    with pytest.raises(EnvSyntaxError):
        resolve_env("${}", [])


def test_name_starting_with_digit_is_syntax_error() -> None:
    with pytest.raises(EnvSyntaxError):
        resolve_env("${1A}", [])


def test_unexpected_character_after_name_is_syntax_error() -> None:
    with pytest.raises(EnvSyntaxError) as info:
        resolve_env("${A-x}", [])
    assert info.value.position == 3


def test_syntax_error_message_includes_position() -> None:
    with pytest.raises(EnvSyntaxError, match="position 2"):
        resolve_env("${}", [])


def test_nesting_at_limit_is_accepted() -> None:
    template = "".join("${A:-" for _ in range(MAX_NESTING)) + "x" + "}" * MAX_NESTING
    assert resolve_env(template, [{}]).value == "x"


def test_nesting_beyond_limit_is_syntax_error() -> None:
    depth = MAX_NESTING + 1
    template = "".join("${A:-" for _ in range(depth)) + "x" + "}" * depth
    with pytest.raises(EnvSyntaxError, match="nested deeper"):
        resolve_env(template, [{}])


def test_long_reference_chain_beyond_depth_limit_is_resolve_error() -> None:
    layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_EXPANSION_DEPTH + 5)}]
    layers[0][f"V{MAX_EXPANSION_DEPTH + 5}"] = "end"
    with pytest.raises(EnvResolveError, match="nested deeper"):
        resolve_env("${V0}", layers)


def test_reference_chain_within_depth_limit_resolves() -> None:
    count = 10
    layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(count)}]
    layers[0][f"V{count}"] = "end"
    assert resolve_env("${V0}", layers).value == "end"


def test_template_must_be_str() -> None:
    with pytest.raises(TypeError, match="template must be str"):
        resolve_env(b"${A}", [])  # type: ignore[arg-type]


def test_template_none_is_type_error() -> None:
    with pytest.raises(TypeError):
        resolve_env(None, [])  # type: ignore[arg-type]


def test_layers_must_be_list_or_tuple() -> None:
    with pytest.raises(TypeError, match="layers must be a list or tuple"):
        resolve_env("x", {"A": "1"})  # type: ignore[arg-type]


def test_layers_string_is_type_error_not_iterated() -> None:
    with pytest.raises(TypeError):
        resolve_env("x", "AB")  # type: ignore[arg-type]


def test_layer_must_be_mapping() -> None:
    with pytest.raises(TypeError, match="layer 1 must be a mapping"):
        resolve_env("x", [{}, ["A", "1"]])  # type: ignore[list-item]


def test_layer_key_must_be_str() -> None:
    with pytest.raises(TypeError, match="key must be str"):
        resolve_env("x", [{1: "a"}])  # type: ignore[dict-item]


def test_layer_value_must_be_str() -> None:
    with pytest.raises(TypeError, match="value for A must be str"):
        resolve_env("${A}", [{"A": 1}])  # type: ignore[dict-item]


def test_layer_value_none_is_type_error() -> None:
    with pytest.raises(TypeError):
        resolve_env("x", [{"A": None}])  # type: ignore[dict-item]


def test_invalid_name_in_unused_layer_record_is_still_rejected() -> None:
    with pytest.raises(EnvInvalidLayerError) as info:
        resolve_env("plain", [{"GOOD": "1", "bad-name": "2"}])
    assert info.value.layer_index == 0
    assert info.value.name == "bad-name"


def test_invalid_name_in_second_layer_reports_its_index() -> None:
    with pytest.raises(EnvInvalidLayerError) as info:
        resolve_env("plain", [{"A": "1"}, {"": "2"}])
    assert info.value.layer_index == 1


def test_non_ascii_name_is_invalid_layer_record() -> None:
    with pytest.raises(EnvInvalidLayerError):
        resolve_env("plain", [{"VÄR": "1"}])


def test_invalid_layer_record_is_checked_before_template() -> None:
    with pytest.raises(EnvInvalidLayerError):
        resolve_env("${", [{"a b": "1"}])


def test_is_valid_name_accepts_identifier_style_names() -> None:
    assert is_valid_name("A")
    assert is_valid_name("_x9")
    assert is_valid_name("HOME_DIR")


@pytest.mark.parametrize("value", ["", "9A", "a-b", "a b", "a.b", "A\n", "é"])
def test_is_valid_name_rejects_bad_strings(value: str) -> None:
    assert not is_valid_name(value)


@pytest.mark.parametrize("value", [None, 1, b"A", ["A"], ("A",)])
def test_is_valid_name_rejects_non_strings(value: object) -> None:
    assert not is_valid_name(value)


def test_result_is_frozen_dataclass() -> None:
    result = resolve_env("x", [])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.value = "y"  # type: ignore[misc]


def test_resolution_is_deterministic() -> None:
    layers = [{"A": "${B:-1}", "C": "${A}${D:-2}"}]
    first = resolve_env("${C}", layers)
    for _ in range(5):
        assert resolve_env("${C}", layers) == first


def test_input_layers_are_not_modified() -> None:
    layer = {"A": "${B:-1}"}
    resolve_env("${A}", [layer])
    assert layer == {"A": "${B:-1}"}


def test_errors_are_resolve_errors() -> None:
    assert issubclass(EnvSyntaxError, EnvResolveError)
    assert issubclass(EnvInvalidLayerError, EnvResolveError)
    assert issubclass(EnvMissingKeyError, EnvResolveError)
