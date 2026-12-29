"""Unit tests for repo_ready.d29a_env_resolve_116 (variant d29a-116)."""

from __future__ import annotations

from collections import OrderedDict

import pytest

from repo_ready.d29a_env_resolve_116 import (
    DEFAULT_MAX_DEPTH,
    EnvCycleError,
    EnvLayerError,
    EnvResolveError,
    EnvTemplateSyntaxError,
    MissingEnvKeyError,
    ResolvedEnv,
    resolve_env_template,
)


def resolve(template, *layers, **kwargs):
    return resolve_env_template(template, list(layers), **kwargs)


# ---------- happy paths ----------


def test_plain_text_is_returned_unchanged():
    result = resolve("hello world", {})
    assert result == ResolvedEnv(value="hello world", referenced=(), used_defaults=())


def test_simple_reference_uses_layer_value():
    assert resolve("${A}", {"A": "1"}).value == "1"


def test_default_used_when_unset():
    result = resolve("${A:-fallback}", {})
    assert result.value == "fallback"
    assert result.used_defaults == ("A",)


def test_default_not_used_when_set():
    result = resolve("${A:-fallback}", {"A": "x"})
    assert result.value == "x"
    assert result.used_defaults == ()


def test_later_layer_overrides_earlier():
    result = resolve("${A}", {"A": "low"}, {"A": "high"})
    assert result.value == "high"


def test_earlier_layer_used_when_later_lacks_key():
    assert resolve("${A}", {"A": "low"}, {"B": "x"}).value == "low"


def test_layer_values_are_templates_expanded_recursively():
    layers = [{"HOST": "example.org", "URL": "https://${HOST}:${PORT:-443}"}]
    result = resolve("${URL}", *layers)
    assert result.value == "https://example.org:443"
    assert result.referenced == ("HOST", "PORT", "URL")
    assert result.used_defaults == ("PORT",)


def test_default_may_contain_references():
    result = resolve("${A:-${B:-deep}}", {})
    assert result.value == "deep"
    assert result.used_defaults == ("A", "B")


def test_default_with_reference_to_set_variable():
    assert resolve("${A:-x${B}y}", {"B": "b"}).value == "xby"


def test_empty_value_counts_as_unset_when_default_given():
    result = resolve("${A:-dflt}", {"A": ""})
    assert result.value == "dflt"
    assert result.used_defaults == ("A",)


def test_empty_value_without_default_is_empty_not_missing():
    result = resolve("[${A}]", {"A": ""})
    assert result.value == "[]"
    assert result.used_defaults == ()


def test_empty_default_is_allowed():
    assert resolve("x${A:-}y", {}).value == "xy"


def test_text_around_references_is_kept():
    assert resolve("a${A}b${B}c", {"A": "1", "B": "2"}).value == "a1b2c"


def test_dollar_without_brace_is_literal():
    assert resolve("cost $5 and $ alone $$", {}).value == "cost $5 and $ alone $$"


def test_stray_closing_brace_is_literal_at_top_level():
    assert resolve("a}b", {}).value == "a}b"


def test_empty_template_and_no_layers():
    assert resolve("") == ResolvedEnv(value="", referenced=(), used_defaults=())


def test_empty_layers_sequence_with_default():
    assert resolve("${A:-z}").value == "z"


def test_layer_can_be_any_mapping_type():
    assert resolve("${A}", OrderedDict(A="ord")).value == "ord"


def test_tuple_of_layers_accepted():
    result = resolve_env_template("${A}", ({"A": "1"}, {"A": "2"}))
    assert result.value == "2"


def test_referenced_and_used_defaults_are_sorted_and_unique():
    result = resolve("${Z:-1}${A:-2}${Z:-1}${M}", {"M": "m"})
    assert result.referenced == ("A", "M", "Z")
    assert result.used_defaults == ("A", "Z")


def test_names_allow_underscores_and_digits():
    assert resolve("${_x1_Y2}", {"_x1_Y2": "ok"}).value == "ok"


def test_unused_default_branch_is_not_reported():
    result = resolve("${A:-${B}}", {"A": "set"})
    assert result.value == "set"
    assert result.referenced == ("A",)
    assert result.used_defaults == ()


def test_first_closing_brace_ends_default():
    assert resolve("${A:-{x}}", {}).value == "{x}"  # first '}' ends the default


def test_deterministic_repeated_calls():
    layers = [{"A": "${B}", "B": "b"}]
    assert resolve("${A}", *layers) == resolve("${A}", *layers)


def test_resolved_env_is_frozen():
    result = resolve("x", {})
    with pytest.raises(Exception):
        result.value = "y"  # type: ignore[misc]


def test_max_depth_default_constant():
    assert DEFAULT_MAX_DEPTH >= 1


# ---------- boundary values ----------


def test_chain_within_max_depth_resolves():
    layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(9)} | {"V9": "end"}]
    assert resolve("${V0}", *layers, max_depth=20).value == "end"


def test_chain_exceeding_max_depth_raises():
    layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(9)} | {"V9": "end"}]
    with pytest.raises(EnvResolveError, match="max_depth=3"):
        resolve("${V0}", *layers, max_depth=3)


def test_max_depth_one_allows_top_level_literal():
    assert resolve("plain", {}, max_depth=1).value == "plain"


def test_max_depth_one_allows_single_level_reference():
    assert resolve("${A}", {"A": "x"}, max_depth=1).value == "x"


def test_max_depth_one_rejects_nested_reference():
    with pytest.raises(EnvResolveError):
        resolve("${A}", {"A": "${B}", "B": "x"}, max_depth=1)


def test_long_name_and_value_are_handled():
    name = "N" * 500
    value = "v" * 100_000
    assert resolve("${" + name + "}", {name: value}).value == value


def test_many_layers():
    layers = [{"A": str(i)} for i in range(500)]
    assert resolve("${A}", *layers).value == "499"


# ---------- cycles ----------


def test_self_reference_is_cycle():
    with pytest.raises(EnvCycleError) as info:
        resolve("${A}", {"A": "${A}"})
    assert info.value.chain == ("A", "A")


def test_two_step_cycle_reports_chain():
    with pytest.raises(EnvCycleError) as info:
        resolve("${A}", {"A": "${B}", "B": "${A}"})
    assert info.value.chain == ("A", "B", "A")
    assert "A -> B -> A" in str(info.value)


def test_cycle_chain_starts_at_repeated_name():
    layers = [{"X": "${A}", "A": "${B}", "B": "${C}", "C": "${B}"}]
    with pytest.raises(EnvCycleError) as info:
        resolve("${X}", *layers)
    assert info.value.chain == ("B", "C", "B")


def test_cycle_through_default_is_detected():
    with pytest.raises(EnvCycleError):
        resolve("${A:-${A}}", {})


def test_cycle_in_unused_layer_value_is_not_an_error():
    assert resolve("ok", {"A": "${B}", "B": "${A}"}).value == "ok"


def test_repeated_non_cyclic_reference_is_fine():
    layers = [{"A": "x", "B": "${A}${A}"}]
    assert resolve("${B}${B}", *layers).value == "xxxx"


def test_cycle_error_is_resolve_error():
    with pytest.raises(EnvResolveError):
        resolve("${A}", {"A": "${A}"})


# ---------- missing keys ----------


def test_missing_key_raises_with_key():
    with pytest.raises(MissingEnvKeyError) as info:
        resolve("${NOPE}", {})
    assert info.value.key == "NOPE"
    assert info.value.chain == ()
    assert "NOPE" in str(info.value)


def test_missing_key_reports_reference_chain():
    with pytest.raises(MissingEnvKeyError) as info:
        resolve("${A}", {"A": "${B}"})
    assert info.value.key == "B"
    assert info.value.chain == ("A",)
    assert "A" in str(info.value)


def test_missing_key_in_default_does_not_raise():
    assert resolve("${A:-${B:-c}}", {}).value == "c"


def test_missing_key_in_default_chain_raises():
    with pytest.raises(MissingEnvKeyError) as info:
        resolve("${A:-${B}}", {})
    assert info.value.key == "B"


def test_missing_key_is_resolve_error():
    with pytest.raises(EnvResolveError):
        resolve("${A}", {})


def test_missing_key_with_empty_layers():
    with pytest.raises(MissingEnvKeyError):
        resolve("${A}")


# ---------- malformed templates ----------


@pytest.mark.parametrize(
    "template",
    [
        "${",
        "${A",
        "${A:-",
        "${A:-x",
        "${A:-${B}",
        "${}",
        "${:-x}",
        "${1A}",
        "${A-B}",
        "${A:x}",
        "${A x}",
        "${ A}",
        "${A:-x${}",
    ],
)
def test_malformed_template_raises_syntax_error(template):
    with pytest.raises(EnvTemplateSyntaxError):
        resolve(template, {})


def test_syntax_error_is_value_error_and_resolve_error():
    with pytest.raises(ValueError):
        resolve("${", {})
    with pytest.raises(EnvResolveError):
        resolve("${", {})


# ---------- layer validation ----------


def test_layers_must_be_sequence_not_mapping():
    with pytest.raises(TypeError):
        resolve_env_template("x", {"A": "1"})  # type: ignore[arg-type]


def test_layers_must_not_be_string():
    with pytest.raises(TypeError):
        resolve_env_template("x", "A=1")  # type: ignore[arg-type]


def test_layers_must_not_be_bytes():
    with pytest.raises(TypeError):
        resolve_env_template("x", b"ab")  # type: ignore[arg-type]


def test_layers_must_not_be_none():
    with pytest.raises(TypeError):
        resolve_env_template("x", None)  # type: ignore[arg-type]


def test_layer_must_be_mapping():
    with pytest.raises(TypeError, match=r"layers\[1\]"):
        resolve_env_template("x", [{}, ["A", "1"]])  # type: ignore[list-item]


def test_layer_none_is_rejected_even_if_unused():
    with pytest.raises(TypeError):
        resolve_env_template("x", [None])  # type: ignore[list-item]


def test_layer_key_must_be_str():
    with pytest.raises(TypeError):
        resolve_env_template("x", [{1: "a"}])  # type: ignore[dict-item]


def test_layer_key_must_be_valid_name_even_if_unused():
    with pytest.raises(EnvLayerError):
        resolve_env_template("x", [{"BAD-NAME": "a"}])


def test_layer_key_empty_string_rejected():
    with pytest.raises(EnvLayerError):
        resolve_env_template("x", [{"": "a"}])


def test_layer_key_with_leading_digit_rejected():
    with pytest.raises(EnvLayerError):
        resolve_env_template("x", [{"1A": "a"}])


def test_layer_value_must_be_str_even_if_unused():
    with pytest.raises(TypeError):
        resolve_env_template("x", [{"A": ["list"]}])  # type: ignore[dict-item]


def test_layer_value_int_rejected():
    with pytest.raises(TypeError):
        resolve_env_template("x", [{"A": 1}])  # type: ignore[dict-item]


def test_layer_value_bool_rejected():
    with pytest.raises(TypeError):
        resolve_env_template("x", [{"A": True}])  # type: ignore[dict-item]


def test_layer_value_with_bad_syntax_rejected_even_if_unused():
    with pytest.raises(EnvTemplateSyntaxError):
        resolve_env_template("x", [{"A": "${oops"}])


def test_layer_record_error_is_checked_before_template_use():
    with pytest.raises(EnvLayerError):
        resolve_env_template("${A}", [{"A": "1", "B C": "2"}])


def test_empty_layer_mapping_is_valid():
    assert resolve("x", {}, {}).value == "x"


# ---------- argument validation ----------


@pytest.mark.parametrize("bad", [None, 1, b"${A}", ["${A}"], {"A": "1"}])
def test_template_must_be_str(bad):
    with pytest.raises(TypeError):
        resolve_env_template(bad, [{}])  # type: ignore[arg-type]


def test_template_str_subclass_accepted():
    class Tpl(str):
        pass

    assert resolve_env_template(Tpl("${A:-y}"), [{}]).value == "y"


@pytest.mark.parametrize("bad", [0, -1, 1.5, "3", None])
def test_max_depth_must_be_positive_int(bad):
    with pytest.raises((TypeError, ValueError)):
        resolve("x", {}, max_depth=bad)  # type: ignore[arg-type]


def test_max_depth_bool_rejected():
    with pytest.raises(TypeError):
        resolve("x", {}, max_depth=True)  # type: ignore[arg-type]


def test_max_depth_zero_rejected_with_value_error():
    with pytest.raises(ValueError):
        resolve("x", {}, max_depth=0)


def test_max_depth_huge_int_accepted():
    assert resolve("${A}", {"A": "1"}, max_depth=10**30).value == "1"


def test_template_with_nul_and_unicode_kept():
    assert resolve("\u00e9\x00${A}", {"A": "\u2603"}).value == "\u00e9\x00\u2603"


def test_list_layer_not_mutated():
    layer = {"A": "1"}
    layers = [layer]
    resolve("${A}", *layers)
    assert layers == [{"A": "1"}] and layer == {"A": "1"}
