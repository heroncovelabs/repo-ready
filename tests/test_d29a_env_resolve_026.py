"""Deterministic unit tests for repo_ready.d29a_env_resolve_026."""

from __future__ import annotations

import dataclasses
from collections import OrderedDict

import pytest

from repo_ready.d29a_env_resolve_026 import (
    EnvCycleError,
    EnvResolveError,
    EnvTemplateError,
    MissingEnvKeyError,
    ResolvedEnv,
    merge_layers,
    resolve_layers,
    resolve_template,
)


# --- happy paths -----------------------------------------------------------

def test_plain_text_passes_through() -> None:
    assert resolve_template("hello world", {}) == ResolvedEnv("hello world", (), ())


def test_empty_template_yields_empty_string() -> None:
    assert resolve_template("", {}).value == ""


def test_simple_reference_is_replaced() -> None:
    result = resolve_template("host=${HOST}", {"HOST": "example"})
    assert result.value == "host=example"
    assert result.used == ("HOST",)
    assert result.defaulted == ()


def test_default_used_when_unset() -> None:
    result = resolve_template("${PORT:-8080}", {})
    assert result.value == "8080"
    assert result.used == ()
    assert result.defaulted == ("PORT",)


def test_default_ignored_when_set() -> None:
    result = resolve_template("${PORT:-8080}", {"PORT": "9000"})
    assert result.value == "9000"
    assert result.used == ("PORT",)
    assert result.defaulted == ()


def test_default_used_when_set_but_empty() -> None:
    result = resolve_template("${PORT:-8080}", {"PORT": ""})
    assert result.value == "8080"
    assert result.defaulted == ("PORT",)


def test_empty_default_is_allowed() -> None:
    assert resolve_template("[${X:-}]", {}).value == "[]"


def test_set_empty_value_without_default_is_empty() -> None:
    result = resolve_template("[${X}]", {"X": ""})
    assert result.value == "[]"
    assert result.used == ("X",)


def test_default_may_contain_reference() -> None:
    result = resolve_template("${A:-${B:-fallback}}", {})
    assert result.value == "fallback"
    assert result.defaulted == ("A", "B")


def test_default_with_reference_uses_inner_value() -> None:
    assert resolve_template("${A:-${B}}", {"B": "bee"}).value == "bee"


def test_default_may_contain_colon_and_dollar_text() -> None:
    assert resolve_template("${A:-a:b$c}", {}).value == "a:b$c"


def test_bare_dollar_is_literal() -> None:
    assert resolve_template("$HOME and $ and $1 and $${X:-y}", {}).value == "$HOME and $ and $1 and $y"


def test_literal_closing_brace_outside_reference_is_kept() -> None:
    assert resolve_template("a}b", {}).value == "a}b"


def test_env_values_can_be_templates() -> None:
    env = {"BASE": "https://${HOST:-localhost}", "HOST": "api.test"}
    result = resolve_template("${BASE}/v1", env)
    assert result.value == "https://api.test/v1"
    assert result.used == ("BASE", "HOST")


def test_env_value_default_resolves_inside_layer() -> None:
    env = {"URL": "${SCHEME:-http}://x"}
    assert resolve_template("${URL}", env).value == "http://x"


def test_repeated_reference_is_memoised_and_consistent() -> None:
    env = {"A": "${B}${B}", "B": "x"}
    assert resolve_template("${A}-${A}", env).value == "xx-xx"


def test_diamond_references_resolve() -> None:
    env = {"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}
    assert resolve_template("${A}", env).value == "dd"


def test_used_and_defaulted_are_sorted_and_unique() -> None:
    env = {"Z": "1", "M": "2"}
    result = resolve_template("${Z}${M}${Z}${Q:-q}${B:-b}", env)
    assert result.used == ("M", "Z")
    assert result.defaulted == ("B", "Q")


def test_unused_env_entries_do_not_affect_result() -> None:
    result = resolve_template("${A}", {"A": "a", "UNUSED": "x"})
    assert result == ResolvedEnv("a", ("A",), ())


def test_names_may_start_with_underscore_and_contain_digits() -> None:
    assert resolve_template("${_x1_Y}", {"_x1_Y": "ok"}).value == "ok"


def test_ordered_mapping_is_accepted() -> None:
    env = OrderedDict([("A", "1"), ("B", "2")])
    assert resolve_template("${A}${B}", env).value == "12"


def test_result_is_frozen_dataclass() -> None:
    result = resolve_template("x", {})
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.value = "y"  # type: ignore[misc]


def test_max_depth_allows_exact_limit() -> None:
    env = {"A": "${B}", "B": "ok"}
    assert resolve_template("${A}", env, max_depth=2).value == "ok"


# --- cycles -----------------------------------------------------------------

def test_self_reference_is_a_cycle() -> None:
    with pytest.raises(EnvCycleError) as info:
        resolve_template("${A}", {"A": "${A}"})
    assert info.value.cycle == ("A", "A")


def test_two_cycle_reports_chain() -> None:
    with pytest.raises(EnvCycleError) as info:
        resolve_template("${A}", {"A": "${B}", "B": "${A}"})
    assert info.value.cycle == ("A", "B", "A")


def test_cycle_chain_excludes_prefix_outside_loop() -> None:
    env = {"TOP": "${A}", "A": "${B}", "B": "${C}", "C": "${B}"}
    with pytest.raises(EnvCycleError) as info:
        resolve_template("${TOP}", env)
    assert info.value.cycle == ("B", "C", "B")


def test_self_reference_through_default_is_a_cycle() -> None:
    with pytest.raises(EnvCycleError):
        resolve_template("${A:-${A}}", {})


def test_cycle_error_message_names_variables() -> None:
    with pytest.raises(EnvCycleError, match="A -> B -> A"):
        resolve_template("${A}", {"A": "${B}", "B": "${A}"})


def test_cycle_is_error_even_when_default_exists() -> None:
    with pytest.raises(EnvCycleError):
        resolve_template("${A:-z}", {"A": "${A:-z}"})


# --- missing keys -----------------------------------------------------------

def test_missing_key_raises_with_name() -> None:
    with pytest.raises(MissingEnvKeyError) as info:
        resolve_template("${TOKEN_URL}", {})
    assert info.value.names == ("TOKEN_URL",)
    assert "TOKEN_URL" in str(info.value)


def test_all_missing_keys_reported_sorted_and_unique() -> None:
    with pytest.raises(MissingEnvKeyError) as info:
        resolve_template("${Z}${A}${Z}${M:-ok}", {})
    assert info.value.names == ("A", "Z")


def test_missing_key_inside_env_value_is_reported() -> None:
    with pytest.raises(MissingEnvKeyError) as info:
        resolve_template("${A}", {"A": "x${NOPE}"})
    assert info.value.names == ("NOPE",)


def test_missing_key_in_unused_branch_of_default_is_not_reported() -> None:
    assert resolve_template("${A:-${B}}", {"A": "a"}).value == "a"


def test_missing_key_error_is_resolve_error() -> None:
    with pytest.raises(EnvResolveError):
        resolve_template("${X}", {})


# --- malformed templates ------------------------------------------------------

@pytest.mark.parametrize(
    "template",
    [
        "${",
        "${A",
        "${A:-b",
        "${A:-${B}",
        "${}",
        "${:-x}",
        "${1A}",
        "${A B}",
        "${A-x}",
        "${A:=x}",
        "${A:}",
        "${A:-${}}",
        "${A.B}",
    ],
)
def test_malformed_template_raises_template_error(template: str) -> None:
    with pytest.raises(EnvTemplateError):
        resolve_template(template, {})


def test_template_error_message_has_offset() -> None:
    with pytest.raises(EnvTemplateError, match="offset 2"):
        resolve_template("${}", {})


def test_nesting_beyond_max_depth_is_rejected() -> None:
    template = "${A:-${B:-${C:-${D:-x}}}}"
    with pytest.raises(EnvTemplateError, match="nesting"):
        resolve_template(template, {}, max_depth=3)


def test_nesting_at_max_depth_is_accepted() -> None:
    template = "${A:-${B:-x}}"
    assert resolve_template(template, {}, max_depth=2).value == "x"


def test_malformed_env_value_is_rejected_even_if_unused() -> None:
    with pytest.raises(EnvTemplateError, match="BAD"):
        resolve_template("ok", {"BAD": "${oops"})


# --- depth limit -------------------------------------------------------------

def test_chain_longer_than_max_depth_is_rejected() -> None:
    env = {f"V{i}": f"${{V{i + 1}}}" for i in range(10)}
    env["V10"] = "end"
    with pytest.raises(EnvResolveError, match="deeper"):
        resolve_template("${V0}", env, max_depth=5)


def test_chain_within_max_depth_resolves() -> None:
    env = {f"V{i}": f"${{V{i + 1}}}" for i in range(4)}
    env["V4"] = "end"
    assert resolve_template("${V0}", env, max_depth=10).value == "end"


# --- argument validation ------------------------------------------------------

@pytest.mark.parametrize("template", [None, 1, b"${A}", ["${A}"], 1.5])
def test_template_must_be_str(template: object) -> None:
    with pytest.raises(TypeError):
        resolve_template(template, {})  # type: ignore[arg-type]


@pytest.mark.parametrize("env", [None, [], "A=1", ("A", "1"), 0])
def test_env_must_be_mapping(env: object) -> None:
    with pytest.raises(TypeError):
        resolve_template("x", env)  # type: ignore[arg-type]


def test_env_value_must_be_str() -> None:
    with pytest.raises(TypeError, match="int"):
        resolve_template("x", {"A": 1})  # type: ignore[dict-item]


def test_unused_env_value_must_be_str() -> None:
    with pytest.raises(TypeError):
        resolve_template("x", {"A": None})  # type: ignore[dict-item]


def test_env_value_list_is_rejected_without_hashing() -> None:
    with pytest.raises(TypeError):
        resolve_template("x", {"A": ["nested"]})  # type: ignore[dict-item]


def test_env_key_must_be_str() -> None:
    with pytest.raises(TypeError):
        resolve_template("x", {1: "a"})  # type: ignore[dict-item]


@pytest.mark.parametrize("key", ["", "A B", "1A", "A-B", "A.B"])
def test_env_key_must_be_valid_name(key: str) -> None:
    with pytest.raises(EnvResolveError):
        resolve_template("x", {key: "v"})


@pytest.mark.parametrize("max_depth", [0, -1, 257, 1.0, "3", None, True])
def test_max_depth_is_validated(max_depth: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        resolve_template("x", {}, max_depth=max_depth)  # type: ignore[arg-type]


def test_huge_max_depth_is_rejected_cleanly() -> None:
    with pytest.raises(ValueError):
        resolve_template("x", {}, max_depth=10**30)


def test_max_depth_must_be_keyword() -> None:
    with pytest.raises(TypeError):
        resolve_template("x", {}, 5)  # type: ignore[misc]


# --- layers -----------------------------------------------------------------

def test_merge_layers_later_wins() -> None:
    merged = merge_layers([{"A": "1", "B": "1"}, {"B": "2"}])
    assert merged == {"A": "1", "B": "2"}


def test_merge_empty_layers_is_empty() -> None:
    assert merge_layers([]) == {}


def test_merge_layers_accepts_tuple_of_mappings() -> None:
    assert merge_layers(({"A": "1"},)) == {"A": "1"}


def test_resolve_layers_uses_merged_values() -> None:
    result = resolve_layers("${HOST}:${PORT:-80}", [{"HOST": "a", "PORT": "1"}, {"PORT": "2"}])
    assert result.value == "a:2"
    assert result.used == ("HOST", "PORT")


def test_resolve_layers_with_no_layers_uses_defaults() -> None:
    result = resolve_layers("${X:-d}", [])
    assert result == ResolvedEnv("d", (), ("X",))


def test_resolve_layers_missing_key_reports_across_layers() -> None:
    with pytest.raises(MissingEnvKeyError) as info:
        resolve_layers("${A}${B}", [{"A": "1"}, {}])
    assert info.value.names == ("B",)


def test_layer_value_must_be_str() -> None:
    with pytest.raises(TypeError):
        merge_layers([{"A": 1}])  # type: ignore[dict-item]


def test_layers_must_be_sequence() -> None:
    with pytest.raises(TypeError):
        merge_layers({"A": "1"})  # type: ignore[arg-type]


def test_layers_must_not_be_string() -> None:
    with pytest.raises(TypeError):
        resolve_layers("x", "AB")  # type: ignore[arg-type]


def test_layer_entry_must_be_mapping() -> None:
    with pytest.raises(TypeError, match=r"layers\[1\]"):
        merge_layers([{"A": "1"}, ["A", "2"]])  # type: ignore[list-item]


def test_layer_key_must_be_valid_name() -> None:
    with pytest.raises(EnvResolveError):
        merge_layers([{"bad key": "1"}])


def test_resolve_layers_validates_max_depth() -> None:
    with pytest.raises(ValueError):
        resolve_layers("x", [], max_depth=0)


def test_resolve_layers_detects_cycle_across_layers() -> None:
    with pytest.raises(EnvCycleError):
        resolve_layers("${A}", [{"A": "${B}"}, {"B": "${A}"}])


# --- determinism -------------------------------------------------------------

def test_result_is_deterministic_regardless_of_insertion_order() -> None:
    env_a = {"X": "1", "Y": "${X}", "Z": "3"}
    env_b = {"Z": "3", "Y": "${X}", "X": "1"}
    template = "${Y}${Z:-q}${W:-w}"
    assert resolve_template(template, env_a) == resolve_template(template, env_b)


def test_missing_error_is_deterministic_regardless_of_order() -> None:
    names = []
    for template in ("${B}${A}", "${A}${B}"):
        with pytest.raises(MissingEnvKeyError) as info:
            resolve_template(template, {})
        names.append(info.value.names)
    assert names[0] == names[1] == ("A", "B")
