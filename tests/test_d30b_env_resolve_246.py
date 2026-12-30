"""Unit tests for repo_ready.d30b_env_resolve_246."""

from __future__ import annotations

import pytest

from repo_ready.d30b_env_resolve_246 import (
    CycleError,
    EnvResolveError,
    MissingKeyError,
    ResolveResult,
    TemplateSyntaxError,
    merge_layers,
    resolve_layers,
    resolve_template,
    resolve_with_report,
)


# --- happy paths -----------------------------------------------------------


def test_plain_text_is_returned_unchanged() -> None:
    assert resolve_template("hello world", {}) == "hello world"


def test_empty_template_resolves_to_empty_string() -> None:
    assert resolve_template("", {}) == ""


def test_simple_reference() -> None:
    assert resolve_template("http://${HOST}:8080", {"HOST": "example"}) == "http://example:8080"


def test_default_used_when_missing() -> None:
    assert resolve_template("${PORT:-8080}", {}) == "8080"


def test_default_used_when_empty() -> None:
    assert resolve_template("${PORT:-8080}", {"PORT": ""}) == "8080"


def test_value_wins_over_default() -> None:
    assert resolve_template("${PORT:-8080}", {"PORT": "9000"}) == "9000"


def test_empty_default_is_allowed() -> None:
    assert resolve_template("[${X:-}]", {}) == "[]"


def test_empty_value_without_default_is_empty() -> None:
    assert resolve_template("[${X}]", {"X": ""}) == "[]"


def test_multiple_references_in_one_template() -> None:
    env = {"A": "1", "B": "2"}
    assert resolve_template("${A}-${B}-${C:-3}", env) == "1-2-3"


def test_same_reference_repeated_is_not_a_cycle() -> None:
    assert resolve_template("${A}${A}${A}", {"A": "x"}) == "xxx"


def test_env_value_is_itself_a_template() -> None:
    env = {"BASE": "/srv", "DATA": "${BASE}/data"}
    assert resolve_template("${DATA}", env) == "/srv/data"


def test_nested_default_references_another_layer() -> None:
    assert resolve_template("${A:-${B:-fallback}}", {}) == "fallback"
    assert resolve_template("${A:-${B:-fallback}}", {"B": "bee"}) == "bee"
    assert resolve_template("${A:-${B:-fallback}}", {"A": "ay", "B": "bee"}) == "ay"


def test_default_with_literal_text_and_nested_reference() -> None:
    assert resolve_template("${URL:-http://${HOST:-localhost}:80}", {}) == "http://localhost:80"


def test_lone_dollar_is_literal() -> None:
    assert resolve_template("cost $5 and $ alone", {}) == "cost $5 and $ alone"


def test_dollar_at_end_is_literal() -> None:
    assert resolve_template("price$", {}) == "price$"


def test_default_may_contain_dollar_without_brace() -> None:
    assert resolve_template("${X:-$5}", {}) == "$5"


def test_names_allow_underscores_and_digits() -> None:
    assert resolve_template("${_A1_b2}", {"_A1_b2": "ok"}) == "ok"


def test_unicode_literal_text_preserved() -> None:
    assert resolve_template("héllo ${N:-wörld}", {}) == "héllo wörld"


# --- cycles ----------------------------------------------------------------


def test_self_reference_in_env_is_cycle() -> None:
    with pytest.raises(CycleError) as info:
        resolve_template("${A}", {"A": "${A}"})
    assert info.value.cycle == ("A", "A")


def test_mutual_reference_is_cycle_with_path() -> None:
    env = {"A": "${B}", "B": "${C}", "C": "${A}"}
    with pytest.raises(CycleError) as info:
        resolve_template("${A}", env)
    assert info.value.cycle == ("A", "B", "C", "A")


def test_cycle_only_reports_loop_members() -> None:
    env = {"ROOT": "${A}", "A": "${B}", "B": "${A}"}
    with pytest.raises(CycleError) as info:
        resolve_template("${ROOT}", env)
    assert info.value.cycle == ("A", "B", "A")


def test_default_referencing_itself_is_cycle() -> None:
    with pytest.raises(CycleError) as info:
        resolve_template("${A:-${A}}", {})
    assert info.value.cycle == ("A", "A")


def test_cycle_error_is_env_resolve_error() -> None:
    with pytest.raises(EnvResolveError):
        resolve_template("${A}", {"A": "${A}"})


def test_cycle_is_raised_by_report_too() -> None:
    with pytest.raises(CycleError):
        resolve_with_report("${A}", {"A": "${B}", "B": "${A}"})


# --- missing keys ----------------------------------------------------------


def test_missing_key_raises_with_key_and_chain() -> None:
    with pytest.raises(MissingKeyError) as info:
        resolve_template("${NOPE}", {})
    assert info.value.key == "NOPE"
    assert info.value.chain == ()
    assert "NOPE" in str(info.value)


def test_missing_key_reached_through_env_has_chain() -> None:
    env = {"DATA": "${BASE}/data"}
    with pytest.raises(MissingKeyError) as info:
        resolve_template("${DATA}", env)
    assert info.value.key == "BASE"
    assert info.value.chain == ("DATA",)
    assert "DATA" in str(info.value)


def test_missing_key_error_is_env_resolve_error() -> None:
    with pytest.raises(EnvResolveError):
        resolve_template("${X}", {})


def test_missing_key_with_default_does_not_raise() -> None:
    assert resolve_template("${X:-d}", {}) == "d"


def test_report_collects_missing_sorted_and_unique() -> None:
    result = resolve_with_report("${Z}${A}${Z}${M:-ok}", {})
    assert result == ResolveResult(value="ok", missing=("A", "Z"))


def test_report_value_keeps_known_parts() -> None:
    result = resolve_with_report("${HOST}:${PORT}", {"HOST": "h"})
    assert result.value == "h:"
    assert result.missing == ("PORT",)


def test_report_has_no_missing_when_all_resolved() -> None:
    result = resolve_with_report("${A:-x}", {})
    assert result.value == "x"
    assert result.missing == ()


def test_report_missing_through_nested_env_value() -> None:
    result = resolve_with_report("${DATA}", {"DATA": "${BASE}/x"})
    assert result.missing == ("BASE",)
    assert result.value == "/x"


def test_report_result_is_frozen() -> None:
    result = resolve_with_report("a", {})
    with pytest.raises(AttributeError):
        result.value = "b"  # type: ignore[misc]


# --- syntax errors ---------------------------------------------------------


@pytest.mark.parametrize(
    "template",
    [
        "${",
        "${A",
        "${A:-x",
        "${A:-${B}",
        "${1A}",
        "${}",
        "${A-B}",
        "${-x}",
        "${A B}",
        "${A:-x${",
    ],
)
def test_malformed_template_raises_syntax_error(template: str) -> None:
    with pytest.raises(TemplateSyntaxError):
        resolve_template(template, {})


def test_syntax_error_is_env_resolve_error() -> None:
    with pytest.raises(EnvResolveError):
        resolve_with_report("${A", {})


def test_syntax_error_reported_even_if_value_would_be_ok() -> None:
    with pytest.raises(TemplateSyntaxError):
        resolve_template("${A:-x", {"A": "1"})


# --- layers ----------------------------------------------------------------


def test_merge_layers_later_wins() -> None:
    merged = merge_layers([{"A": "1", "B": "2"}, {"B": "3"}])
    assert merged == {"A": "1", "B": "3"}


def test_merge_layers_empty_sequence() -> None:
    assert merge_layers([]) == {}


def test_merge_layers_returns_new_dict() -> None:
    layer = {"A": "1"}
    merged = merge_layers([layer])
    merged["A"] = "changed"
    assert layer == {"A": "1"}


def test_merge_layers_is_deterministic_in_order() -> None:
    layers = [{"A": "1"}, {"A": "2"}, {"A": "3"}]
    assert merge_layers(layers) == {"A": "3"}
    assert merge_layers(list(reversed(layers))) == {"A": "1"}


def test_resolve_layers_uses_merged_values() -> None:
    layers = [{"HOST": "base", "URL": "http://${HOST}"}, {"HOST": "override"}]
    assert resolve_layers("${URL}", layers) == "http://override"


def test_resolve_layers_default_when_no_layer_defines_key() -> None:
    assert resolve_layers("${X:-d}", [{}, {}]) == "d"


def test_resolve_layers_missing_key_raises() -> None:
    with pytest.raises(MissingKeyError):
        resolve_layers("${X}", [{"Y": "1"}])


# --- invalid input ---------------------------------------------------------


@pytest.mark.parametrize("bad", [None, 1, b"${A}", ["${A}"]])
def test_template_must_be_str(bad: object) -> None:
    with pytest.raises(TypeError):
        resolve_template(bad, {})  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, 1, "A=1", ["A"]])
def test_env_must_be_mapping(bad: object) -> None:
    with pytest.raises(TypeError):
        resolve_template("x", bad)  # type: ignore[arg-type]


def test_env_key_must_be_str() -> None:
    with pytest.raises(ValueError):
        resolve_template("x", {1: "a"})  # type: ignore[dict-item]


@pytest.mark.parametrize("bad_key", ["", "1A", "A-B", "A B", "a.b"])
def test_env_key_must_be_valid_name(bad_key: str) -> None:
    with pytest.raises(ValueError):
        resolve_template("x", {bad_key: "v"})


@pytest.mark.parametrize("bad_value", [None, 1, 1.5, ["x"]])
def test_env_value_must_be_str(bad_value: object) -> None:
    with pytest.raises(TypeError):
        resolve_template("x", {"A": bad_value})  # type: ignore[dict-item]


def test_report_validates_inputs_like_resolve() -> None:
    with pytest.raises(TypeError):
        resolve_with_report(None, {})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_with_report("x", None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        resolve_with_report("x", {"bad-key": "v"})


def test_merge_layers_rejects_non_sequence() -> None:
    with pytest.raises(TypeError):
        merge_layers({"A": "1"})  # type: ignore[arg-type]


def test_merge_layers_rejects_string_layers() -> None:
    with pytest.raises(TypeError):
        merge_layers("AB")  # type: ignore[arg-type]


def test_merge_layers_rejects_non_mapping_layer() -> None:
    with pytest.raises(TypeError):
        merge_layers([["A", "1"]])  # type: ignore[list-item]


def test_merge_layers_validates_each_layer() -> None:
    with pytest.raises(TypeError):
        merge_layers([{"A": "1"}, {"B": 2}])  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        merge_layers([{"bad key": "1"}])


def test_resolve_layers_rejects_non_str_template() -> None:
    with pytest.raises(TypeError):
        resolve_layers(None, [{}])  # type: ignore[arg-type]
