"""Unit tests for repo_ready.d29a_env_resolve_176."""

from __future__ import annotations

import pytest

from repo_ready.d29a_env_resolve_176 import (
    CycleError,
    EnvResolveError,
    MalformedTemplateError,
    MissingKeyError,
    Reference,
    find_references,
    parse_template,
    resolve_env,
    resolve_template,
)


# --- parse_template -------------------------------------------------------


def test_parse_plain_text_is_single_literal() -> None:
    assert parse_template("hello") == ("hello",)


def test_parse_empty_template_has_no_parts() -> None:
    assert parse_template("") == ()


def test_parse_bare_dollar_is_literal() -> None:
    assert parse_template("$HOME and $ 5") == ("$HOME and $ 5",)


def test_parse_reference_and_default() -> None:
    assert parse_template("a${X}b${Y:-z}") == (
        "a",
        Reference("X", None),
        "b",
        Reference("Y", "z"),
    )


def test_parse_empty_default_is_empty_string_not_none() -> None:
    assert parse_template("${X:-}") == (Reference("X", ""),)


def test_parse_default_may_contain_dollar_without_braces() -> None:
    assert parse_template("${X:-$Y}") == (Reference("X", "$Y"),)


@pytest.mark.parametrize(
    "template",
    [
        "${X",  # unterminated
        "${",  # unterminated, nothing after
        "${}",  # empty body
        "${1X}",  # name starts with digit
        "${A-b}",  # wrong default operator
        "${A:x}",  # wrong default operator
        "${A-x}",
        "${A.B}",  # illegal character in name
        "${A:-{x}",  # braces inside default
        "${ A }",  # whitespace is not allowed
    ],
)
def test_parse_malformed_references_raise(template: str) -> None:
    with pytest.raises(MalformedTemplateError):
        parse_template(template)


def test_parse_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        parse_template(None)  # type: ignore[arg-type]


def test_find_references_sorted_and_unique() -> None:
    assert find_references("${B} ${A:-x} ${B:-y} plain") == ("A", "B")


def test_find_references_none_for_literal() -> None:
    assert find_references("no refs") == ()


# --- resolve_template: happy paths ----------------------------------------


def test_literal_passthrough() -> None:
    assert resolve_template("plain text") == "plain text"


def test_empty_template_resolves_to_empty() -> None:
    assert resolve_template("") == ""


def test_environ_value_is_used() -> None:
    assert resolve_template("${A}", environ={"A": "1"}) == "1"


def test_default_used_when_unset() -> None:
    assert resolve_template("${A:-fallback}") == "fallback"


def test_default_used_when_environ_empty() -> None:
    assert resolve_template("${A:-fallback}", environ={"A": ""}) == "fallback"


def test_empty_default_resolves_to_empty() -> None:
    assert resolve_template("x${A:-}y") == "xy"


def test_environ_wins_over_default() -> None:
    assert resolve_template("${A:-d}", environ={"A": "v"}) == "v"


def test_template_layer_used_when_environ_missing() -> None:
    assert resolve_template("${A}", templates={"A": "from-template"}) == "from-template"


def test_environ_overrides_template_layer() -> None:
    result = resolve_template(
        "${A}", templates={"A": "t"}, environ={"A": "e"}
    )
    assert result == "e"


def test_template_chain_is_expanded_recursively() -> None:
    templates = {"A": "a-${B}", "B": "b-${C}", "C": "c"}
    assert resolve_template("${A}", templates=templates) == "a-b-c"


def test_nested_template_uses_environ_override() -> None:
    templates = {"A": "x${B}", "B": "inner"}
    assert resolve_template("${A}", templates=templates, environ={"B": "over"}) == "xover"


def test_empty_template_value_falls_back_to_default() -> None:
    assert resolve_template("${A:-d}", templates={"A": ""}) == "d"


def test_empty_template_value_without_default_is_empty() -> None:
    assert resolve_template("[${A}]", templates={"A": ""}) == "[]"


def test_default_of_nested_reference_is_literal() -> None:
    assert resolve_template("${A:-$B}", environ={"B": "x"}) == "$B"


def test_multiple_references_in_one_template() -> None:
    assert resolve_template("${H:-localhost}:${P:-80}", environ={"P": "8080"}) == (
        "localhost:8080"
    )


def test_resolve_template_accepts_empty_layers() -> None:
    assert resolve_template("${A:-z}", templates={}, environ={}) == "z"


# --- resolve_template: errors ---------------------------------------------


def test_missing_key_raises_with_key() -> None:
    with pytest.raises(MissingKeyError) as info:
        resolve_template("${NOPE}")
    assert info.value.key == "NOPE"
    assert info.value.chain == ()
    assert "NOPE" in str(info.value)


def test_missing_key_reports_template_chain() -> None:
    with pytest.raises(MissingKeyError) as info:
        resolve_template("${A}", templates={"A": "${B}"})
    assert info.value.key == "B"
    assert info.value.chain == ("A",)
    assert "A" in str(info.value)


def test_missing_key_with_empty_template_and_no_default() -> None:
    # An empty template value without a default is a real (empty) value,
    # so no error is raised.
    assert resolve_template("${A}", templates={"A": ""}) == ""


def test_self_cycle_raises() -> None:
    with pytest.raises(CycleError) as info:
        resolve_template("${A}", templates={"A": "${A}"})
    assert info.value.cycle == ("A", "A")


def test_two_name_cycle_raises_with_path() -> None:
    templates = {"A": "${B}", "B": "${A}"}
    with pytest.raises(CycleError) as info:
        resolve_template("${A}", templates=templates)
    assert info.value.cycle == ("A", "B", "A")
    assert "A -> B -> A" in str(info.value)


def test_cycle_not_reached_is_not_reported_for_other_template() -> None:
    templates = {"A": "${B}", "B": "${A}", "C": "ok"}
    assert resolve_template("${C}", templates=templates) == "ok"


def test_cycle_broken_by_environ_is_not_an_error() -> None:
    templates = {"A": "${B}", "B": "${A}"}
    assert resolve_template("${A}", templates=templates, environ={"A": "v"}) == "v"


def test_cycle_with_default_still_raises() -> None:
    with pytest.raises(CycleError):
        resolve_template("${A:-d}", templates={"A": "${A:-d}"})


def test_malformed_template_error_from_resolve() -> None:
    with pytest.raises(MalformedTemplateError):
        resolve_template("${A")


def test_resolve_template_rejects_non_str_template() -> None:
    with pytest.raises(TypeError):
        resolve_template(123)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [["A"], "A=1", 5])
def test_resolve_template_rejects_non_mapping_environ(bad: object) -> None:
    with pytest.raises(TypeError):
        resolve_template("x", environ=bad)  # type: ignore[arg-type]


def test_resolve_template_rejects_non_mapping_templates() -> None:
    with pytest.raises(TypeError):
        resolve_template("x", templates=["A"])  # type: ignore[arg-type]


def test_resolve_template_rejects_non_str_layer_key() -> None:
    with pytest.raises(TypeError):
        resolve_template("x", environ={1: "a"})  # type: ignore[dict-item]


def test_resolve_template_rejects_non_str_layer_value() -> None:
    with pytest.raises(TypeError):
        resolve_template("x", templates={"A": 1})  # type: ignore[dict-item]


@pytest.mark.parametrize("bad_name", ["1A", "a-b", "", "A B", "A.B"])
def test_resolve_template_rejects_invalid_layer_name(bad_name: str) -> None:
    with pytest.raises(ValueError):
        resolve_template("x", environ={bad_name: "v"})


# --- resolve_env ----------------------------------------------------------


def test_resolve_env_empty_and_none_return_empty_dict() -> None:
    assert resolve_env({}) == {}
    assert resolve_env(None) == {}


def test_resolve_env_returns_sorted_keys() -> None:
    result = resolve_env({"Z": "1", "A": "2", "M": "3"})
    assert list(result) == ["A", "M", "Z"]
    assert result == {"A": "2", "M": "3", "Z": "1"}


def test_resolve_env_is_independent_of_insertion_order() -> None:
    first = resolve_env({"A": "${B}", "B": "b", "C": "c-${A}"})
    second = resolve_env({"C": "c-${A}", "B": "b", "A": "${B}"})
    assert first == second
    assert list(first) == list(second) == ["A", "B", "C"]


def test_resolve_env_expands_references_between_keys() -> None:
    result = resolve_env({"URL": "http://${HOST:-localhost}:${PORT:-80}", "HOST": "h"})
    assert result == {"HOST": "h", "URL": "http://h:80"}


def test_resolve_env_environ_overrides_template_key() -> None:
    result = resolve_env({"A": "template"}, environ={"A": "env"})
    assert result == {"A": "env"}


def test_resolve_env_empty_template_value_kept_as_empty() -> None:
    assert resolve_env({"A": ""}) == {"A": ""}


def test_resolve_env_environ_only_keys_not_included() -> None:
    assert resolve_env({"A": "1"}, environ={"B": "2"}) == {"A": "1"}


def test_resolve_env_reports_missing_key() -> None:
    with pytest.raises(MissingKeyError) as info:
        resolve_env({"A": "${NOPE}"})
    assert info.value.key == "NOPE"
    assert info.value.chain == ("A",)


def test_resolve_env_detects_self_cycle() -> None:
    with pytest.raises(CycleError) as info:
        resolve_env({"A": "${A}"})
    assert info.value.cycle == ("A", "A")


def test_resolve_env_detects_two_name_cycle() -> None:
    with pytest.raises(CycleError) as info:
        resolve_env({"A": "${B}", "B": "${A}"})
    assert info.value.cycle == ("A", "B", "A")


def test_resolve_env_rejects_non_mapping() -> None:
    with pytest.raises(TypeError):
        resolve_env(["A"])  # type: ignore[arg-type]


def test_resolve_env_rejects_non_str_value() -> None:
    with pytest.raises(TypeError):
        resolve_env({"A": None})  # type: ignore[dict-item]


def test_resolve_env_rejects_invalid_key_name() -> None:
    with pytest.raises(ValueError):
        resolve_env({"bad-name": "x"})


def test_resolve_env_rejects_non_str_key() -> None:
    with pytest.raises(TypeError):
        resolve_env({1: "x"})  # type: ignore[dict-item]


def test_resolve_env_rejects_malformed_value() -> None:
    with pytest.raises(MalformedTemplateError):
        resolve_env({"A": "${oops"})


# --- error hierarchy and dataclass ----------------------------------------


@pytest.mark.parametrize(
    "error_type",
    [MalformedTemplateError, MissingKeyError, CycleError],
)
def test_errors_share_common_base(error_type: type[Exception]) -> None:
    assert issubclass(error_type, EnvResolveError)
    assert issubclass(error_type, ValueError)


def test_reference_is_frozen() -> None:
    ref = Reference("A", "d")
    with pytest.raises(AttributeError):
        ref.name = "B"  # type: ignore[misc]


def test_reference_default_defaults_to_none() -> None:
    assert Reference("A") == Reference("A", None)
