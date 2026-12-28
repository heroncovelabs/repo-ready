"""Unit tests for repo_ready.d28f_env_resolve_226."""

from __future__ import annotations

import pytest

from repo_ready.d28f_env_resolve_226 import (
    MAX_DEPTH,
    CycleError,
    EnvResolveError,
    MissingKeyError,
    Reference,
    TemplateSyntaxError,
    parse_template,
    referenced_names,
    resolve_env,
)


# --- happy paths -----------------------------------------------------------


def test_plain_text_is_returned_unchanged() -> None:
    assert resolve_env("hello world", {}) == "hello world"


def test_empty_template_resolves_to_empty_string() -> None:
    assert resolve_env("", {}) == ""


def test_required_reference_is_substituted() -> None:
    assert resolve_env("db=${HOST}", {"HOST": "localhost"}) == "db=localhost"


def test_default_used_when_key_absent() -> None:
    assert resolve_env("${PORT:-8080}", {}) == "8080"


def test_default_ignored_when_key_present() -> None:
    assert resolve_env("${PORT:-8080}", {"PORT": "9000"}) == "9000"


def test_default_used_when_value_is_empty() -> None:
    assert resolve_env("${PORT:-8080}", {"PORT": ""}) == "8080"


def test_empty_default_resolves_to_empty_string() -> None:
    assert resolve_env("[${X:-}]", {}) == "[]"


def test_required_reference_with_empty_value_is_empty() -> None:
    assert resolve_env("[${X}]", {"X": ""}) == "[]"


def test_multiple_references_in_order() -> None:
    env = {"A": "1", "B": "2"}
    assert resolve_env("${A}-${B}-${C:-3}", env) == "1-2-3"


def test_same_reference_repeated() -> None:
    assert resolve_env("${A}${A}", {"A": "x"}) == "xx"


def test_layered_value_is_resolved_recursively() -> None:
    env = {"A": "${B}/x", "B": "root"}
    assert resolve_env("${A}", env) == "root/x"


def test_layered_default_chain() -> None:
    env = {"URL": "http://${HOST:-${FALLBACK:-localhost}}:${PORT:-80}"}
    assert resolve_env("${URL}", env) == "http://localhost:80"


def test_default_can_reference_a_set_key() -> None:
    assert resolve_env("${X:-${Y}}", {"Y": "yes"}) == "yes"


def test_default_with_colon_and_dollar_text() -> None:
    assert resolve_env("${X:-a:b$c}", {}) == "a:b$c"


def test_literal_dollar_forms_are_preserved() -> None:
    assert resolve_env("$HOME $$ $ {X}", {"HOME": "/h"}) == "$HOME $$ $ {X}"


def test_closing_brace_outside_reference_is_literal() -> None:
    assert resolve_env("a}b", {}) == "a}b"


def test_unicode_text_and_values() -> None:
    assert resolve_env("${NAME:-héllo}-${NAME}", {"NAME": "ø"}) == "ø-ø"


def test_resolution_is_deterministic() -> None:
    env = {"A": "${B}", "B": "${C:-z}"}
    results = {resolve_env("${A}", env) for _ in range(5)}
    assert results == {"z"}


def test_mapping_other_than_dict_is_accepted() -> None:
    from types import MappingProxyType

    assert resolve_env("${A}", MappingProxyType({"A": "v"})) == "v"


def test_extra_env_keys_are_ignored() -> None:
    assert resolve_env("${A}", {"A": "1", "UNUSED": "2"}) == "1"


# --- parsing ---------------------------------------------------------------


def test_parse_splits_literals_and_references() -> None:
    segments = parse_template("a${B}c${D:-e}")
    assert segments == (
        "a",
        Reference("B"),
        "c",
        Reference("D", ("e",)),
    )


def test_parse_empty_template_has_no_segments() -> None:
    assert parse_template("") == ()


def test_parse_empty_default_is_empty_tuple() -> None:
    assert parse_template("${X:-}") == (Reference("X", ()),)


def test_referenced_names_sorted_unique_including_defaults() -> None:
    template = "${Z}${A:-${M}}${A}"
    assert referenced_names(template) == ("A", "M", "Z")


def test_referenced_names_empty_for_plain_text() -> None:
    assert referenced_names("no refs") == ()


def test_reference_is_frozen() -> None:
    ref = Reference("A")
    with pytest.raises(AttributeError):
        ref.name = "B"  # type: ignore[misc]


# --- error paths: type validation -----------------------------------------


@pytest.mark.parametrize("bad", [None, 1, b"${A}", ["${A}"]])
def test_non_str_template_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        resolve_env(bad, {})  # type: ignore[arg-type]


def test_parse_non_str_template_raises_type_error() -> None:
    with pytest.raises(TypeError):
        parse_template(None)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, ["A"], "A=1"])
def test_non_mapping_env_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        resolve_env("x", bad)  # type: ignore[arg-type]


def test_non_str_env_key_raises_type_error() -> None:
    with pytest.raises(TypeError):
        resolve_env("x", {1: "v"})  # type: ignore[dict-item]


@pytest.mark.parametrize("bad", [None, 1, b"v", ["v"]])
def test_non_str_env_value_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        resolve_env("x", {"A": bad})  # type: ignore[dict-item]


# --- error paths: malformed templates --------------------------------------


@pytest.mark.parametrize(
    "template",
    ["${A", "${", "x ${A:-b", "${A:-${B}", "${"],
)
def test_unclosed_reference_raises_syntax_error(template: str) -> None:
    with pytest.raises(TemplateSyntaxError, match="unclosed"):
        resolve_env(template, {})


@pytest.mark.parametrize("template", ["${}", "${1A}", "${-A}", "${ A}"])
def test_invalid_name_raises_syntax_error(template: str) -> None:
    with pytest.raises(TemplateSyntaxError, match="invalid variable name"):
        resolve_env(template, {})


@pytest.mark.parametrize("template", ["${A-b}", "${A:+b}", "${A:b}", "${A?x}", "${A B}"])
def test_unsupported_operator_raises_syntax_error(template: str) -> None:
    with pytest.raises(TemplateSyntaxError, match="unsupported operator"):
        resolve_env(template, {})


def test_syntax_error_is_value_error_and_env_resolve_error() -> None:
    with pytest.raises(ValueError):
        resolve_env("${", {})
    with pytest.raises(EnvResolveError):
        resolve_env("${", {})


# --- error paths: missing keys ----------------------------------------------


def test_missing_required_key_raises_with_key_and_chain() -> None:
    with pytest.raises(MissingKeyError) as info:
        resolve_env("${NOPE}", {})
    assert info.value.key == "NOPE"
    assert info.value.chain == ("NOPE",)
    assert "NOPE" in str(info.value)


def test_missing_key_reports_reference_path() -> None:
    env = {"A": "${B}", "B": "${C}"}
    with pytest.raises(MissingKeyError) as info:
        resolve_env("${A}", env)
    assert info.value.key == "C"
    assert info.value.chain == ("A", "B", "C")
    assert "A -> B -> C" in str(info.value)


def test_missing_key_inside_default_is_reported() -> None:
    with pytest.raises(MissingKeyError) as info:
        resolve_env("${X:-${Y}}", {})
    assert info.value.key == "Y"


def test_missing_key_is_lookup_error() -> None:
    with pytest.raises(LookupError):
        resolve_env("${A}", {})


def test_missing_key_is_env_resolve_error() -> None:
    with pytest.raises(EnvResolveError):
        resolve_env("${A}", {})


# --- error paths: cycles ----------------------------------------------------


def test_self_reference_is_cycle() -> None:
    with pytest.raises(CycleError) as info:
        resolve_env("${A}", {"A": "${A}"})
    assert info.value.cycle == ("A", "A")


def test_two_key_cycle_reports_chain() -> None:
    env = {"A": "${B}", "B": "${A}"}
    with pytest.raises(CycleError) as info:
        resolve_env("${A}", env)
    assert info.value.cycle == ("A", "B", "A")
    assert "A -> B -> A" in str(info.value)


def test_cycle_not_at_root_reports_only_cycle_part() -> None:
    env = {"ROOT": "${B}", "B": "${C}", "C": "${B}"}
    with pytest.raises(CycleError) as info:
        resolve_env("${ROOT}", env)
    assert info.value.cycle == ("B", "C", "B")


def test_self_reference_in_default_is_cycle() -> None:
    with pytest.raises(CycleError):
        resolve_env("${A:-${A}}", {})


def test_cycle_is_env_resolve_error() -> None:
    with pytest.raises(EnvResolveError):
        resolve_env("${A}", {"A": "${A}"})


def test_repeated_non_cyclic_reference_is_allowed() -> None:
    env = {"A": "${B}${B}", "B": "x"}
    assert resolve_env("${A}", env) == "xx"


# --- boundary values --------------------------------------------------------


def test_chain_at_max_depth_resolves() -> None:
    env = {f"K{i}": f"${{K{i + 1}}}" for i in range(MAX_DEPTH - 2)}
    env[f"K{MAX_DEPTH - 2}"] = "end"
    assert resolve_env("${K0}", env) == "end"


def test_chain_beyond_max_depth_raises() -> None:
    env = {f"K{i}": f"${{K{i + 1}}}" for i in range(MAX_DEPTH + 5)}
    env[f"K{MAX_DEPTH + 5}"] = "end"
    with pytest.raises(EnvResolveError, match="deeper than"):
        resolve_env("${K0}", env)


def test_long_plain_template() -> None:
    text = "x" * 100_000
    assert resolve_env(text, {}) == text
