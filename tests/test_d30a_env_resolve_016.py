"""Unit tests for repo_ready.d30a_env_resolve_016."""

from __future__ import annotations

import pytest

from repo_ready.d30a_env_resolve_016 import (
    CycleError,
    EnvResolveError,
    MalformedTemplateError,
    MissingKeyError,
    Placeholder,
    resolve_layers,
    resolve_value,
)


# --- resolve_value: happy paths -------------------------------------------


def test_plain_text_is_returned_unchanged() -> None:
    assert resolve_value("hello world", {}) == "hello world"


def test_empty_template_returns_empty_string() -> None:
    assert resolve_value("", {"A": "x"}) == ""


def test_simple_placeholder_is_substituted() -> None:
    assert resolve_value("${A}", {"A": "1"}) == "1"


def test_multiple_placeholders_and_surrounding_text() -> None:
    env = {"HOST": "db", "PORT": "5432"}
    assert resolve_value("postgres://${HOST}:${PORT}/app", env) == "postgres://db:5432/app"


def test_set_value_wins_over_default() -> None:
    assert resolve_value("${A:-fallback}", {"A": "real"}) == "real"


def test_default_used_when_key_missing() -> None:
    assert resolve_value("${A:-fallback}", {}) == "fallback"


def test_default_used_when_value_is_empty() -> None:
    assert resolve_value("${A:-fallback}", {"A": ""}) == "fallback"


def test_empty_default_yields_empty_string() -> None:
    assert resolve_value("[${A:-}]", {}) == "[]"


def test_default_keeps_whitespace_and_dollar_signs() -> None:
    assert resolve_value("${A:- $5 spaced }", {}) == " $5 spaced "


def test_bare_dollar_is_literal() -> None:
    assert resolve_value("$A and $$", {}) == "$A and $$"


def test_value_referencing_another_key_is_expanded() -> None:
    assert resolve_value("${A}", {"A": "${B}/x", "B": "root"}) == "root/x"


def test_referencing_same_key_twice_is_not_a_cycle() -> None:
    assert resolve_value("${A}-${A}", {"A": "v"}) == "v-v"


def test_default_applies_when_referenced_value_resolves_to_empty() -> None:
    assert resolve_value("${A:-d}", {"A": "${B:-}"}) == "d"


def test_placeholder_dataclass_is_frozen_value_object() -> None:
    assert Placeholder("A") == Placeholder("A", None)
    assert Placeholder("A", "x") != Placeholder("A")
    with pytest.raises(AttributeError):
        Placeholder("A").name = "B"  # type: ignore[misc]


def test_long_value_boundary() -> None:
    big = "x" * 10_000
    assert resolve_value("${A}", {"A": big}) == big


# --- resolve_value: errors -------------------------------------------------


def test_missing_key_without_default_raises() -> None:
    with pytest.raises(MissingKeyError) as info:
        resolve_value("${A}", {})
    assert info.value.key == "A"
    assert "A" in str(info.value)


def test_missing_key_in_nested_reference_raises() -> None:
    with pytest.raises(MissingKeyError) as info:
        resolve_value("${A}", {"A": "${NOPE}"})
    assert info.value.key == "NOPE"


def test_self_reference_is_cycle() -> None:
    with pytest.raises(CycleError) as info:
        resolve_value("${A}", {"A": "${A}"})
    assert info.value.path == ("A", "A")


def test_two_key_cycle_reports_path() -> None:
    with pytest.raises(CycleError) as info:
        resolve_value("${A}", {"A": "${B}", "B": "${A}"})
    assert info.value.path == ("A", "B", "A")
    assert "A -> B -> A" in str(info.value)


def test_cycle_through_default_value_is_detected() -> None:
    with pytest.raises(CycleError):
        resolve_value("${A:-x}", {"A": "${A:-y}"})


@pytest.mark.parametrize(
    "template",
    [
        "${A",
        "${A:-x",
        "${}",
        "${1A}",
        "${A-x}",
        "${A:+x}",
        "${A:-${B}}",
        "${A B}",
        "${ A}",
        "${A:-a{b}",
        "tail ${",
    ],
)
def test_malformed_placeholders_raise(template: str) -> None:
    with pytest.raises(MalformedTemplateError) as info:
        resolve_value(template, {})
    assert info.value.template == template


def test_malformed_position_points_at_placeholder_start() -> None:
    with pytest.raises(MalformedTemplateError) as info:
        resolve_value("abc ${oops", {})
    assert info.value.position == 4


def test_template_must_be_str() -> None:
    with pytest.raises(TypeError):
        resolve_value(None, {})  # type: ignore[arg-type]


def test_env_must_be_mapping() -> None:
    with pytest.raises(TypeError):
        resolve_value("x", None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_value("x", ["A"])  # type: ignore[arg-type]


def test_env_value_must_be_str() -> None:
    with pytest.raises(TypeError):
        resolve_value("x", {"A": 1})  # type: ignore[dict-item]


@pytest.mark.parametrize("bad_key", ["", "1A", "A-B", "A B", 7])
def test_env_key_must_be_valid_name(bad_key: object) -> None:
    with pytest.raises(ValueError):
        resolve_value("x", {bad_key: "v"})  # type: ignore[dict-item]


def test_errors_share_base_class_and_are_value_errors() -> None:
    for exc in (MissingKeyError, CycleError, MalformedTemplateError):
        assert issubclass(exc, EnvResolveError)
        assert issubclass(exc, ValueError)


# --- resolve_layers --------------------------------------------------------


def test_empty_layers_return_empty_dict() -> None:
    assert resolve_layers([]) == {}


def test_layers_with_empty_mappings_return_empty_dict() -> None:
    assert resolve_layers([{}, {}]) == {}


def test_later_layers_override_earlier_ones() -> None:
    result = resolve_layers([{"A": "1", "B": "2"}, {"B": "3"}])
    assert result == {"A": "1", "B": "3"}


def test_layers_resolve_references_across_layers() -> None:
    result = resolve_layers([{"URL": "http://${HOST}:${PORT:-80}"}, {"HOST": "h"}])
    assert result == {"HOST": "h", "URL": "http://h:80"}


def test_result_keys_are_sorted_and_deterministic() -> None:
    result = resolve_layers([{"Z": "1", "A": "2"}, {"M": "3"}])
    assert list(result) == ["A", "M", "Z"]
    assert result == resolve_layers([{"M": "3"}, {"Z": "1", "A": "2"}])


def test_layers_accept_tuple_of_mappings() -> None:
    assert resolve_layers(({"A": "x"},)) == {"A": "x"}


def test_layers_shared_dependency_is_not_a_cycle() -> None:
    result = resolve_layers([{"A": "${C}", "B": "${C}", "C": "v"}])
    assert result == {"A": "v", "B": "v", "C": "v"}


def test_layers_missing_key_raises() -> None:
    with pytest.raises(MissingKeyError) as info:
        resolve_layers([{"A": "${B}"}])
    assert info.value.key == "B"


def test_layers_cycle_raises() -> None:
    with pytest.raises(CycleError):
        resolve_layers([{"A": "${B}"}, {"B": "${A}"}])


def test_layers_self_cycle_raises() -> None:
    with pytest.raises(CycleError) as info:
        resolve_layers([{"A": "${A}"}])
    assert info.value.path == ("A", "A")


def test_layers_malformed_value_raises() -> None:
    with pytest.raises(MalformedTemplateError):
        resolve_layers([{"A": "${broken"}])


def test_layers_default_for_empty_value() -> None:
    assert resolve_layers([{"A": ""}, {"B": "${A:-dflt}"}]) == {"A": "", "B": "dflt"}


def test_layers_must_be_sequence_not_str_or_mapping() -> None:
    with pytest.raises(TypeError):
        resolve_layers("abc")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_layers({"A": "x"})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_layers(None)  # type: ignore[arg-type]


def test_layers_item_must_be_mapping() -> None:
    with pytest.raises(TypeError):
        resolve_layers(["A=1"])  # type: ignore[list-item]


def test_layers_invalid_key_and_value_types() -> None:
    with pytest.raises(ValueError):
        resolve_layers([{"1BAD": "x"}])
    with pytest.raises(TypeError):
        resolve_layers([{"A": None}])  # type: ignore[dict-item]
