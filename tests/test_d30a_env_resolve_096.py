"""Unit tests for repo_ready.d30a_env_resolve_096."""

from __future__ import annotations

import pytest

from repo_ready.d30a_env_resolve_096 import (
    MAX_NESTING_DEPTH,
    EnvCycleError,
    EnvMissingError,
    EnvResolveError,
    EnvTemplateError,
    list_references,
    resolve_env,
)


# ---------------------------------------------------------------- happy paths

def test_literal_values_pass_through() -> None:
    assert resolve_env([{"A": "plain", "B": ""}]) == {"A": "plain", "B": ""}


def test_plain_reference_is_expanded() -> None:
    assert resolve_env([{"HOST": "example", "URL": "https://${HOST}/x"}]) == {
        "HOST": "example",
        "URL": "https://example/x",
    }


def test_default_used_when_undefined() -> None:
    assert resolve_env([{"PORT": "${PORT_NUM:-8080}"}]) == {"PORT": "8080"}


def test_default_ignored_when_defined() -> None:
    assert resolve_env([{"PORT_NUM": "9000", "PORT": "${PORT_NUM:-8080}"}])["PORT"] == "9000"


def test_empty_default_is_allowed() -> None:
    assert resolve_env([{"X": "[${MISSING:-}]"}]) == {"X": "[]"}


def test_nested_default_is_expanded() -> None:
    result = resolve_env([{"BASE": "b", "X": "${OUTER:-${BASE}-${INNER:-z}}"}])
    assert result["X"] == "b-z"


def test_default_text_may_contain_braces() -> None:
    assert resolve_env([{"X": "${Y:-a}b}"}]) == {"X": "ab}"}


def test_earliest_layer_wins() -> None:
    result = resolve_env([{"A": "high"}, {"A": "low", "B": "${A}"}])
    assert result == {"A": "high", "B": "high"}


def test_layer_template_resolved_against_merged_namespace() -> None:
    result = resolve_env([{"X": "${Y}"}, {"Y": "from-lower"}])
    assert result == {"X": "from-lower", "Y": "from-lower"}


def test_environ_fallback_used_for_undefined_name() -> None:
    assert resolve_env([{"X": "${HOME_DIR}"}], environ={"HOME_DIR": "/srv"}) == {"X": "/srv"}


def test_layer_definition_beats_environ() -> None:
    assert resolve_env([{"A": "layer"}], environ={"A": "env"}) == {"A": "layer"}


def test_environ_value_is_not_expanded() -> None:
    assert resolve_env([{"X": "${Y}"}], environ={"Y": "${Z}"}) == {"X": "${Z}"}


def test_environ_beats_default() -> None:
    assert resolve_env([{"X": "${Y:-d}"}], environ={"Y": "e"}) == {"X": "e"}


def test_dollar_without_brace_is_literal() -> None:
    assert resolve_env([{"X": "$HOME and $$ and $"}]) == {"X": "$HOME and $$ and $"}


def test_stray_closing_brace_is_literal() -> None:
    assert resolve_env([{"X": "a}b"}]) == {"X": "a}b"}


def test_repeated_reference_resolved_consistently() -> None:
    result = resolve_env([{"A": "${B:-x}", "C": "${A}${A}"}])
    assert result["C"] == "xx"


def test_long_diamond_chain_resolves() -> None:
    layer = {f"V{i}": f"${{V{i + 1}}}${{V{i + 1}}}" for i in range(20)}
    layer["V20"] = "end"
    result = resolve_env([layer])
    assert result["V0"] == "end" * (2**20)


# ------------------------------------------------------------ empty / boundary

def test_no_layers_returns_empty_dict() -> None:
    assert resolve_env([]) == {}


def test_empty_layers_tuple_returns_empty_dict() -> None:
    assert resolve_env(()) == {}


def test_empty_layer_mapping_contributes_nothing() -> None:
    assert resolve_env([{}, {"A": "1"}]) == {"A": "1"}


def test_environ_empty_mapping_is_allowed() -> None:
    assert resolve_env([{"A": "1"}], environ={}) == {"A": "1"}


def test_environ_none_means_no_fallback() -> None:
    with pytest.raises(EnvMissingError):
        resolve_env([{"X": "${Y}"}], environ=None)


def test_single_char_names_are_valid() -> None:
    assert resolve_env([{"a": "${_}", "_": "u"}]) == {"a": "u", "_": "u"}


def test_output_keys_are_sorted() -> None:
    result = resolve_env([{"zeta": "1", "alpha": "2", "Mid": "3"}])
    assert list(result) == ["Mid", "alpha", "zeta"]


def test_output_is_deterministic_across_layer_order_of_keys() -> None:
    first = resolve_env([{"B": "2", "A": "1"}])
    second = resolve_env([{"A": "1", "B": "2"}])
    assert first == second
    assert list(first) == list(second) == ["A", "B"]


def test_nesting_at_limit_is_accepted() -> None:
    depth = MAX_NESTING_DEPTH - 1
    template = "x"
    for i in range(depth):
        template = "${N%d:-" % i + template + "}"
    assert resolve_env([{"A": template}]) == {"A": "x"}


def test_nesting_beyond_limit_is_rejected() -> None:
    template = "x"
    for i in range(MAX_NESTING_DEPTH + 5):
        template = "${N%d:-" % i + template + "}"
    with pytest.raises(EnvTemplateError):
        resolve_env([{"A": template}])


# ------------------------------------------------------------ cycle detection

def test_direct_self_reference_is_cycle() -> None:
    with pytest.raises(EnvCycleError) as info:
        resolve_env([{"A": "${A}"}])
    assert info.value.path == ("A", "A")


def test_two_node_cycle_reports_path() -> None:
    with pytest.raises(EnvCycleError) as info:
        resolve_env([{"A": "${B}", "B": "${A}"}])
    assert info.value.path == ("A", "B", "A")


def test_cycle_path_excludes_prefix_before_cycle() -> None:
    with pytest.raises(EnvCycleError) as info:
        resolve_env([{"TOP": "${A}", "A": "${B}", "B": "${C}", "C": "${B}"}])
    assert info.value.path == ("B", "C", "B")


def test_cycle_through_default_is_detected() -> None:
    with pytest.raises(EnvCycleError) as info:
        resolve_env([{"A": "${B:-${A}}"}])
    assert info.value.path == ("A", "B", "A")


def test_self_reference_in_default_of_undefined_name_is_cycle() -> None:
    with pytest.raises(EnvCycleError):
        resolve_env([{"X": "${Q:-${Q}}"}])


def test_cycle_error_is_resolve_error() -> None:
    with pytest.raises(EnvResolveError):
        resolve_env([{"A": "${A}"}])


def test_cycle_in_unused_key_still_detected() -> None:
    with pytest.raises(EnvCycleError):
        resolve_env([{"OK": "fine", "BAD1": "${BAD2}", "BAD2": "${BAD1}"}])


# ----------------------------------------------------- missing-key diagnostics

def test_missing_reference_raises_with_name() -> None:
    with pytest.raises(EnvMissingError) as info:
        resolve_env([{"X": "${NOPE}"}])
    assert info.value.name == "NOPE"
    assert info.value.path == ("X",)


def test_missing_reference_path_is_chain() -> None:
    with pytest.raises(EnvMissingError) as info:
        resolve_env([{"A": "${B}", "B": "x${C}"}])
    assert info.value.name == "C"
    assert info.value.path == ("A", "B")


def test_missing_message_names_variable_and_chain() -> None:
    with pytest.raises(EnvMissingError) as info:
        resolve_env([{"A": "${B}", "B": "${C}"}])
    message = str(info.value)
    assert "'C'" in message
    assert "A -> B" in message


def test_missing_inside_default_is_still_reported() -> None:
    with pytest.raises(EnvMissingError) as info:
        resolve_env([{"X": "${Y:-${Z}}"}])
    assert info.value.name == "Z"


def test_missing_error_is_resolve_error() -> None:
    with pytest.raises(EnvResolveError):
        resolve_env([{"X": "${NOPE}"}])


# ------------------------------------------------------- malformed templates

@pytest.mark.parametrize(
    "template",
    [
        "${",
        "${A",
        "${A:-",
        "${A:-x",
        "${1BAD}",
        "${}",
        "${A-x}",
        "${A:x}",
        "${A:-${B}",
        "${ A }",
        "${A.B}",
    ],
)
def test_malformed_template_rejected(template: str) -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{"X": template}])


def test_malformed_template_error_is_resolve_error() -> None:
    with pytest.raises(EnvResolveError):
        resolve_env([{"X": "${"}])


# ------------------------------------------------------------ invalid inputs

def test_layers_must_be_sequence_not_mapping() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env({"A": "1"})  # type: ignore[arg-type]


def test_layers_must_not_be_string() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env("A=1")  # type: ignore[arg-type]


def test_layers_must_not_be_bytes() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env(b"abc")  # type: ignore[arg-type]


def test_layers_none_rejected() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env(None)  # type: ignore[arg-type]


def test_layers_int_rejected() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env(3)  # type: ignore[arg-type]


def test_layer_element_must_be_mapping() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([["A", "1"]])  # type: ignore[list-item]


def test_layer_element_none_rejected() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([None])  # type: ignore[list-item]


def test_layer_key_must_be_str() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{1: "x"}])  # type: ignore[dict-item]


def test_layer_key_must_be_valid_name() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{"BAD-NAME": "x"}])


def test_layer_key_empty_string_rejected() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{"": "x"}])


def test_layer_key_tuple_rejected_without_hashing_error() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{("A",): "x"}])  # type: ignore[dict-item]


def test_layer_value_must_be_str() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{"A": 1}])  # type: ignore[dict-item]


def test_layer_value_list_rejected() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{"A": ["x"]}])  # type: ignore[dict-item]


def test_layer_value_none_rejected() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{"A": None}])  # type: ignore[dict-item]


def test_layer_value_bool_rejected() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{"A": False}])  # type: ignore[dict-item]


def test_environ_must_be_mapping_or_none() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{}], environ=["A=1"])  # type: ignore[arg-type]


def test_environ_value_must_be_str() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{}], environ={"A": 1})  # type: ignore[dict-item]


def test_environ_key_must_be_valid_name() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{}], environ={"1A": "x"})


def test_environ_empty_string_is_not_none() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{}], environ="")  # type: ignore[arg-type]


def test_invalid_record_rejected_even_if_unused() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{"OK": "1"}, {"BAD-KEY": "x"}])


def test_invalid_value_rejected_even_if_shadowed() -> None:
    with pytest.raises(EnvTemplateError):
        resolve_env([{"A": "1"}, {"A": 5}])  # type: ignore[dict-item]


# ------------------------------------------------------------ list_references

def test_list_references_empty_template() -> None:
    assert list_references("") == ()


def test_list_references_literal_only() -> None:
    assert list_references("no refs $here") == ()


def test_list_references_sorted_unique() -> None:
    assert list_references("${B}${A}${B}") == ("A", "B")


def test_list_references_includes_default_names() -> None:
    assert list_references("${A:-${B}-${C}}") == ("A", "B", "C")


def test_list_references_rejects_non_str() -> None:
    with pytest.raises(EnvTemplateError):
        list_references(None)  # type: ignore[arg-type]


def test_list_references_rejects_malformed() -> None:
    with pytest.raises(EnvTemplateError):
        list_references("${A")


def test_list_references_rejects_bytes() -> None:
    with pytest.raises(EnvTemplateError):
        list_references(b"${A}")  # type: ignore[arg-type]
