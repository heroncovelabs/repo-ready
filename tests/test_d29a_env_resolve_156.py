import pytest

from repo_ready.d29a_env_resolve_156 import (
    EnvCycleError,
    EnvMalformedError,
    EnvMissingKeyError,
    EnvResolveError,
    resolve_env,
    resolve_template,
)


# --- happy paths -----------------------------------------------------------

def test_plain_reference_is_expanded():
    assert resolve_template("host=${HOST}", [{"HOST": "db"}]) == "host=db"


def test_default_used_when_unset():
    assert resolve_template("${PORT:-8080}", [{}]) == "8080"


def test_default_used_when_empty():
    assert resolve_template("${PORT:-8080}", [{"PORT": ""}]) == "8080"


def test_defined_value_wins_over_default():
    assert resolve_template("${PORT:-8080}", [{"PORT": "9000"}]) == "9000"


def test_empty_default_is_allowed():
    assert resolve_template("[${X:-}]", [{}]) == "[]"


def test_plain_reference_to_empty_value_is_empty():
    assert resolve_template("[${X}]", [{"X": ""}]) == "[]"


def test_later_layer_overrides_earlier():
    layers = [{"MODE": "dev"}, {"MODE": "prod"}]
    assert resolve_template("${MODE}", layers) == "prod"


def test_empty_later_layer_value_overrides_earlier_for_plain_reference():
    layers = [{"MODE": "dev"}, {"MODE": ""}]
    assert resolve_template("[${MODE}]", layers) == "[]"


def test_empty_later_layer_value_falls_back_to_default():
    layers = [{"MODE": "dev"}, {"MODE": ""}]
    assert resolve_template("${MODE:-prod}", layers) == "prod"


def test_recursive_expansion_across_layers():
    layers = [{"URL": "postgres://${HOST}:${PORT:-5432}"}, {"HOST": "db"}]
    assert resolve_template("${URL}", layers) == "postgres://db:5432"


def test_multiple_references_and_literal_text():
    layers = [{"A": "1", "B": "2"}]
    assert resolve_template("${A}-${B}-${C:-3}!", layers) == "1-2-3!"


def test_adjacent_references_are_concatenated():
    assert resolve_template("${A}${B}", [{"A": "x", "B": "y"}]) == "xy"


def test_default_may_contain_dollar_and_punctuation():
    assert resolve_template("${A:-$5.00 (usd)}", [{}]) == "$5.00 (usd)"


def test_literal_dollar_signs_are_preserved():
    assert resolve_template("$HOME $ a$", []) == "$HOME $ a$"


def test_value_containing_dollar_is_not_reexpanded():
    assert resolve_template("${A}", [{"A": "$B"}]) == "$B"


def test_diamond_reference_is_not_a_cycle():
    layers = [{"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "x"}]
    assert resolve_template("${A}", layers) == "xx"


def test_cache_does_not_break_repeated_references():
    layers = [{"A": "${B}-${B}", "B": "x"}]
    assert resolve_env(layers) == {"A": "x-x", "B": "x"}


def test_resolve_env_returns_sorted_keys():
    result = resolve_env([{"ZED": "1", "ALPHA": "2", "MID": "${ALPHA}"}])
    assert list(result) == ["ALPHA", "MID", "ZED"]
    assert result == {"ALPHA": "2", "MID": "2", "ZED": "1"}


def test_resolve_env_merges_layers_in_order():
    result = resolve_env([{"A": "1", "B": "old"}, {"B": "new"}])
    assert result == {"A": "1", "B": "new"}


def test_resolve_env_does_not_mutate_inputs():
    layer = {"A": "${B:-x}", "B": ""}
    resolve_env([layer])
    assert layer == {"A": "${B:-x}", "B": ""}


def test_resolve_env_accepts_any_mapping_type():
    from types import MappingProxyType

    assert resolve_env([MappingProxyType({"A": "1"})]) == {"A": "1"}


def test_resolve_env_accepts_tuple_of_layers():
    assert resolve_env(({"A": "1"}, {"B": "${A}"})) == {"A": "1", "B": "1"}


# --- empty and boundary inputs ---------------------------------------------

def test_empty_template_resolves_to_empty_string():
    assert resolve_template("", [{"A": "1"}]) == ""


def test_no_layers_with_literal_template():
    assert resolve_template("plain", []) == "plain"


def test_no_layers_resolve_env_is_empty_dict():
    assert resolve_env([]) == {}


def test_empty_layers_resolve_env_is_empty_dict():
    assert resolve_env([{}, {}]) == {}


def test_empty_default_with_no_layers():
    assert resolve_template("${A:-}", []) == ""


def test_single_character_names_are_valid():
    assert resolve_template("${_}${a}", [{"_": "u", "a": "v"}]) == "uv"


def test_long_chain_of_references_resolves():
    layers = [{f"K{i}": f"${{K{i + 1}}}" for i in range(200)} | {"K200": "end"}]
    assert resolve_template("${K0}", layers) == "end"


# --- missing keys ----------------------------------------------------------

def test_missing_key_raises_with_name():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_template("${NOPE}", [{}])
    assert info.value.missing == ("NOPE",)
    assert "NOPE" in str(info.value)


def test_missing_keys_are_sorted_and_unique():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_template("${Z} ${A} ${Z} ${M:-ok}", [{}])
    assert info.value.missing == ("A", "Z")


def test_missing_key_inside_nested_value_is_reported():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_env([{"URL": "db://${HOST}", "HOST": "${DOMAIN}"}])
    assert info.value.missing == ("DOMAIN",)


def test_resolve_env_reports_all_missing_keys_together():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_env([{"B": "${Y}", "A": "${X}"}])
    assert info.value.missing == ("X", "Y")


def test_default_satisfies_otherwise_missing_key():
    assert resolve_env([{"A": "${B:-fallback}"}]) == {"A": "fallback"}


# --- cycles ----------------------------------------------------------------

def test_self_reference_is_a_cycle():
    with pytest.raises(EnvCycleError) as info:
        resolve_template("${A}", [{"A": "${A}"}])
    assert info.value.cycle == ("A", "A")


def test_two_step_cycle_reports_path():
    with pytest.raises(EnvCycleError) as info:
        resolve_env([{"A": "${B}", "B": "${A}"}])
    assert info.value.cycle == ("A", "B", "A")
    assert "A -> B -> A" in str(info.value)


def test_cycle_path_excludes_unrelated_prefix():
    layers = [{"X": "${A}", "A": "${B}", "B": "${C}", "C": "${B}"}]
    with pytest.raises(EnvCycleError) as info:
        resolve_template("${X}", layers)
    assert info.value.cycle == ("B", "C", "B")


def test_cycle_through_template_reference_to_layered_key():
    layers = [{"A": "${B}"}, {"B": "${A}"}]
    with pytest.raises(EnvCycleError):
        resolve_template("${A}", layers)


def test_empty_key_with_default_does_not_trigger_cycle():
    assert resolve_template("${A:-b}", [{"A": ""}]) == "b"


# --- malformed templates ---------------------------------------------------

@pytest.mark.parametrize(
    "template",
    [
        "${",
        "${A",
        "${}",
        "${1A}",
        "${A-b}",
        "${A:b}",
        "${A:-x",
        "${ A }",
        "${A.B}",
        "${A:-${B}}",
        "${A:-x${B}}",
    ],
)
def test_malformed_templates_raise(template):
    with pytest.raises(EnvMalformedError):
        resolve_template(template, [{"A": "1", "B": "2"}])


def test_malformed_template_error_is_env_resolve_error():
    with pytest.raises(EnvResolveError):
        resolve_env([{"A": "${"}])


def test_malformed_reference_in_value_is_raised_by_resolve_env():
    with pytest.raises(EnvMalformedError):
        resolve_env([{"A": "${B:-"}])


# --- invalid layers and keys -----------------------------------------------

@pytest.mark.parametrize("key", ["", "1A", "a-b", "a b", "A.B", "${A}"])
def test_invalid_layer_key_names_raise(key):
    with pytest.raises(EnvMalformedError):
        resolve_env([{key: "x"}])


def test_non_string_layer_key_raises_type_error():
    with pytest.raises(TypeError):
        resolve_env([{1: "x"}])  # type: ignore[dict-item]


@pytest.mark.parametrize("value", [None, 1, b"x", ["x"]])
def test_non_string_layer_value_raises_type_error(value):
    with pytest.raises(TypeError):
        resolve_env([{"A": value}])  # type: ignore[dict-item]


def test_layer_that_is_not_a_mapping_raises_type_error():
    with pytest.raises(TypeError):
        resolve_env([{"A": "1"}, ["A", "1"]])  # type: ignore[list-item]


def test_layers_as_string_raises_type_error():
    with pytest.raises(TypeError):
        resolve_env("A=1")  # type: ignore[arg-type]


def test_layers_as_none_raises_type_error():
    with pytest.raises(TypeError):
        resolve_template("x", None)  # type: ignore[arg-type]


def test_layers_as_mapping_instead_of_sequence_raises_type_error():
    with pytest.raises(TypeError):
        resolve_env({"A": "1"})  # type: ignore[arg-type]


@pytest.mark.parametrize("template", [None, 1, b"${A}", ["${A}"]])
def test_non_string_template_raises_type_error(template):
    with pytest.raises(TypeError):
        resolve_template(template, [{"A": "1"}])  # type: ignore[arg-type]


# --- error hierarchy -------------------------------------------------------

def test_error_hierarchy_is_value_error():
    assert issubclass(EnvResolveError, ValueError)
    assert issubclass(EnvMalformedError, EnvResolveError)
    assert issubclass(EnvCycleError, EnvResolveError)
    assert issubclass(EnvMissingKeyError, EnvResolveError)


def test_error_messages_never_contain_values():
    with pytest.raises(EnvMissingKeyError) as info:
        resolve_env([{"TOKEN": "s3cret", "URL": "${HOST}"}])
    assert "s3cret" not in str(info.value)
