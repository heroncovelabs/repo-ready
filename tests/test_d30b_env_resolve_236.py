import pytest

from repo_ready.d30b_env_resolve_236 import (
    CyclicReferenceError,
    EnvResolveError,
    MalformedTemplateError,
    MissingKeyError,
    resolve_env,
)


def test_plain_values_are_returned_sorted():
    assert resolve_env({"B": "2", "A": "1"}) == {"A": "1", "B": "2"}
    assert list(resolve_env({"B": "2", "A": "1"})) == ["A", "B"]


def test_empty_template_gives_empty_dict():
    assert resolve_env({}) == {}
    assert resolve_env({}, {}) == {}


def test_none_overrides_is_same_as_no_overrides():
    assert resolve_env({"A": "x"}, None) == {"A": "x"}


def test_reference_to_defined_key_is_expanded():
    assert resolve_env({"HOST": "db", "URL": "http://${HOST}/x"}) == {
        "HOST": "db",
        "URL": "http://db/x",
    }


def test_default_used_when_key_missing():
    assert resolve_env({"URL": "${PORT:-8080}"}) == {"URL": "8080"}


def test_default_ignored_when_key_defined():
    assert resolve_env({"PORT": "9", "URL": "${PORT:-8080}"})["URL"] == "9"


def test_empty_default_is_allowed():
    assert resolve_env({"A": "[${B:-}]"}) == {"A": "[]"}


def test_empty_defined_value_counts_as_defined():
    assert resolve_env({"B": "", "A": "[${B:-x}]"})["A"] == "[]"


def test_overrides_take_precedence_over_template():
    result = resolve_env({"MODE": "dev", "URL": "${MODE}"}, {"MODE": "prod"})
    assert result == {"MODE": "prod", "URL": "prod"}


def test_override_can_add_new_keys():
    assert resolve_env({"A": "${NEW}"}, {"NEW": "v"}) == {"A": "v", "NEW": "v"}


def test_overrides_are_expanded_like_template_values():
    result = resolve_env({"BASE": "/srv", "DIR": "x"}, {"DIR": "${BASE}/y"})
    assert result["DIR"] == "/srv/y"


def test_nested_default_is_expanded():
    assert resolve_env({"A": "${X:-${Y:-deep}}"}) == {"A": "deep"}


def test_nested_default_with_defined_inner_key():
    assert resolve_env({"Y": "in", "A": "${X:-${Y:-deep}}"})["A"] == "in"


def test_chained_references_resolve_transitively():
    result = resolve_env({"A": "${B}", "B": "${C}", "C": "end"})
    assert result == {"A": "end", "B": "end", "C": "end"}


def test_dollar_without_brace_is_literal():
    assert resolve_env({"A": "$HOME $ {x} $$"}) == {"A": "$HOME $ {x} $$"}


def test_empty_value_is_allowed():
    assert resolve_env({"A": ""}) == {"A": ""}


def test_missing_key_without_default_raises():
    with pytest.raises(MissingKeyError) as info:
        resolve_env({"A": "${NOPE}"})
    assert info.value.key == "NOPE"
    assert info.value.referenced_by == "A"
    assert "NOPE" in str(info.value)
    assert "'A'" in str(info.value)


def test_missing_key_error_is_env_resolve_error():
    with pytest.raises(EnvResolveError):
        resolve_env({"A": "${NOPE}"})


def test_missing_key_inside_default_raises():
    with pytest.raises(MissingKeyError) as info:
        resolve_env({"A": "${X:-${Y}}"})
    assert info.value.key == "Y"


def test_missing_key_reports_first_in_sorted_order():
    with pytest.raises(MissingKeyError) as info:
        resolve_env({"Z": "${Q}", "A": "${P}"})
    assert info.value.key == "P"


def test_self_reference_is_cycle():
    with pytest.raises(CyclicReferenceError) as info:
        resolve_env({"A": "${A}"})
    assert info.value.cycle == ("A", "A")


def test_self_reference_with_default_is_still_cycle():
    with pytest.raises(CyclicReferenceError):
        resolve_env({"A": "${A:-x}"})


def test_two_key_cycle_reports_path():
    with pytest.raises(CyclicReferenceError) as info:
        resolve_env({"A": "${B}", "B": "${A}"})
    assert info.value.cycle == ("A", "B", "A")
    assert "A -> B -> A" in str(info.value)


def test_cycle_through_default_is_detected():
    with pytest.raises(CyclicReferenceError):
        resolve_env({"A": "${B:-${A}}", "B": "${A}"})


def test_cycle_reached_from_outside_reports_only_loop():
    with pytest.raises(CyclicReferenceError) as info:
        resolve_env({"X": "${A}", "A": "${B}", "B": "${A}"})
    assert info.value.cycle == ("A", "B", "A")


def test_cycle_error_is_env_resolve_error():
    with pytest.raises(EnvResolveError):
        resolve_env({"A": "${A}"})


def test_shared_dependency_is_not_a_cycle():
    result = resolve_env({"A": "${C}${C}", "B": "${C}", "C": "c"})
    assert result == {"A": "cc", "B": "c", "C": "c"}


def test_unterminated_reference_raises():
    with pytest.raises(MalformedTemplateError) as info:
        resolve_env({"A": "${NAME"})
    assert info.value.key == "A"


def test_unterminated_default_raises():
    with pytest.raises(MalformedTemplateError):
        resolve_env({"A": "${NAME:-abc"})


def test_unterminated_nested_default_raises():
    with pytest.raises(MalformedTemplateError):
        resolve_env({"A": "${X:-${Y}"})


def test_dollar_brace_without_name_raises():
    with pytest.raises(MalformedTemplateError):
        resolve_env({"A": "${}"})


def test_name_starting_with_digit_raises():
    with pytest.raises(MalformedTemplateError):
        resolve_env({"A": "${1X}"})


def test_wrong_separator_raises():
    with pytest.raises(MalformedTemplateError):
        resolve_env({"A": "${NAME:default}"})


def test_malformed_error_is_value_error():
    with pytest.raises(ValueError):
        resolve_env({"A": "${NAME"})


def test_invalid_template_key_raises():
    with pytest.raises(MalformedTemplateError):
        resolve_env({"bad-key": "x"})


def test_empty_template_key_raises():
    with pytest.raises(MalformedTemplateError):
        resolve_env({"": "x"})


def test_invalid_override_key_raises():
    with pytest.raises(MalformedTemplateError):
        resolve_env({"A": "x"}, {"1A": "y"})


def test_template_must_be_mapping():
    with pytest.raises(TypeError):
        resolve_env(["A"])  # type: ignore[arg-type]


def test_overrides_must_be_mapping():
    with pytest.raises(TypeError):
        resolve_env({}, "A=1")  # type: ignore[arg-type]


def test_non_str_key_raises_type_error():
    with pytest.raises(TypeError):
        resolve_env({1: "x"})  # type: ignore[dict-item]


def test_non_str_value_raises_type_error():
    with pytest.raises(TypeError):
        resolve_env({"A": None})  # type: ignore[dict-item]


def test_non_str_override_value_raises_type_error():
    with pytest.raises(TypeError):
        resolve_env({"A": "x"}, {"A": 3})  # type: ignore[dict-item]


def test_input_mapping_is_not_mutated():
    template = {"A": "${B:-x}", "B": "y"}
    overrides = {"B": "z"}
    resolve_env(template, overrides)
    assert template == {"A": "${B:-x}", "B": "y"}
    assert overrides == {"B": "z"}


def test_repeated_calls_are_deterministic():
    template = {"C": "${A}-${B:-b}", "A": "a", "B": "${A}"}
    first = resolve_env(template)
    assert first == resolve_env(template)
    assert list(first) == ["A", "B", "C"]
