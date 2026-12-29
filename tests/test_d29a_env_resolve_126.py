import dataclasses

import pytest

from repo_ready.d29a_env_resolve_126 import (
    MAX_DEPTH,
    CycleError,
    EnvResolveError,
    MalformedTemplateError,
    MissingKeyError,
    ResolvedEnv,
    resolve_templates,
    validate_name,
)


# --- happy paths -----------------------------------------------------------

def test_plain_text_passes_through():
    assert resolve_templates({"A": "hello world"}).as_dict() == {"A": "hello world"}


def test_empty_templates_mapping_gives_empty_result():
    result = resolve_templates({})
    assert result == ResolvedEnv(values=())
    assert result.as_dict() == {}


def test_empty_template_value_is_allowed():
    assert resolve_templates({"A": ""}).as_dict() == {"A": ""}


def test_reference_resolved_from_layer():
    assert resolve_templates({"A": "${B}"}, [{"B": "x"}]).as_dict() == {"A": "x"}


def test_reference_resolved_from_templates():
    result = resolve_templates({"A": "${B}-tail", "B": "head"})
    assert result.as_dict() == {"A": "head-tail", "B": "head"}


def test_default_used_when_name_absent():
    assert resolve_templates({"A": "${B:-fallback}"}).as_dict() == {"A": "fallback"}


def test_default_used_when_value_is_empty():
    assert resolve_templates({"A": "${B:-fallback}"}, [{"B": ""}]).as_dict() == {"A": "fallback"}


def test_default_ignored_when_value_present():
    assert resolve_templates({"A": "${B:-fallback}"}, [{"B": "set"}]).as_dict() == {"A": "set"}


def test_empty_default_is_valid():
    assert resolve_templates({"A": "x${B:-}y"}).as_dict() == {"A": "xy"}


def test_empty_name_value_without_default_is_empty_string():
    assert resolve_templates({"A": "[${B}]"}, [{"B": ""}]).as_dict() == {"A": "[]"}


def test_nested_default_reference():
    result = resolve_templates({"A": "${B:-${C:-deep}}"}, [{"C": "layer"}])
    assert result.as_dict() == {"A": "layer"}
    assert resolve_templates({"A": "${B:-${C:-deep}}"}).as_dict() == {"A": "deep"}


def test_default_may_contain_literal_dollar():
    assert resolve_templates({"A": "${B:-$5 and $}"}).as_dict() == {"A": "$5 and $"}


def test_lone_dollar_is_literal():
    assert resolve_templates({"A": "$HOME $ $$"}).as_dict() == {"A": "$HOME $ $$"}


def test_closing_brace_outside_reference_is_literal():
    assert resolve_templates({"A": "a}b"}).as_dict() == {"A": "a}b"}


def test_first_layer_wins():
    result = resolve_templates({"A": "${B}"}, [{"B": "first"}, {"B": "second"}])
    assert result.as_dict() == {"A": "first"}


def test_later_layer_used_when_earlier_lacks_key():
    result = resolve_templates({"A": "${B}"}, [{"C": "1"}, {"B": "second"}])
    assert result.as_dict() == {"A": "second"}


def test_templates_shadow_layers():
    result = resolve_templates({"A": "own", "B": "${A}"}, [{"A": "layer"}])
    assert result.as_dict() == {"A": "own", "B": "own"}


def test_layer_value_is_expanded_as_template():
    result = resolve_templates({"A": "${B}"}, [{"B": "<${C:-c}>"}])
    assert result.as_dict() == {"A": "<c>"}


def test_none_layers_means_no_layers():
    assert resolve_templates({"A": "x"}, None).as_dict() == {"A": "x"}


def test_empty_layers_sequence_is_valid():
    assert resolve_templates({"A": "x"}, []).as_dict() == {"A": "x"}


def test_tuple_of_layers_is_valid():
    assert resolve_templates({"A": "${B}"}, ({"B": "t"},)).as_dict() == {"A": "t"}


def test_same_reference_used_twice():
    assert resolve_templates({"A": "${B}${B}"}, [{"B": "ab"}]).as_dict() == {"A": "abab"}


def test_diamond_reference_is_not_a_cycle():
    result = resolve_templates({"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"})
    assert result.as_dict()["A"] == "dd"


def test_output_is_sorted_by_name_regardless_of_input_order():
    first = resolve_templates({"B": "2", "A": "1", "C": "3"})
    second = resolve_templates({"C": "3", "A": "1", "B": "2"})
    assert first == second
    assert first.values == (("A", "1"), ("B", "2"), ("C", "3"))


def test_getitem_returns_value_and_raises_keyerror():
    result = resolve_templates({"A": "1"})
    assert result["A"] == "1"
    with pytest.raises(KeyError):
        result["missing"]


def test_result_is_frozen():
    result = resolve_templates({})
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.values = ()  # type: ignore[misc]


def test_repeated_calls_are_deterministic():
    args = ({"A": "${B:-x}", "C": "${A}"}, [{"B": "y"}])
    assert resolve_templates(*args) == resolve_templates(*args)


def test_inputs_are_not_mutated():
    templates = {"A": "${B:-x}"}
    layers = [{"B": "y"}]
    resolve_templates(templates, layers)
    assert templates == {"A": "${B:-x}"}
    assert layers == [{"B": "y"}]


# --- boundary values -------------------------------------------------------

def test_single_character_names():
    assert resolve_templates({"_": "${a}", "a": "z"}).as_dict() == {"_": "z", "a": "z"}


def test_digits_allowed_after_first_character():
    assert resolve_templates({"A1_b2": "ok"}).as_dict() == {"A1_b2": "ok"}


def test_long_chain_within_limit_resolves():
    names = [f"V{i}" for i in range(MAX_DEPTH - 2)]
    templates = {names[i]: "${" + names[i + 1] + "}" for i in range(len(names) - 1)}
    templates[names[-1]] = "end"
    result = resolve_templates(templates)
    assert result.as_dict()[names[0]] == "end"


def test_chain_beyond_limit_raises_enverror():
    names = [f"V{i}" for i in range(MAX_DEPTH + 5)]
    templates = {names[i]: "${" + names[i + 1] + "}" for i in range(len(names) - 1)}
    templates[names[-1]] = "end"
    with pytest.raises(EnvResolveError):
        resolve_templates(templates)


def test_nesting_at_limit_is_accepted():
    depth = MAX_DEPTH - 1
    text = "x"
    for _ in range(depth):
        text = "${B:-" + text + "}"
    assert resolve_templates({"A": text}).as_dict() == {"A": "x"}


def test_nesting_beyond_limit_is_malformed():
    text = "x"
    for _ in range(MAX_DEPTH + 1):
        text = "${B:-" + text + "}"
    with pytest.raises(MalformedTemplateError, match="nesting"):
        resolve_templates({"A": text})


def test_unicode_value_preserved():
    assert resolve_templates({"A": "héllo ✓"}).as_dict() == {"A": "héllo ✓"}


def test_non_ascii_name_rejected():
    with pytest.raises(ValueError):
        resolve_templates({"é": "x"})


# --- cycle detection -------------------------------------------------------

def test_self_reference_is_cycle():
    with pytest.raises(CycleError) as info:
        resolve_templates({"A": "${A}"})
    assert info.value.chain == ("A", "A")


def test_self_reference_in_default_is_cycle_when_name_present():
    with pytest.raises(CycleError):
        resolve_templates({"A": "${A:-x}"})


def test_two_node_cycle_reports_full_loop():
    with pytest.raises(CycleError) as info:
        resolve_templates({"A": "${B}", "B": "${A}"})
    assert info.value.chain == ("A", "B", "A")
    assert "A -> B -> A" in str(info.value)


def test_three_node_cycle_through_layer():
    with pytest.raises(CycleError) as info:
        resolve_templates({"A": "${B}"}, [{"B": "${C}", "C": "${A}"}])
    assert info.value.chain == ("A", "B", "C", "A")


def test_cycle_detected_even_when_default_would_break_it():
    # A refers to itself; the default does not apply because A is present.
    with pytest.raises(CycleError):
        resolve_templates({"A": "${A:-ok}"})


def test_cycle_error_is_enverror():
    with pytest.raises(EnvResolveError):
        resolve_templates({"A": "${A}"})


# --- missing-key diagnostics ----------------------------------------------

def test_missing_key_raises_with_name():
    with pytest.raises(MissingKeyError) as info:
        resolve_templates({"A": "${B}"})
    assert info.value.key == "B"
    assert info.value.chain == ("A",)
    assert "'B'" in str(info.value)
    assert "A" in str(info.value)


def test_missing_key_chain_lists_path():
    with pytest.raises(MissingKeyError) as info:
        resolve_templates({"A": "${B}"}, [{"B": "${C}"}])
    assert info.value.key == "C"
    assert info.value.chain == ("A", "B")
    assert str(info.value).endswith("(referenced via A -> B)")


def test_missing_key_inside_default_is_reported():
    with pytest.raises(MissingKeyError) as info:
        resolve_templates({"A": "${B:-${C}}"})
    assert info.value.key == "C"


def test_missing_key_error_is_enverror_and_valueerror():
    with pytest.raises(ValueError):
        resolve_templates({"A": "${B}"})


def test_unused_template_with_missing_key_still_fails():
    with pytest.raises(MissingKeyError):
        resolve_templates({"A": "ok", "B": "${NOPE}"})


def test_error_message_does_not_echo_values():
    secret = "s3cr3t-value-" + "x" * 8
    with pytest.raises(MissingKeyError) as info:
        resolve_templates({"A": "${B}"}, [{"C": secret}])
    assert secret not in str(info.value)


def test_malformed_error_does_not_echo_value():
    secret = "topsecret-" + "y" * 8
    with pytest.raises(MalformedTemplateError) as info:
        resolve_templates({"A": secret + "${"})
    assert secret not in str(info.value)


# --- malformed templates ---------------------------------------------------

@pytest.mark.parametrize(
    "template",
    [
        "${",
        "${A",
        "${A:-x",
        "${A:-${B}",
        "${}",
        "${1A}",
        "${A-x}",
        "${A:+x}",
        "${A:=x}",
        "${A x}",
        "${ A}",
        "${-A}",
    ],
)
def test_malformed_template_raises(template):
    with pytest.raises(MalformedTemplateError):
        resolve_templates({"A": template}, [{"B": "b"}])


def test_malformed_template_reports_key_and_offset():
    with pytest.raises(MalformedTemplateError) as info:
        resolve_templates({"KEY": "ab${1}"})
    assert info.value.key == "KEY"
    assert info.value.offset == 4
    assert isinstance(info.value, EnvResolveError)


def test_malformed_layer_value_fails_even_when_shadowed():
    with pytest.raises(MalformedTemplateError):
        resolve_templates({"B": "fine", "A": "${B}"}, [{"B": "${"}])


def test_malformed_unused_template_fails():
    with pytest.raises(MalformedTemplateError):
        resolve_templates({"A": "fine", "B": "${oops"})


# --- type and value validation --------------------------------------------

@pytest.mark.parametrize("bad", [None, [], "", "A=B", 0, b"A=B"])
def test_templates_must_be_mapping(bad):
    with pytest.raises(TypeError):
        resolve_templates(bad)


def test_templates_list_of_pairs_rejected():
    with pytest.raises(TypeError):
        resolve_templates([("A", "x")])


@pytest.mark.parametrize("bad_value", [None, 1, b"x", ["x"], {"x": "y"}, True, 1.5])
def test_template_value_must_be_str(bad_value):
    with pytest.raises(TypeError):
        resolve_templates({"A": bad_value})


@pytest.mark.parametrize("bad_value", [None, 1, ["x"], False])
def test_layer_value_must_be_str(bad_value):
    with pytest.raises(TypeError):
        resolve_templates({}, [{"B": bad_value}])


@pytest.mark.parametrize("bad_key", [1, None, b"A", ("A",)])
def test_template_key_must_be_str(bad_key):
    with pytest.raises(TypeError):
        resolve_templates({bad_key: "x"})


@pytest.mark.parametrize("bad_key", [1, None, ("A",)])
def test_layer_key_must_be_str(bad_key):
    with pytest.raises(TypeError):
        resolve_templates({}, [{bad_key: "x"}])


@pytest.mark.parametrize("bad_name", ["", "1A", "A-B", "A B", "A.B", "é", " A"])
def test_invalid_template_name_rejected(bad_name):
    with pytest.raises(ValueError):
        resolve_templates({bad_name: "x"})


@pytest.mark.parametrize("bad_name", ["", "1A", "A-B", "a\n"])
def test_invalid_layer_name_rejected(bad_name):
    with pytest.raises(ValueError):
        resolve_templates({}, [{bad_name: "x"}])


def test_layers_must_be_sequence_not_mapping():
    with pytest.raises(TypeError):
        resolve_templates({"A": "x"}, {"B": "y"})  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["", b"", 0, 1, False, object()])
def test_layers_wrong_container_rejected(bad):
    with pytest.raises(TypeError):
        resolve_templates({"A": "x"}, bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_layer", [None, "B=1", ["B"], ("B", "1"), 0])
def test_each_layer_must_be_mapping(bad_layer):
    with pytest.raises(TypeError):
        resolve_templates({"A": "x"}, [bad_layer])  # type: ignore[list-item]


def test_invalid_record_in_layer_rejected_even_if_unused():
    with pytest.raises(TypeError):
        resolve_templates({"A": "x"}, [{"B": "ok"}, {"C": 5}])


def test_no_error_for_str_subclass_value():
    class Text(str):
        pass

    assert resolve_templates({"A": Text("v")}).as_dict() == {"A": "v"}


# --- validate_name ---------------------------------------------------------

@pytest.mark.parametrize("good", ["A", "_", "a_1", "HOME", "x9"])
def test_validate_name_accepts_valid(good):
    assert validate_name(good) == good


@pytest.mark.parametrize("bad", ["", "9a", "a-b", "a b", "ü"])
def test_validate_name_rejects_invalid_strings(bad):
    with pytest.raises(ValueError):
        validate_name(bad)


@pytest.mark.parametrize("bad", [None, 1, b"A", ["A"]])
def test_validate_name_rejects_non_strings(bad):
    with pytest.raises(TypeError):
        validate_name(bad)
