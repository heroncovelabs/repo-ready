import dataclasses

import pytest

from repo_ready.d29a_env_resolve_136 import (
    MAX_NESTING,
    MAX_REFERENCE_DEPTH,
    CycleError,
    EnvResolveError,
    MissingKeyError,
    ReferenceDepthError,
    Resolution,
    TemplateSyntaxError,
    missing_keys,
    referenced_names,
    resolve,
    resolve_template,
)


# ---- happy paths -----------------------------------------------------------

def test_plain_text_is_returned_unchanged():
    assert resolve_template("hello world", []) == "hello world"


def test_empty_template_gives_empty_string():
    assert resolve_template("", []) == ""
    assert resolve("", []) == Resolution(value="", used=())


def test_simple_reference_from_single_layer():
    assert resolve_template("${HOST}:80", [{"HOST": "example"}]) == "example:80"


def test_default_used_when_unset():
    assert resolve_template("${PORT:-8080}", [{}]) == "8080"


def test_default_ignored_when_set():
    assert resolve_template("${PORT:-8080}", [{"PORT": "9000"}]) == "9000"


def test_default_used_when_value_is_empty():
    assert resolve_template("${PORT:-8080}", [{"PORT": ""}]) == "8080"


def test_empty_default_is_allowed():
    assert resolve_template("[${X:-}]", [{}]) == "[]"


def test_plain_reference_accepts_empty_value():
    assert resolve_template("[${X}]", [{"X": ""}]) == "[]"


def test_default_may_contain_text_with_colons_and_dashes():
    assert resolve_template("${U:-http://a-b:1/x}", []) == "http://a-b:1/x"


def test_nested_default_reference():
    assert resolve_template("${A:-${B:-last}}", [{}]) == "last"
    assert resolve_template("${A:-${B:-last}}", [{"B": "mid"}]) == "mid"


def test_reference_inside_default_is_expanded_when_used():
    assert resolve_template("${A:-x${B}y}", [{"B": "1"}]) == "x1y"


def test_dollar_escape_gives_literal_dollar():
    assert resolve_template("cost $$5", []) == "cost $5"
    assert resolve_template("$${NOT_A_REF}", []) == "${NOT_A_REF}"


def test_lone_dollar_is_literal():
    assert resolve_template("a$", []) == "a$"
    assert resolve_template("$ 5 $x", []) == "$ 5 $x"


def test_lone_brace_is_literal():
    assert resolve_template("}{", []) == "}{"


def test_first_layer_wins_over_later_layers():
    layers = [{"K": "high"}, {"K": "low", "Z": "z"}]
    assert resolve_template("${K}-${Z}", layers) == "high-z"


def test_empty_layers_sequence_is_valid():
    assert resolve_template("${A:-d}", ()) == "d"


def test_empty_layer_mapping_is_valid():
    assert resolve_template("x", [{}, {}]) == "x"


def test_value_is_itself_a_template():
    layers = [{"BASE": "/srv", "HOME_DIR": "${BASE}/app"}]
    assert resolve_template("${HOME_DIR}", layers) == "/srv/app"


def test_value_dollar_escape_is_expanded_once():
    assert resolve_template("${A}", [{"A": "$$x"}]) == "$x"


def test_value_with_default_fallback_inside_value():
    assert resolve_template("${A}", [{"A": "${B:-fallback}"}]) == "fallback"


def test_value_expanding_to_empty_uses_default():
    layers = [{"A": "${B:-}"}]
    assert resolve_template("${A:-d}", layers) == "d"


def test_value_expanding_to_empty_without_default_is_empty():
    assert resolve_template("[${A}]", [{"A": "${B:-}"}]) == "[]"


def test_resolution_reports_used_names_sorted_and_unique():
    result = resolve("${Z}${A}${Z}${B:-x}", [{"Z": "1", "A": "2"}])
    assert result == Resolution(value="121x", used=("A", "Z"))


def test_resolution_does_not_report_unused_default():
    result = resolve("${A:-x}", [{"A": "set"}])
    assert result.used == ("A",)
    result = resolve("${A:-x}", [{}])
    assert result.used == ()


def test_resolution_is_frozen_dataclass():
    result = resolve("a", [])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.value = "b"  # type: ignore[misc]


def test_repeated_resolution_is_deterministic():
    layers = [{"A": "${B}", "B": "b"}]
    assert resolve("${A}${A}", layers) == resolve("${A}${A}", layers)


def test_layers_may_be_tuple_of_mappings():
    assert resolve_template("${A}", ({"A": "t"},)) == "t"


# ---- missing keys ----------------------------------------------------------

def test_missing_key_without_default_raises():
    with pytest.raises(MissingKeyError) as info:
        resolve_template("${NOPE}", [{}])
    assert info.value.key == "NOPE"
    assert info.value.chain == ()
    assert isinstance(info.value, EnvResolveError)
    assert isinstance(info.value, ValueError)


def test_missing_key_message_names_the_key():
    with pytest.raises(MissingKeyError, match="'NOPE'"):
        resolve_template("${NOPE}", [])


def test_missing_key_reports_reference_chain():
    layers = [{"A": "${B}"}]
    with pytest.raises(MissingKeyError) as info:
        resolve_template("${A}", layers)
    assert info.value.key == "B"
    assert info.value.chain == ("A",)
    assert "via A" in str(info.value)


def test_missing_key_in_default_is_reported():
    with pytest.raises(MissingKeyError) as info:
        resolve_template("${A:-${B}}", [])
    assert info.value.key == "B"


def test_missing_key_raised_only_when_needed():
    assert resolve_template("${A:-${B}}", [{"A": "ok"}]) == "ok"


def test_missing_keys_lists_undefined_names_sorted():
    assert missing_keys("${Z} ${A} ${Z} ${D:-x}", [{}]) == ("A", "Z")


def test_missing_keys_empty_when_all_defined():
    assert missing_keys("${A}", [{"A": "1"}]) == ()


def test_missing_keys_ignores_names_with_defaults():
    assert missing_keys("${A:-1}${B:-${C:-2}}", []) == ()


def test_missing_keys_follows_value_templates():
    assert missing_keys("${A}", [{"A": "${B}"}]) == ("B",)


def test_missing_keys_follows_default_when_value_empty():
    assert missing_keys("${A:-${B}}", [{"A": ""}]) == ("B",)


def test_missing_keys_skips_default_when_value_set():
    assert missing_keys("${A:-${B}}", [{"A": "x"}]) == ()


def test_missing_keys_terminates_on_cycles():
    assert missing_keys("${A}", [{"A": "${B}", "B": "${A}"}]) == ()


def test_missing_keys_returns_tuple():
    assert isinstance(missing_keys("", []), tuple)


# ---- cycles and depth ------------------------------------------------------

def test_direct_self_reference_is_cycle():
    with pytest.raises(CycleError) as info:
        resolve_template("${A}", [{"A": "${A}"}])
    assert info.value.cycle == ("A", "A")


def test_indirect_cycle_reports_path():
    layers = [{"A": "${B}", "B": "x${C}", "C": "${A}"}]
    with pytest.raises(CycleError) as info:
        resolve_template("${A}", layers)
    assert info.value.cycle == ("A", "B", "C", "A")
    assert isinstance(info.value, EnvResolveError)


def test_cycle_starting_mid_chain_reports_only_loop():
    layers = [{"TOP": "${A}", "A": "${B}", "B": "${A}"}]
    with pytest.raises(CycleError) as info:
        resolve_template("${TOP}", layers)
    assert info.value.cycle == ("A", "B", "A")


def test_self_reference_in_default_is_cycle_when_value_set():
    with pytest.raises(CycleError):
        resolve_template("${A:-${A}}", [{"A": "${A:-x}"}])


def test_same_variable_twice_is_not_a_cycle():
    layers = [{"A": "a", "B": "${A}${A}"}]
    assert resolve_template("${B}", layers) == "aa"


def test_reference_depth_limit_raises():
    layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_REFERENCE_DEPTH + 5)}]
    layers[0][f"V{MAX_REFERENCE_DEPTH + 5}"] = "end"
    with pytest.raises(ReferenceDepthError) as info:
        resolve_template("${V0}", layers)
    assert len(info.value.chain) == MAX_REFERENCE_DEPTH + 1


def test_reference_chain_just_below_depth_limit_resolves():
    n = MAX_REFERENCE_DEPTH - 2
    layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(n)}]
    layers[0][f"V{n}"] = "end"
    assert resolve_template("${V0}", layers) == "end"


def test_nesting_limit_raises_syntax_error():
    template = "${A:-" * (MAX_NESTING + 1) + "x" + "}" * (MAX_NESTING + 1)
    with pytest.raises(TemplateSyntaxError, match="nested too deeply"):
        resolve_template(template, [])


def test_nesting_at_limit_is_accepted():
    template = "${A:-" * MAX_NESTING + "x" + "}" * MAX_NESTING
    assert resolve_template(template, []) == "x"


# ---- syntax errors ---------------------------------------------------------

@pytest.mark.parametrize(
    "template",
    [
        "${",
        "${A",
        "${A:-x",
        "${A:-${B}",
        "${}",
        "${1A}",
        "${A-B}",
        "${A:+x}",
        "${A:x}",
        "${ A}",
        "${A.B}",
    ],
)
def test_malformed_references_raise_syntax_error(template):
    with pytest.raises(TemplateSyntaxError) as info:
        resolve_template(template, [{"A": "1"}])
    assert isinstance(info.value, EnvResolveError)
    assert isinstance(info.value.position, int)


def test_syntax_error_reports_position():
    with pytest.raises(TemplateSyntaxError) as info:
        resolve_template("abc${", [])
    assert info.value.position == 5


def test_unterminated_default_position_is_end_of_text():
    with pytest.raises(TemplateSyntaxError) as info:
        resolve_template("${A:-xy", [])
    assert info.value.position == len("${A:-xy")


def test_invalid_layer_value_syntax_is_reported_with_key():
    with pytest.raises(TemplateSyntaxError, match="'A'"):
        resolve_template("${A}", [{"A": "${"}])


def test_syntax_error_in_unused_layer_value_is_rejected():
    with pytest.raises(TemplateSyntaxError, match="'A'"):
        resolve_template("${B}", [{"A": "${"}, {"B": "1"}])
    with pytest.raises(TemplateSyntaxError, match="'A'"):
        missing_keys("${B}", [{"A": "${"}, {"B": "1"}])


# ---- referenced_names ------------------------------------------------------

def test_referenced_names_sorted_unique_including_defaults():
    assert referenced_names("${Z}${A:-${M}}${Z}") == ("A", "M", "Z")


def test_referenced_names_empty_for_plain_text():
    assert referenced_names("no refs $$ here") == ()


def test_referenced_names_raises_on_syntax_error():
    with pytest.raises(TemplateSyntaxError):
        referenced_names("${A")


# ---- argument and record validation ---------------------------------------

@pytest.mark.parametrize("bad", [None, b"${A}", 1, ["${A}"], object()])
def test_template_must_be_str(bad):
    with pytest.raises(TypeError, match="template"):
        resolve_template(bad, [])  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, 0, False, {}, b"${A}"])
def test_referenced_names_and_missing_keys_check_template_type(bad):
    with pytest.raises(TypeError):
        referenced_names(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        missing_keys(bad, [])  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, "", b"", {}, {"A": "1"}, 0, False])
def test_layers_must_be_sequence(bad):
    with pytest.raises(TypeError, match="layers"):
        resolve_template("x", bad)  # type: ignore[arg-type]


def test_layers_generator_is_rejected():
    with pytest.raises(TypeError):
        resolve_template("x", ({"A": "1"} for _ in range(1)))  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, "A=1", ["A"], 1, [("A", "1")]])
def test_each_layer_must_be_mapping(bad):
    with pytest.raises(TypeError, match="layer 1"):
        resolve_template("x", [{}, bad])  # type: ignore[list-item]


def test_invalid_layer_record_rejected_even_if_unused():
    with pytest.raises(TypeError):
        resolve_template("x", [{"UNUSED": 5}])


def test_non_str_layer_key_rejected_even_if_unused():
    with pytest.raises(TypeError, match="key"):
        resolve_template("x", [{1: "a"}])  # type: ignore[dict-item]


def test_none_key_rejected():
    with pytest.raises(TypeError):
        resolve_template("x", [{None: "a"}])  # type: ignore[dict-item]


def test_non_str_layer_value_rejected():
    with pytest.raises(TypeError, match="value"):
        resolve_template("x", [{"A": None}])  # type: ignore[dict-item]


def test_list_value_rejected_without_hashing():
    with pytest.raises(TypeError):
        resolve_template("x", [{"A": ["1"]}])  # type: ignore[dict-item]


def test_bool_and_int_values_rejected():
    with pytest.raises(TypeError):
        resolve_template("x", [{"A": True}])  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        resolve_template("x", [{"A": 1}])  # type: ignore[dict-item]


@pytest.mark.parametrize("bad", ["", "1A", "A-B", "A B", "a.b", "é"])
def test_invalid_layer_key_name_rejected(bad):
    with pytest.raises(EnvResolveError, match="valid variable name"):
        resolve_template("x", [{bad: "1"}])


def test_invalid_layer_key_name_is_value_error():
    with pytest.raises(ValueError):
        resolve_template("x", [{"": "1"}])


def test_non_mapping_still_validated_when_layers_empty_mapping_list():
    assert resolve_template("x", [{}]) == "x"


def test_argument_order_errors_do_not_mask_each_other():
    with pytest.raises(TypeError, match="template"):
        resolve_template(None, [{"A": 1}])  # type: ignore[arg-type]
