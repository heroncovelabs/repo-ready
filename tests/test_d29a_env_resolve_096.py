import dataclasses

import pytest

from repo_ready.d29a_env_resolve_096 import (
    MAX_NESTING_DEPTH,
    MAX_REFERENCE_DEPTH,
    EnvCycleError,
    EnvResolution,
    EnvResolveError,
    EnvTemplateError,
    Expansion,
    MissingEnvKeyError,
    MissingReference,
    expand_template,
    resolve_env,
)


# ---------------------------------------------------------------- happy paths


def test_plain_text_is_unchanged():
    assert expand_template("hello world", []).value == "hello world"


def test_reference_to_defined_name():
    assert expand_template("${HOST}:8080", [{"HOST": "db"}]).value == "db:8080"


def test_default_used_when_name_undefined():
    assert expand_template("${PORT:-5432}", [{}]).value == "5432"


def test_default_used_when_name_is_empty():
    assert expand_template("${PORT:-5432}", [{"PORT": ""}]).value == "5432"


def test_defined_value_wins_over_default():
    assert expand_template("${PORT:-5432}", [{"PORT": "6000"}]).value == "6000"


def test_empty_default_is_allowed():
    result = expand_template("a${X:-}b", [])
    assert result == Expansion(value="ab", missing=())


def test_default_may_contain_reference():
    result = expand_template("${A:-${B:-fallback}}", [{"B": "bee"}])
    assert result.value == "bee"


def test_default_may_contain_literal_dollar_and_braces_text():
    assert expand_template("${A:-$5 cost}", []).value == "$5 cost"


def test_first_layer_has_highest_priority():
    assert expand_template("${A}", [{"A": "high"}, {"A": "low"}]).value == "high"


def test_later_layer_supplies_names_missing_from_earlier_layers():
    assert expand_template("${A}-${B}", [{"A": "1"}, {"B": "2"}]).value == "1-2"


def test_layered_values_are_templates_resolved_recursively():
    env = [{"URL": "http://${HOST:-localhost}:${PORT}"}, {"PORT": "80"}]
    assert expand_template("${URL}", env).value == "http://localhost:80"


def test_resolve_env_returns_sorted_values():
    result = resolve_env([{"ZED": "z", "ALPHA": "a"}, {"MID": "m"}])
    assert list(result.values) == ["ALPHA", "MID", "ZED"]
    assert result.values == {"ALPHA": "a", "MID": "m", "ZED": "z"}
    assert result.missing == ()


def test_resolve_env_expands_each_value_with_layer_lookup():
    result = resolve_env([{"BASE": "/srv", "APP": "${BASE}/app", "LOG": "${APP:-none}/log"}])
    assert result.values == {"APP": "/srv/app", "BASE": "/srv", "LOG": "/srv/app/log"}


def test_resolve_env_result_is_frozen():
    result = resolve_env([{"A": "1"}])
    assert isinstance(result, EnvResolution)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.missing = ()  # type: ignore[misc]


def test_expansion_result_is_frozen():
    result = expand_template("x", [])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.value = "y"  # type: ignore[misc]


def test_literal_dollar_without_brace_is_kept():
    assert expand_template("cost $5 and $ alone", []).value == "cost $5 and $ alone"


def test_lone_closing_brace_outside_reference_is_literal():
    assert expand_template("a}b", []).value == "a}b"


def test_reference_inside_text_is_substituted_in_place():
    assert expand_template("pre-${A}-post", [{"A": "mid"}]).value == "pre-mid-post"


def test_adjacent_references():
    assert expand_template("${A}${B}", [{"A": "x", "B": "y"}]).value == "xy"


def test_same_name_referenced_twice_resolves_consistently():
    assert expand_template("${A}${A}", [{"A": "${B:-z}"}]).value == "zz"


def test_expansion_is_deterministic():
    env = [{"A": "${B:-1}", "B": "${C:-2}"}, {"C": "3", "D": "${E}"}]
    assert resolve_env(env) == resolve_env(env)
    assert expand_template("${A}${D:-q}", env) == expand_template("${A}${D:-q}", env)


# --------------------------------------------------------- empty and boundary


def test_empty_template_expands_to_empty_string():
    assert expand_template("", []) == Expansion(value="", missing=())


def test_no_layers_resolves_to_no_values():
    assert resolve_env([]) == EnvResolution(values={}, missing=())


def test_empty_layers_in_sequence_are_harmless():
    assert resolve_env([{}, {}]).values == {}


def test_empty_string_value_is_a_defined_name():
    assert expand_template("[${A}]", [{"A": ""}]).value == "[]"


def test_tuple_of_layers_is_accepted():
    assert expand_template("${A}", ({"A": "t"},)).value == "t"


def test_single_character_name_is_valid():
    assert expand_template("${_}", [{"_": "u"}]).value == "u"


def test_nesting_at_the_limit_is_accepted():
    template = "x"
    for _ in range(MAX_NESTING_DEPTH):
        template = "${A:-" + template + "}"
    assert expand_template(template, []).value == "x"


def test_nesting_beyond_the_limit_is_rejected():
    template = "x"
    for _ in range(MAX_NESTING_DEPTH + 1):
        template = "${A:-" + template + "}"
    with pytest.raises(EnvTemplateError, match="nested deeper"):
        expand_template(template, [])


def test_long_chain_at_the_limit_resolves():
    names = [f"N{i}" for i in range(MAX_REFERENCE_DEPTH)]
    layer = {name: "${" + names[i + 1] + "}" for i, name in enumerate(names[:-1])}
    layer[names[-1]] = "end"
    assert expand_template("${N0}", [layer]).value == "end"


def test_chain_beyond_the_limit_is_rejected():
    names = [f"N{i}" for i in range(MAX_REFERENCE_DEPTH + 5)]
    layer = {name: "${" + names[i + 1] + "}" for i, name in enumerate(names[:-1])}
    layer[names[-1]] = "end"
    with pytest.raises(EnvResolveError, match="deeper than"):
        expand_template("${N0}", [layer])


# ------------------------------------------------------------ missing keys


def test_missing_name_without_default_is_reported_and_empty():
    result = expand_template("a${NOPE}b", [])
    assert result.value == "ab"
    assert result.missing == (MissingReference(owner=None, name="NOPE"),)


def test_missing_name_inside_layered_value_names_its_owner():
    result = resolve_env([{"URL": "http://${HOST}/"}])
    assert result.values == {"URL": "http:///"}
    assert result.missing == (MissingReference(owner="URL", name="HOST"),)


def test_missing_reference_with_default_is_not_reported():
    result = resolve_env([{"URL": "${HOST:-localhost}"}])
    assert result.missing == ()


def test_missing_reports_are_deduplicated_and_sorted():
    result = resolve_env([{"B": "${Z}${Y}${Z}", "A": "${Z}"}])
    assert result.missing == (
        MissingReference(owner="A", name="Z"),
        MissingReference(owner="B", name="Y"),
        MissingReference(owner="B", name="Z"),
    )


def test_default_not_used_does_not_hide_its_missing_names():
    result = expand_template("${A:-${B}}", [{"A": "set"}])
    assert result.value == "set"
    assert result.missing == ()


def test_default_used_reports_missing_names_inside_it():
    result = expand_template("${A:-${B}}", [])
    assert result.value == ""
    assert result.missing == (MissingReference(owner=None, name="B"),)


def test_strict_expand_raises_with_missing_names():
    with pytest.raises(MissingEnvKeyError) as info:
        expand_template("${NOPE}", [], strict=True)
    assert info.value.missing == (MissingReference(owner=None, name="NOPE"),)
    assert "NOPE" in str(info.value)


def test_strict_resolve_raises_and_names_owner():
    with pytest.raises(MissingEnvKeyError) as info:
        resolve_env([{"URL": "${HOST}"}], strict=True)
    assert "HOST (in URL)" in str(info.value)


def test_strict_passes_when_nothing_is_missing():
    assert expand_template("${A:-b}", [], strict=True).value == "b"
    assert resolve_env([{"A": "1"}], strict=True).values == {"A": "1"}


def test_missing_error_is_resolve_error():
    assert issubclass(MissingEnvKeyError, EnvResolveError)


# ------------------------------------------------------------------- cycles


def test_self_reference_is_a_cycle():
    with pytest.raises(EnvCycleError) as info:
        resolve_env([{"A": "${A}"}])
    assert info.value.cycle == ("A", "A")


def test_self_reference_through_default_is_a_cycle():
    with pytest.raises(EnvCycleError):
        resolve_env([{"A": "${A:-x}"}])


def test_two_name_cycle_reports_path():
    with pytest.raises(EnvCycleError) as info:
        resolve_env([{"A": "${B}", "B": "${A}"}])
    assert info.value.cycle == ("A", "B", "A")
    assert "A -> B -> A" in str(info.value)


def test_cycle_path_excludes_names_that_only_lead_into_it():
    with pytest.raises(EnvCycleError) as info:
        resolve_env([{"A": "${B}", "B": "${C}", "C": "${B}"}])
    assert info.value.cycle == ("B", "C", "B")


def test_cycle_from_expand_template_is_detected():
    with pytest.raises(EnvCycleError) as info:
        expand_template("${X}", [{"X": "${Y}", "Y": "${X}"}])
    assert info.value.cycle == ("X", "Y", "X")


def test_cycle_error_is_resolve_error():
    assert issubclass(EnvCycleError, EnvResolveError)


def test_repeated_reference_without_cycle_is_not_a_cycle():
    assert expand_template("${A}${B}", [{"A": "${C}", "B": "${C}", "C": "c"}]).value == "cc"


# -------------------------------------------------------- invalid input types


@pytest.mark.parametrize("bad", [None, 3, b"x", ["x"], object()])
def test_template_must_be_str(bad):
    with pytest.raises(TypeError, match="template must be str"):
        expand_template(bad, [])


@pytest.mark.parametrize("bad", [None, "ABC", b"", 5, {"A": "1"}])
def test_layers_must_be_a_sequence(bad):
    with pytest.raises(TypeError, match="layers must be"):
        resolve_env(bad)
    with pytest.raises(TypeError, match="layers must be"):
        expand_template("x", bad)


@pytest.mark.parametrize("bad", [None, ["a"], 1, ()])
def test_each_layer_must_be_a_mapping(bad):
    with pytest.raises(TypeError, match=r"layers\[0\] must be a mapping"):
        resolve_env([bad])


def test_layer_index_is_reported_in_errors():
    with pytest.raises(TypeError, match=r"layers\[1\] must be a mapping"):
        resolve_env([{}, []])


@pytest.mark.parametrize("bad_key", [1, None, b"A", ("A",)])
def test_layer_keys_must_be_str(bad_key):
    with pytest.raises(TypeError, match="key must be str"):
        resolve_env([{bad_key: "x"}])


@pytest.mark.parametrize("bad_value", [None, 1, 1.5, ["x"], {"a": "b"}, b"x", True])
def test_layer_values_must_be_str(bad_value):
    with pytest.raises(TypeError, match="must be str"):
        resolve_env([{"A": bad_value}])


def test_unhashable_value_does_not_crash_with_other_error():
    with pytest.raises(TypeError):
        resolve_env([{"A": ["nested", ["list"]]}])


def test_huge_integer_value_is_rejected_as_type_error():
    with pytest.raises(TypeError):
        resolve_env([{"A": 10**400}])


@pytest.mark.parametrize("bad", [0, "", [], None, 1])
def test_strict_must_be_bool(bad):
    with pytest.raises(TypeError, match="strict must be bool"):
        resolve_env([], strict=bad)
    with pytest.raises(TypeError, match="strict must be bool"):
        expand_template("x", [], strict=bad)


# ---------------------------------------------------- malformed records/names


@pytest.mark.parametrize("bad_key", ["", "1ABC", "A-B", "A B", "A.B", "é"])
def test_invalid_layer_key_names_are_rejected(bad_key):
    with pytest.raises(EnvTemplateError, match="not a valid environment name"):
        resolve_env([{bad_key: "x"}])


def test_error_for_invalid_key_is_a_value_error():
    with pytest.raises(ValueError):
        resolve_env([{"1A": "x"}])


@pytest.mark.parametrize(
    "template",
    ["${", "${}", "${1A}", "${A", "${A-x}", "${A:-x", "${A:-${B}", "${ A}", "${A:}", "${A:+x}"],
)
def test_malformed_references_are_rejected(template):
    with pytest.raises(EnvTemplateError):
        expand_template(template, [])


def test_unterminated_reference_message_names_position():
    with pytest.raises(EnvTemplateError, match="unterminated reference '\\$\\{A' at index 0"):
        expand_template("${A:-x", [])


def test_malformed_layered_value_is_reported_on_resolve():
    with pytest.raises(EnvTemplateError):
        resolve_env([{"GOOD": "ok", "BAD": "${oops"}])


def test_malformed_value_is_reported_even_if_unused():
    with pytest.raises(EnvTemplateError):
        expand_template("plain", [{"UNUSED": "${"}])


def test_template_error_is_resolve_error():
    assert issubclass(EnvTemplateError, EnvResolveError)
    assert issubclass(EnvResolveError, ValueError)


def test_error_classes_are_exported_for_callers():
    for cls in (EnvCycleError, EnvTemplateError, MissingEnvKeyError):
        assert issubclass(cls, EnvResolveError)
