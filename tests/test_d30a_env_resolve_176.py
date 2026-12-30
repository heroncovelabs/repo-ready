from types import MappingProxyType

import pytest

from repo_ready.d30a_env_resolve_176 import (
    EnvCycleError,
    EnvResolution,
    EnvResolveError,
    MissingReference,
    TemplateSyntaxError,
    resolve_env,
)


def test_empty_inputs():
    for layers in ([], (), [{}], [{}, {}]):
        result = resolve_env(layers)
        assert result == EnvResolution(values={}, origins={}, missing=(), unresolved=())
        assert result.ok


def test_plain_values_pass_through():
    result = resolve_env([{"B": "two", "A": "one", "E": ""}])
    assert result.values == {"A": "one", "B": "two", "E": ""}
    assert list(result.values) == ["A", "B", "E"]
    assert result.ok


def test_later_layers_override_and_origins_are_tracked():
    base = {"HOST": "localhost", "PORT": "80"}
    local = {"PORT": "8080", "URL": "http://${HOST}:${PORT}"}
    result = resolve_env([base, local])
    assert result.values == {"HOST": "localhost", "PORT": "8080", "URL": "http://localhost:8080"}
    assert result.origins == {"HOST": 0, "PORT": 1, "URL": 1}


def test_references_resolve_across_layers_and_transitively():
    result = resolve_env([{"C": "${B}/c"}, {"A": "root", "B": "${A}/b"}])
    assert result.values == {"A": "root", "B": "root/b", "C": "root/b/c"}


def test_default_used_when_undefined():
    result = resolve_env([{"URL": "${HOST:-example.org}:${PORT:-443}"}])
    assert result.values == {"URL": "example.org:443"}
    assert result.missing == ()


def test_default_used_when_defined_empty():
    result = resolve_env([{"EMPTY": "", "V": "${EMPTY:-fallback}"}])
    assert result.values["V"] == "fallback"


def test_default_ignored_when_defined_non_empty():
    result = resolve_env([{"X": "set", "V": "${X:-fallback}"}])
    assert result.values["V"] == "set"


def test_empty_default_and_default_with_special_text():
    result = resolve_env([{"A": "[${U:-}]", "B": "${U:-a:b-c {x $$5}"}])
    assert result.values == {"A": "[]", "B": "a:b-c {x $5"}


def test_nested_default_references():
    result = resolve_env([{"BASE": "/srv", "DIR": "${DATA_DIR:-${BASE}/data}", "D2": "${X:-${Y:-deep}}"}])
    assert result.values["DIR"] == "/srv/data"
    assert result.values["D2"] == "deep"


def test_unused_default_is_not_expanded():
    result = resolve_env([{"A": "set", "B": "${A:-${MISSING}}"}])
    assert result.values["B"] == "set"
    assert result.missing == ()


def test_dollar_escape_and_literal_braces():
    result = resolve_env([{"P": "cost $$5 {} }", "Q": "$${NOT_A_REF}"}])
    assert result.values == {"P": "cost $5 {} }", "Q": "${NOT_A_REF}"}


def test_missing_reference_diagnostics_and_propagation():
    result = resolve_env([{"A": "${B}", "B": "${NOPE}-${ALSO}", "C": "${NOPE}", "D": "fine"}])
    assert result.values == {"D": "fine"}
    assert result.missing == (
        MissingReference("B", "ALSO"),
        MissingReference("B", "NOPE"),
        MissingReference("C", "NOPE"),
    )
    assert result.unresolved == ("A", "B", "C")
    assert not result.ok


def test_missing_inside_used_default_is_reported():
    result = resolve_env([{"A": "${X:-${Y}}"}])
    assert result.missing == (MissingReference("A", "Y"),)
    assert result.unresolved == ("A",)


def test_unresolved_dependency_does_not_fall_back_to_default():
    result = resolve_env([{"A": "${GONE}", "B": "${A:-fallback}"}])
    assert result.unresolved == ("A", "B")


def test_duplicate_missing_references_are_reported_once():
    result = resolve_env([{"A": "${X}${X}"}])
    assert result.missing == (MissingReference("A", "X"),)


def test_output_is_deterministic_regardless_of_insertion_order():
    forward = resolve_env([{"A": "${Z}", "B": "1", "C": "${B}${Q}"}])
    backward = resolve_env([{"C": "${B}${Q}", "B": "1", "A": "${Z}"}])
    assert forward == backward
    assert list(forward.values) == ["B"]
    assert list(forward.origins) == ["A", "B", "C"]


def test_accepts_any_mapping_and_sequence():
    result = resolve_env((MappingProxyType({"A": "x"}),))
    assert result.values == {"A": "x"}


@pytest.mark.parametrize(
    ("layer", "cycle"),
    [
        ({"A": "${A}"}, ("A", "A")),
        ({"A": "${B}", "B": "${A}"}, ("A", "B", "A")),
        ({"A": "${B}", "B": "${C}", "C": "x${A}"}, ("A", "B", "C", "A")),
        ({"A": "${X:-${B}}", "B": "${A}"}, ("A", "B", "A")),
        ({"A": "${A:-default}"}, ("A", "A")),
        ({"OK": "1", "B": "${C}", "C": "${B}"}, ("B", "C", "B")),
    ],
)
def test_cycles_are_detected(layer, cycle):
    with pytest.raises(EnvCycleError) as excinfo:
        resolve_env([layer])
    assert excinfo.value.cycle == cycle
    assert " -> ".join(cycle) in str(excinfo.value)


def test_cycle_in_unused_default_is_not_an_error():
    result = resolve_env([{"A": "${B:-${A}}", "B": "set"}])
    assert result.values == {"A": "set", "B": "set"}


@pytest.mark.parametrize(
    ("value", "position"),
    [
        ("$", 0),
        ("cost $5", 5),
        ("$NAME", 0),
        ("${", 2),
        ("${}", 2),
        ("${1A}", 2),
        ("${-x}", 2),
        ("${A", 3),
        ("${A:-x", 6),
        ("${A:x}", 3),
        ("${A-x}", 3),
        ("${A B}", 3),
        ("${A:-${B}", 9),
        ("${A:-$}", 5),
        ("ok ${A}$", 7),
        ("${A}\n$", 5),
    ],
)
def test_malformed_templates_raise(value, position):
    with pytest.raises(TemplateSyntaxError) as excinfo:
        resolve_env([{"KEY": value}])
    assert excinfo.value.key == "KEY"
    assert excinfo.value.position == position
    assert isinstance(excinfo.value, EnvResolveError)
    assert isinstance(excinfo.value, ValueError)


@pytest.mark.parametrize("name", ["", "1A", "A-B", "A B", "A\n", " A", "Ä", "A.B", "$A"])
def test_invalid_variable_names_raise(name):
    with pytest.raises(ValueError, match="invalid variable name"):
        resolve_env([{name: "x"}])


@pytest.mark.parametrize("name", ["_", "a", "A1", "_private", "MIXED_case_9"])
def test_valid_variable_names(name):
    assert resolve_env([{name: "v"}]).values == {name: "v"}


@pytest.mark.parametrize("layers", ["A=1", b"A=1", {"A": "1"}, None, 42])
def test_layers_must_be_a_sequence(layers):
    with pytest.raises(TypeError, match="sequence of mappings"):
        resolve_env(layers)


@pytest.mark.parametrize("layer", [None, "A=1", [("A", "1")], 3])
def test_each_layer_must_be_a_mapping(layer):
    with pytest.raises(TypeError, match="layer 1 must be a mapping"):
        resolve_env([{}, layer])


@pytest.mark.parametrize("value", [None, 1, 1.5, True, b"x", ["x"]])
def test_values_must_be_strings(value):
    with pytest.raises(TypeError, match="value of A must be a string"):
        resolve_env([{"A": value}])


def test_keys_must_be_strings():
    with pytest.raises(TypeError, match="must be a string"):
        resolve_env([{1: "x"}])


def test_result_is_immutable():
    result = resolve_env([{"A": "x"}])
    with pytest.raises(AttributeError):
        result.values = {}  # type: ignore[misc]
