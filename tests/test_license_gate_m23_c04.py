from __future__ import annotations

import pytest

from repo_ready.license_gate_m23_c04 import (
    MAX_DEPTH,
    MAX_LENGTH,
    Component,
    LicenseExpressionError,
    Policy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = Policy(
    allow=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "GPL-2.0-only"],
    copyleft_review=["MPL-2.0", "LGPL-2.1-only"],
)


def term(name, or_later=False, exception=None):
    return ("LICENSE", name, or_later, exception)


def test_and_binds_tighter_than_or():
    assert parse_expression("A OR B AND C") == ("OR", term("A"), ("AND", term("B"), term("C")))
    assert parse_expression("(A OR B) AND C") == ("AND", ("OR", term("A"), term("B")), term("C"))


def test_nested_parentheses_and_with():
    assert parse_expression("((a or (B+ with E)) and C)") == (
        "AND",
        ("OR", term("a"), term("B", True, "E")),
        term("C"),
    )


@pytest.mark.parametrize(
    "expression",
    [
        "LicenseRef-x.1",
        "DocumentRef-d:LicenseRef-x",
        "MIT WITH AdditionRef-y",
        "MIT WITH DocumentRef-d:AdditionRef-y",
        "MIT\tAND\r\nISC",
        "(MIT)AND(ISC)",
    ],
)
def test_full_format_accepted(expression):
    assert parse_expression(expression)


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "  \n",
        "()",
        "(MIT",
        "MIT)",
        "(MIT ISC)",
        "MIT ISC",
        "MIT AND",
        "OR MIT",
        "MIT AND AND ISC",
        "MIT XOR ISC",
        "MIT And ISC",
        "MIT && ISC",
        "MIT WITH",
        "MIT WITH (E)",
        "MIT WITH E WITH F",
        "(MIT) WITH E",
        "MIT WITH E+",
        "MIT WITH LicenseRef-x",
        "AdditionRef-x",
        "LicenseRef-x+",
        "LicenseRef-",
        "DocumentRef-d",
        "DocumentRef-d:MIT",
        "MIT +",
        "MIT++",
        "+",
        "GPL_2",
        "MIT\u00a0AND ISC",
        "NONE",
        "NOASSERTION",
    ],
)
def test_malformed_expressions_fail_closed(expression):
    with pytest.raises(LicenseExpressionError):
        parse_expression(expression)


@pytest.mark.parametrize(
    "expression",
    [
        "LicenseRef-\u212a",  # Kelvin sign
        "LicenseRef-\u017f",  # long s
        "Licen\u017feRef-x",
        "DocumentRef-\u212a:LicenseRef-x",
        "MIT WITH AdditionRef-\u212a",
        "MIT WITH DocumentRef-\u017f:AdditionRef-x",
        "\u212a",
        "MIT WITH \u017f",
    ],
)
def test_non_ascii_identifiers_rejected(expression):
    policy = Policy(allow=["MIT", "LicenseRef-k", "LicenseRef-s"])
    with pytest.raises(LicenseExpressionError):
        evaluate_expression(expression, policy)
    with pytest.raises(LicenseExpressionError):
        Policy(allow=[expression])
    with pytest.raises(LicenseExpressionError):
        Component("a", expression)


def test_length_limit():
    assert parse_expression("a" * MAX_LENGTH)
    with pytest.raises(LicenseExpressionError):
        parse_expression("a" * (MAX_LENGTH + 1))


def test_depth_limit():
    assert parse_expression("(" * MAX_DEPTH + "MIT" + ")" * MAX_DEPTH) == term("MIT")
    with pytest.raises(LicenseExpressionError):
        parse_expression("(" * (MAX_DEPTH + 1) + "MIT" + ")" * (MAX_DEPTH + 1))


@pytest.mark.parametrize("value", [None, 1, b"MIT"])
def test_wrong_expression_type(value):
    with pytest.raises(TypeError):
        parse_expression(value)
    with pytest.raises(TypeError):
        evaluate_expression(value, POLICY)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("mit", "allow"),
        ("MPL-2.0", "review"),
        ("AGPL-3.0-only", "deny"),
        ("Unknown-1.0", "deny"),
        ("MIT OR AGPL-3.0-only AND Apache-2.0", "allow"),
        ("(MIT OR AGPL-3.0-only) AND MPL-2.0", "review"),
        ("MIT AND (MPL-2.0 OR AGPL-3.0-only)", "review"),
        ("MIT AND AGPL-3.0-only", "deny"),
        ("GPL-2.0-only", "deny"),
        ("GPL-2.0-only WITH Classpath-exception-2.0", "allow"),
        ("GPL-2.0-only WITH Other-exception", "deny"),
        ("GPL-2.0-only+ WITH Classpath-exception-2.0", "allow"),
        ("MIT+", "allow"),
        ("MPL-2.0 WITH Some-exception", "review"),
    ],
)
def test_evaluate_expression(expression, expected):
    assert evaluate_expression(expression, POLICY) == expected


def test_list_precedence_and_specific_entries():
    assert evaluate_expression("X", Policy(allow=["X"], deny=["x"])) == "deny"
    assert evaluate_expression("X", Policy(allow=["X"], copyleft_review=["X"])) == "review"
    assert evaluate_expression("X", Policy(allow=["X+"])) == "deny"
    assert evaluate_expression("X+", Policy(allow=["X+"], deny=["X"])) == "allow"


@pytest.mark.parametrize(
    ("licenses", "status"),
    [
        (["MIT"], "pass"),
        (["MIT", "MPL-2.0"], "review"),
        (["MPL-2.0", "AGPL-3.0-only", "MIT"], "fail"),
    ],
)
def test_inventory_status(licenses, status):
    components = [Component(f"pkg{i}", text) for i, text in enumerate(licenses)]
    report = evaluate_inventory(components, POLICY)
    assert report.status == status
    assert report.passed is (status == "pass")
    assert [c.name for c in report.components] == [c.name for c in components]


def test_per_component_reasons():
    report = evaluate_inventory((Component("a", "MIT OR Foo OR MIT", "1.0"),), POLICY)
    (result,) = report.components
    assert (result.name, result.version, result.decision) == ("a", "1.0", "allow")
    assert result.reasons == (
        "MIT: allow (on allowlist)",
        "Foo: deny (not on any policy list)",
    )


@pytest.mark.parametrize("field", ["allow", "deny", "copyleft_review"])
@pytest.mark.parametrize(
    ("value", "error"),
    [
        ("MIT", TypeError),
        (None, TypeError),
        ([1], TypeError),
        ([""], LicenseExpressionError),
        (["MIT XOR ISC"], LicenseExpressionError),
        (["MIT OR ISC"], ValueError),
    ],
)
def test_invalid_policy(field, value, error):
    with pytest.raises(error):
        Policy(**{field: value})


def test_empty_policy_rejected():
    with pytest.raises(ValueError):
        Policy()


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"name": 1}, TypeError),
        ({"license": None}, TypeError),
        ({"version": 1}, TypeError),
        ({"name": ""}, ValueError),
        ({"name": " a"}, ValueError),
        ({"name": "a\nb"}, ValueError),
        ({"version": "1 "}, ValueError),
        ({"version": "1\x00"}, ValueError),
        ({"license": ""}, LicenseExpressionError),
        ({"license": "MIT AND"}, LicenseExpressionError),
    ],
)
def test_invalid_component(kwargs, error):
    with pytest.raises(error):
        Component(**{"name": "a", "license": "MIT", **kwargs})


@pytest.mark.parametrize(
    ("components", "policy", "error"),
    [
        ([], POLICY, ValueError),
        ((), POLICY, ValueError),
        (None, POLICY, TypeError),
        ("a", POLICY, TypeError),
        ([{"name": "a"}], POLICY, TypeError),
        ([Component("a", "MIT")], None, TypeError),
    ],
)
def test_invalid_inventory_arguments(components, policy, error):
    with pytest.raises(error):
        evaluate_inventory(components, policy)


def test_evaluate_expression_requires_policy():
    with pytest.raises(TypeError):
        evaluate_expression("MIT", {"allow": ["MIT"]})
