import pytest

from repo_ready.requirements_pin_auditor import (
    ERROR,
    RULES,
    SEVERITIES,
    WARNING,
    RequirementPinFinding,
    auditRequirements,
    parseRequirementLine,
)

SHA = "a" * 64
OTHER_SHA = "b" * 64


def rules(result: dict) -> list[str]:
    return [finding.rule for finding in result["findings"]]


def test_rules_and_severities_are_ordered_constants() -> None:
    assert SEVERITIES == (ERROR, WARNING)
    assert RULES[0] == "invalid_requirement"
    assert "missing_hash" in RULES


def test_fully_pinned_and_hashed_requirements_pass() -> None:
    text = f"requests==2.31.0 --hash=sha256:{SHA}\nflask==3.0.0 --hash=sha256:{SHA} --hash=sha256:{OTHER_SHA}\n"
    result = auditRequirements(text)
    assert result["findings"] == []
    assert result["summary"] == {
        "requirements": 2,
        "pinned": 2,
        "hashed": 2,
        "findings": 0,
        "error": 0,
        "warning": 0,
        "ok": True,
    }


def test_pinned_without_hash_is_a_warning() -> None:
    result = auditRequirements("requests==2.31.0\n")
    assert rules(result) == ["missing_hash"]
    finding = result["findings"][0]
    assert isinstance(finding, RequirementPinFinding)
    assert finding.severity == WARNING
    assert finding.line == 1
    assert finding.requirement == "requests==2.31.0"
    assert result["summary"]["ok"] is True
    assert result["summary"]["warning"] == 1


def test_unpinned_requirement_is_an_error() -> None:
    result = auditRequirements("requests\n")
    assert rules(result) == ["unpinned"]
    assert result["findings"][0].severity == ERROR
    assert result["summary"]["ok"] is False
    assert result["summary"]["pinned"] == 0


@pytest.mark.parametrize("specifier", [">=1.0", "<=1.0", "~=1.0", "!=1.0", "<1.0", ">1.0", "===1.0", "==1.*"])
def test_non_exact_specifiers_are_rejected(specifier: str) -> None:
    result = auditRequirements(f"pkg{specifier}\n")
    assert rules(result) == ["range_specifier"]
    assert result["summary"]["ok"] is False


def test_multiple_pins_are_rejected() -> None:
    result = auditRequirements("pkg==1.0,==2.0\n")
    assert rules(result) == ["multiple_pins"]
    assert result["summary"]["ok"] is False


def test_range_with_hash_reports_only_the_specifier() -> None:
    result = auditRequirements(f"pkg>=1.0 --hash=sha256:{SHA}\n")
    assert rules(result) == ["range_specifier"]


def test_invalid_hash_is_an_error() -> None:
    result = auditRequirements("pkg==1.0 --hash=sha256:deadbeef\n")
    assert rules(result) == ["invalid_hash"]
    assert result["summary"]["ok"] is False
    assert result["summary"]["hashed"] == 0


def test_invalid_hash_algorithm_is_an_error() -> None:
    result = auditRequirements(f"pkg==1.0 --hash=md5:{SHA}\n")
    assert rules(result) == ["invalid_hash"]


@pytest.mark.parametrize("line", ["==1.0", "pkg @ https://example.com/pkg.whl", "pkg==1.0 extra", "pkg==1.0,>=2.0 junk"])
def test_malformed_lines_are_invalid_requirements(line: str) -> None:
    result = auditRequirements(f"{line}\n")
    assert rules(result) == ["invalid_requirement"]
    assert result["summary"]["ok"] is False


def test_comments_blank_lines_and_options_are_skipped() -> None:
    text = "\n".join(
        [
            "# a comment",
            "",
            "   ",
            "-r other.txt",
            "--index-url https://example.com/simple",
            "--require-hashes",
            "-e .",
            "pkg==1.0  # inline comment",
        ]
    )
    result = auditRequirements(text)
    assert result["summary"]["requirements"] == 1
    assert rules(result) == ["missing_hash"]
    assert result["findings"][0].line == 8


def test_line_continuation_joins_hashes() -> None:
    text = f"pkg==1.0 \\\n    --hash=sha256:{SHA}\n"
    result = auditRequirements(text)
    assert result["findings"] == []
    assert result["summary"]["hashed"] == 1


def test_extras_and_markers_are_accepted() -> None:
    text = f'pkg[extra1,extra2]==1.0 ; python_version < "3.11" --hash=sha256:{SHA}\n'
    result = auditRequirements(text)
    assert result["findings"] == []
    parsed = parseRequirementLine(f'pkg[extra1,extra2]==1.0 ; python_version < "3.11" --hash=sha256:{SHA}')
    assert parsed.name == "pkg"
    assert parsed.extras == ("extra1", "extra2")
    assert parsed.specifiers == (("==", "1.0"),)
    assert parsed.hashes == (f"sha256:{SHA}",)
    assert parsed.marker == 'python_version < "3.11"'
    assert parsed.pinned is True


def test_parse_requirement_line_rejects_empty_and_url() -> None:
    with pytest.raises(ValueError):
        parseRequirementLine("   ")
    with pytest.raises(ValueError):
        parseRequirementLine("pkg @ https://example.com/pkg.whl")


def test_findings_are_sorted_by_line_then_rule() -> None:
    text = "b==1.0\nc>=2.0\na\n"
    result = auditRequirements(text)
    assert [(f.line, f.rule) for f in result["findings"]] == [
        (1, "missing_hash"),
        (2, "range_specifier"),
        (3, "unpinned"),
    ]
    assert result["summary"]["requirements"] == 3
    assert result["summary"]["pinned"] == 1


def test_empty_text_is_clean() -> None:
    result = auditRequirements("")
    assert result["findings"] == []
    assert result["summary"]["requirements"] == 0
    assert result["summary"]["ok"] is True


def test_finding_to_dict_is_deterministic() -> None:
    finding = RequirementPinFinding(3, "pkg", "unpinned", ERROR, "msg")
    assert finding.to_dict() == {
        "line": 3,
        "requirement": "pkg",
        "rule": "unpinned",
        "severity": ERROR,
        "message": "msg",
    }


def test_non_string_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        auditRequirements(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        auditRequirements(b"pkg==1.0")  # type: ignore[arg-type]
