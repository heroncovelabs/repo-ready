from __future__ import annotations

import pytest

from repo_ready.requirements_pin_auditor_c23p1 import (
    RULES,
    RequirementFinding,
    auditRequirementsPins,
)

SHA256 = "a" * 64
SHA384 = "b" * 96
SHA512 = "c" * 128


def rules(text: str) -> list[str]:
    return [finding.rule for finding in auditRequirementsPins(text)]


# --- happy paths -----------------------------------------------------------


def test_exact_pin_is_clean() -> None:
    assert auditRequirementsPins("requests==2.31.0\n") == []


def test_pin_with_hashes_is_clean() -> None:
    text = f"requests==2.31.0 --hash=sha256:{SHA256} --hash=sha512:{SHA512}\n"
    assert auditRequirementsPins(text) == []


def test_sha384_hash_is_accepted() -> None:
    assert auditRequirementsPins(f"pkg==1.0 --hash=sha384:{SHA384}") == []


def test_hash_digest_case_insensitive() -> None:
    assert auditRequirementsPins(f"pkg==1.0 --hash=sha256:{'AB' * 32}") == []


def test_hash_algorithm_case_insensitive() -> None:
    assert auditRequirementsPins(f"pkg==1.0 --hash=SHA256:{SHA256}") == []


def test_empty_text_has_no_findings() -> None:
    assert auditRequirementsPins("") == []


def test_only_blank_and_comment_lines() -> None:
    assert auditRequirementsPins("\n   \n# just a comment\n\t\n") == []


def test_extras_are_allowed() -> None:
    assert auditRequirementsPins("requests[security,socks]==2.31.0") == []


def test_extras_with_spaces_are_allowed() -> None:
    assert auditRequirementsPins("requests [socks] == 2.31.0") == []


def test_environment_marker_is_ignored() -> None:
    assert auditRequirementsPins('colorama==0.4.6 ; sys_platform == "win32"') == []


def test_marker_with_hash_is_checked() -> None:
    text = f'colorama==0.4.6 ; sys_platform == "win32" --hash=sha256:{SHA256}'
    assert auditRequirementsPins(text) == []


def test_local_and_post_versions_are_pins() -> None:
    assert auditRequirementsPins("torch==2.1.0+cpu\npkg==1.0.post1\npkg==1!2.0\n") == []


def test_inline_comment_is_stripped() -> None:
    assert auditRequirementsPins("requests==2.31.0  # http client") == []


def test_full_line_comment_with_hash_in_it_is_ignored() -> None:
    assert auditRequirementsPins("# pkg>=1.0 --hash=bogus") == []


def test_hash_in_comment_is_not_checked() -> None:
    assert auditRequirementsPins(f"pkg==1.0 # --hash=md5:zz") == []


def test_hash_stays_checked_when_not_comment() -> None:
    assert rules("pkg==1.0 --hash=md5:zz") == ["invalid_hash"]


def test_option_lines_are_skipped() -> None:
    text = "-r base.txt\n-e .\n--index-url https://example.invalid/simple\n-c constraints.txt\n"
    assert auditRequirementsPins(text) == []


def test_continuation_joins_lines() -> None:
    text = f"pkg==1.0 \\\n    --hash=sha256:{SHA256}\n"
    assert auditRequirementsPins(text) == []


def test_continuation_with_multiple_hashes() -> None:
    text = f"pkg==1.0 \\\n    --hash=sha256:{SHA256} \\\n    --hash=sha512:{SHA512}\n"
    assert auditRequirementsPins(text) == []


def test_continuation_reports_first_physical_line() -> None:
    text = "# header\npkg>=1.0 \\\n    --hash=sha256:" + SHA256 + "\n"
    findings = auditRequirementsPins(text)
    assert [(f.line, f.rule) for f in findings] == [(2, "unpinned")]


def test_crlf_line_endings() -> None:
    assert auditRequirementsPins("a==1.0\r\nb==2.0\r\n") == []


def test_line_numbers_are_one_based_and_counted_across_blank_lines() -> None:
    text = "\n\nrequests>=2.0\n"
    findings = auditRequirementsPins(text)
    assert [f.line for f in findings] == [3]


# --- unpinned requirements -------------------------------------------------


@pytest.mark.parametrize(
    "spec",
    ["requests>=2.0", "requests<3", "requests<=3", "requests>2", "requests~=2.31", "requests!=2.0"],
)
def test_non_exact_operators_are_unpinned(spec: str) -> None:
    findings = auditRequirementsPins(spec)
    assert [f.rule for f in findings] == ["unpinned"]
    assert "requests" in findings[0].message


def test_bare_name_is_unpinned() -> None:
    assert rules("requests") == ["unpinned"]


def test_arbitrary_equality_is_unpinned() -> None:
    assert rules("requests===2.31.0") == ["unpinned"]


def test_range_of_two_clauses_is_unpinned() -> None:
    assert rules("requests>=2.0,<3.0") == ["unpinned"]


def test_exact_pin_with_extra_clause_is_unpinned() -> None:
    assert rules("requests==2.31.0,!=2.31.1") == ["unpinned"]


def test_direct_url_reference_is_unpinned() -> None:
    assert rules("pkg @ https://example.invalid/pkg-1.0.tar.gz") == ["unpinned"]


def test_direct_url_without_spaces_is_unpinned() -> None:
    assert rules("pkg@https://example.invalid/pkg.zip") == ["unpinned"]


def test_unpinned_message_names_requirement() -> None:
    finding = auditRequirementsPins("Flask>=2")[0]
    assert finding == RequirementFinding(1, "unpinned", "Flask is not pinned with ==")


def test_marker_on_unpinned_requirement() -> None:
    assert rules('pkg>=1.0 ; python_version < "3.8"') == ["unpinned"]


# --- wildcard pins ---------------------------------------------------------


def test_wildcard_pin_is_reported() -> None:
    findings = auditRequirementsPins("requests==2.*")
    assert [f.rule for f in findings] == ["wildcard_pin"]
    assert "2.*" in findings[0].message


def test_wildcard_pin_with_hash_still_checks_hash() -> None:
    assert rules(f"requests==2.* --hash=sha256:{SHA256}") == ["wildcard_pin"]


# --- invalid requirements --------------------------------------------------


@pytest.mark.parametrize("line", ["==1.0", ">=1.0", "!!!", "pkg==", "pkg ==1.0 extra"])
def test_unparseable_requirement_is_invalid(line: str) -> None:
    assert "invalid_requirement" in rules(line)


def test_bad_version_characters_are_invalid() -> None:
    assert rules("pkg==1.0/evil") == ["invalid_requirement"]


def test_bad_specifier_clause_is_invalid() -> None:
    assert rules("pkg==1.0,foo") == ["invalid_requirement"]


def test_unsupported_option_is_invalid() -> None:
    assert rules("pkg==1.0 --global-option=x") == ["invalid_requirement"]


def test_hash_only_line_is_invalid() -> None:
    assert rules(f"--hash=sha256:{SHA256}") == ["invalid_requirement"]


# --- hashes ----------------------------------------------------------------


@pytest.mark.parametrize(
    "option",
    [
        "--hash=sha256:" + "a" * 63,
        "--hash=sha256:" + "a" * 65,
        "--hash=sha512:" + "a" * 64,
        "--hash=sha256:",
        "--hash=sha256:" + "g" * 64,
    ],
)
def test_bad_digest_is_invalid_hash(option: str) -> None:
    assert rules(f"pkg==1.0 {option}") == ["invalid_hash"]


@pytest.mark.parametrize("option", ["--hash=md5:" + "a" * 32, "--hash=sha1:" + "a" * 40])
def test_unsupported_algorithm_is_invalid_hash(option: str) -> None:
    assert rules(f"pkg==1.0 {option}") == ["invalid_hash"]


def test_hash_without_colon_is_reported() -> None:
    assert rules("pkg==1.0 --hash=sha256") == ["invalid_requirement"]


def test_missing_hash_is_not_reported() -> None:
    assert auditRequirementsPins("pkg==1.0") == []


def test_unpinned_and_bad_hash_both_reported_in_rule_order() -> None:
    findings = auditRequirementsPins("pkg>=1.0 --hash=md5:zz")
    assert [f.rule for f in findings] == ["unpinned", "invalid_hash"]


# --- ordering and determinism ----------------------------------------------


def test_findings_sorted_by_line() -> None:
    text = "b>=1\na>=1\n"
    assert [f.line for f in auditRequirementsPins(text)] == [1, 2]


def test_findings_are_deterministic() -> None:
    text = "a>=1\nb==1.*\nc\n--hash=zz\n"
    assert auditRequirementsPins(text) == auditRequirementsPins(text)


def test_findings_are_frozen_and_convertible() -> None:
    finding = auditRequirementsPins("pkg>=1")[0]
    with pytest.raises(AttributeError):
        finding.line = 5  # type: ignore[misc]
    assert finding.to_dict() == {
        "line": 1,
        "rule": "unpinned",
        "message": "pkg is not pinned with ==",
    }


def test_rules_constant_covers_all_rules() -> None:
    assert set(RULES) == {"invalid_requirement", "unpinned", "wildcard_pin", "invalid_hash"}


# --- invalid input ---------------------------------------------------------


@pytest.mark.parametrize("value", [None, 1, b"requests==2.0", ["requests==2.0"]])
def test_non_str_input_raises_type_error(value: object) -> None:
    with pytest.raises(TypeError, match="text must be str"):
        auditRequirementsPins(value)  # type: ignore[arg-type]
