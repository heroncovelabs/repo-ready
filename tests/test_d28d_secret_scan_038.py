import dataclasses
import string

import pytest

from repo_ready.d28d_secret_scan_038 import (
    DEFAULT_PATTERNS,
    REDACTION_MASK,
    Finding,
    LineReport,
    SecretScanError,
    TokenPattern,
    scan_lines,
    shannon_entropy,
)

# Credential-shaped values are assembled at runtime so no literal appears in source.
AWS_KEY = "AKIA" + string.ascii_uppercase[:16]
GITHUB_TOKEN = "ghp_" + string.ascii_letters[:36]
HIGH_ENTROPY = string.ascii_letters[10:50]


class TestHappyPath:
    def test_detects_prefixed_token_with_redacted_line(self) -> None:
        reports = scan_lines(["safe line", f"key = {AWS_KEY} # prod"])
        assert reports == (
            LineReport(
                line_number=2,
                redacted_line=f"key = AKIA{REDACTION_MASK} # prod",
                findings=(Finding(2, 7, "aws_access_key", "AKIA" + REDACTION_MASK),),
            ),
        )

    def test_entropy_only_pattern_redacts_whole_token(self) -> None:
        (report,) = scan_lines([f"token:{HIGH_ENTROPY}"])
        assert report.findings == (Finding(1, 7, "high_entropy", REDACTION_MASK),)
        assert report.redacted_line == f"token:{REDACTION_MASK}"

    def test_multiple_findings_ordered_by_column(self) -> None:
        (report,) = scan_lines([f"{HIGH_ENTROPY} {AWS_KEY}"])
        assert [(f.column, f.pattern) for f in report.findings] == [
            (1, "high_entropy"),
            (len(HIGH_ENTROPY) + 2, "aws_access_key"),
        ]
        assert report.redacted_line == f"{REDACTION_MASK} AKIA{REDACTION_MASK}"

    def test_reports_only_lines_with_findings_in_line_order(self) -> None:
        lines = ["nothing", AWS_KEY, "", "still nothing", GITHUB_TOKEN]
        assert [r.line_number for r in scan_lines(lines)] == [2, 5]

    def test_longest_prefix_wins_over_entropy_rule(self) -> None:
        matching = {p.name for p in DEFAULT_PATTERNS if p.matches(GITHUB_TOKEN)}
        assert matching == {"github_token", "high_entropy"}
        (report,) = scan_lines([GITHUB_TOKEN])
        assert [f.pattern for f in report.findings] == ["github_token"]

    def test_equal_prefix_ties_broken_by_name(self) -> None:
        patterns = [TokenPattern("zeta", "tok_", 8, 0.0), TokenPattern("alpha", "tok_", 8, 0.0)]
        (report,) = scan_lines(["tok_aaaa"], patterns)
        assert report.findings[0].pattern == "alpha"

    def test_raw_secret_never_in_report(self) -> None:
        reports = scan_lines([f"a={AWS_KEY}", f"b={GITHUB_TOKEN}", f"c={HIGH_ENTROPY}"])
        assert len(reports) == 3
        for report in reports:
            text = repr(report)
            for secret in (AWS_KEY, GITHUB_TOKEN, HIGH_ENTROPY):
                assert secret not in text

    def test_token_boundaries_split_on_punctuation(self) -> None:
        (report,) = scan_lines([f'"{AWS_KEY}",'])
        assert report.redacted_line == f'"AKIA{REDACTION_MASK}",'
        assert report.findings[0].column == 2


class TestAllowlist:
    def test_allowlisted_fixture_is_skipped(self) -> None:
        assert scan_lines([AWS_KEY], allowlist={AWS_KEY}) == ()

    def test_allowlist_is_exact_match_only(self) -> None:
        other = "AKIA" + string.ascii_uppercase[1:17]
        (report,) = scan_lines([f"{AWS_KEY} {other}"], allowlist=[AWS_KEY])
        assert report.findings == (Finding(1, 22, "aws_access_key", "AKIA" + REDACTION_MASK),)
        assert report.redacted_line == f"{AWS_KEY} AKIA{REDACTION_MASK}"

    def test_allowlist_accepts_any_iterable(self) -> None:
        assert scan_lines([AWS_KEY], allowlist=(t for t in [AWS_KEY])) == ()


class TestEdgeCases:
    def test_empty_inputs(self) -> None:
        assert scan_lines([]) == ()
        assert scan_lines(["", "   "]) == ()

    def test_low_entropy_prefixed_token_ignored(self) -> None:
        assert scan_lines(["AKIA" + "A" * 16]) == ()

    def test_min_length_boundary(self) -> None:
        pattern = TokenPattern("p", "k_", 6, 0.0)
        assert [r.line_number for r in scan_lines(["k_abc", "k_abcd"], [pattern])] == [2]

    def test_entropy_boundary_is_inclusive(self) -> None:
        pattern = TokenPattern("p", "k_", 4, 1.0)
        assert pattern.matches("k_ab")
        assert not pattern.matches("k_aa")

    def test_shannon_entropy(self) -> None:
        assert shannon_entropy("") == 0.0
        assert shannon_entropy("aaaa") == 0.0
        assert shannon_entropy("ab") == 1.0
        assert shannon_entropy("abcd") == 2.0

    def test_deterministic_regardless_of_pattern_order(self) -> None:
        lines = [f"{GITHUB_TOKEN} {AWS_KEY}", HIGH_ENTROPY]
        first = scan_lines(lines)
        assert first == scan_lines(lines)
        assert first == scan_lines(lines, tuple(reversed(DEFAULT_PATTERNS)))

    def test_results_are_frozen(self) -> None:
        (report,) = scan_lines([AWS_KEY])
        with pytest.raises(dataclasses.FrozenInstanceError):
            report.line_number = 3  # type: ignore[misc]
        with pytest.raises(dataclasses.FrozenInstanceError):
            report.findings[0].preview = AWS_KEY  # type: ignore[misc]


class TestInvalidInput:
    @pytest.mark.parametrize("lines", ["single string", b"bytes", None, 42, {"a"}])
    def test_lines_must_be_sequence(self, lines: object) -> None:
        with pytest.raises(SecretScanError, match="lines must be a sequence"):
            scan_lines(lines)  # type: ignore[arg-type]

    def test_non_string_line(self) -> None:
        with pytest.raises(SecretScanError, match="line 2 is not a string"):
            scan_lines(["ok", None])  # type: ignore[list-item]

    @pytest.mark.parametrize("bad", [f"{AWS_KEY}\n", f"a\r{AWS_KEY}"])
    def test_line_terminator_rejected_without_leaking(self, bad: str) -> None:
        with pytest.raises(SecretScanError, match="line 1 contains a line terminator") as ctx:
            scan_lines([bad])
        assert AWS_KEY not in str(ctx.value)

    @pytest.mark.parametrize("patterns", [[], "p", None, [object()]])
    def test_invalid_pattern_collection(self, patterns: object) -> None:
        with pytest.raises(SecretScanError, match="pattern"):
            scan_lines(["x"], patterns)  # type: ignore[arg-type]

    def test_duplicate_pattern_names(self) -> None:
        patterns = [TokenPattern("p", "a", 2, 0.0), TokenPattern("p", "b", 2, 0.0)]
        with pytest.raises(SecretScanError, match="unique"):
            scan_lines(["x"], patterns)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"name": ""}, "lowercase identifier"),
            ({"name": "Bad Name"}, "lowercase identifier"),
            ({"name": 1}, "lowercase identifier"),
            ({"prefix": "a b"}, "token characters"),
            ({"prefix": None}, "token characters"),
            ({"min_length": 2.5}, "must be an int"),
            ({"min_length": True}, "must be an int"),
            ({"min_length": 2}, "exceed the prefix length"),
            ({"prefix": "", "min_length": 0}, "exceed the prefix length"),
            ({"min_entropy": "1"}, "must be a number"),
            ({"min_entropy": False}, "must be a number"),
            ({"min_entropy": -0.1}, "finite and >= 0"),
            ({"min_entropy": float("nan")}, "finite and >= 0"),
            ({"min_entropy": float("inf")}, "finite and >= 0"),
        ],
    )
    def test_invalid_token_pattern(self, kwargs: dict, message: str) -> None:
        fields = {"name": "p", "prefix": "ab", "min_length": 4, "min_entropy": 1.0, **kwargs}
        with pytest.raises(SecretScanError, match=message):
            TokenPattern(**fields)

    @pytest.mark.parametrize("allowlist", ["token", b"token", None, 5])
    def test_allowlist_must_be_iterable_of_tokens(self, allowlist: object) -> None:
        with pytest.raises(SecretScanError, match="allowlist must be an iterable"):
            scan_lines(["x"], allowlist=allowlist)  # type: ignore[arg-type]

    @pytest.mark.parametrize("entry", ["", "has space", 7, ["nested"]])
    def test_allowlist_entries_must_be_tokens(self, entry: object) -> None:
        with pytest.raises(SecretScanError, match="allowlist entries"):
            scan_lines(["x"], allowlist=[entry])  # type: ignore[list-item]

    def test_error_is_value_error(self) -> None:
        assert issubclass(SecretScanError, ValueError)
