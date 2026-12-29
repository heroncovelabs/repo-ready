"""Unit tests for repo_ready.d29a_semver_bump_244."""

from __future__ import annotations

import pytest

from repo_ready.d29a_semver_bump_244 import (
    BumpLevel,
    CommitInfo,
    InvalidVersionError,
    MalformedCommitError,
    SemverBumpError,
    Version,
    classify_commits,
    determine_bump,
    next_version,
    parse_commit,
    parse_version,
)


# --- parse_version ---------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0.0.0", Version(0, 0, 0)),
        ("1.2.3", Version(1, 2, 3)),
        ("10.20.30", Version(10, 20, 30)),
        ("1.0.0-alpha", Version(1, 0, 0, ("alpha",))),
        ("1.0.0-alpha.1", Version(1, 0, 0, ("alpha", "1"))),
        ("1.0.0-0.3.7", Version(1, 0, 0, ("0", "3", "7"))),
        ("1.0.0-x.7.z.92", Version(1, 0, 0, ("x", "7", "z", "92"))),
        ("1.0.0-rc-1", Version(1, 0, 0, ("rc-1",))),
        ("1.0.0+build.5", Version(1, 0, 0, (), ("build", "5"))),
        ("1.0.0-rc.1+exp.sha.5114f85", Version(1, 0, 0, ("rc", "1"), ("exp", "sha", "5114f85"))),
    ],
)
def test_parse_version_valid(text: str, expected: Version) -> None:
    assert parse_version(text) == expected


def test_version_str_round_trip() -> None:
    for text in ("0.0.0", "1.2.3-rc.1", "1.2.3+meta", "1.2.3-rc.1+meta.2"):
        assert str(parse_version(text)) == text


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1",
        "1.2",
        "1.2.3.4",
        "v1.2.3",
        " 1.2.3",
        "1.2.3 ",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "1.2.3-01",
        "1.2.3-",
        "1.2.3-a..b",
        "1.2.3-a.",
        "1.2.3+",
        "1.2.3+a..b",
        "-1.2.3",
        "1.2.3\n",
        "1.2.x",
        "a.b.c",
    ],
)
def test_parse_version_invalid(text: str) -> None:
    with pytest.raises(InvalidVersionError):
        parse_version(text)


def test_parse_version_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        parse_version(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_version(123)  # type: ignore[arg-type]


def test_errors_are_value_errors() -> None:
    assert issubclass(InvalidVersionError, SemverBumpError)
    assert issubclass(MalformedCommitError, SemverBumpError)
    assert issubclass(SemverBumpError, ValueError)


# --- Version dataclass -----------------------------------------------------


def test_version_is_frozen() -> None:
    version = Version(1, 0, 0)
    with pytest.raises(AttributeError):
        version.major = 2  # type: ignore[misc]


def test_version_core_property() -> None:
    assert Version(1, 2, 3, ("rc", "1")).core == (1, 2, 3)


def test_version_rejects_negative_components() -> None:
    with pytest.raises(InvalidVersionError):
        Version(-1, 0, 0)
    with pytest.raises(InvalidVersionError):
        Version(0, -1, 0)
    with pytest.raises(InvalidVersionError):
        Version(0, 0, -1)


def test_version_rejects_bool_and_float_components() -> None:
    with pytest.raises(TypeError):
        Version(True, 0, 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Version(1.0, 0, 0)  # type: ignore[arg-type]


def test_version_rejects_bad_identifier_containers() -> None:
    with pytest.raises(TypeError):
        Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Version(1, 0, 0, (1,))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Version(1, 0, 0, (), "build")  # type: ignore[arg-type]


def test_large_components_are_supported() -> None:
    big = 10**30
    assert str(next_version(f"{big}.0.0", ["feat: x"])) == f"{big}.1.0"


# --- parse_commit ----------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "level", "breaking"),
    [
        ("feat: add thing", BumpLevel.MINOR, False),
        ("feat(api): add thing", BumpLevel.MINOR, False),
        ("fix: repair", BumpLevel.PATCH, False),
        ("fix(core)!: drop old path", BumpLevel.MAJOR, True),
        ("perf: faster", BumpLevel.PATCH, False),
        ("feat!: rewrite", BumpLevel.MAJOR, True),
        ("docs: readme", BumpLevel.NONE, False),
        ("chore: deps", BumpLevel.NONE, False),
        ("refactor: names", BumpLevel.NONE, False),
        ("revert: undo", BumpLevel.NONE, False),
        ("docs!: breaking docs layout", BumpLevel.MAJOR, True),
    ],
)
def test_parse_commit_levels(message: str, level: BumpLevel, breaking: bool) -> None:
    info = parse_commit(message)
    assert info.level is level
    assert info.breaking is breaking


def test_parse_commit_fields() -> None:
    info = parse_commit("feat(api): add thing")
    assert info == CommitInfo(
        type="feat",
        scope="api",
        description="add thing",
        breaking=False,
        level=BumpLevel.MINOR,
    )


def test_parse_commit_without_scope_has_none_scope() -> None:
    assert parse_commit("fix: x").scope is None


def test_breaking_footer_in_body_marks_major() -> None:
    message = "feat: change\n\nDetails here.\nBREAKING CHANGE: removed foo"
    info = parse_commit(message)
    assert info.breaking is True
    assert info.level is BumpLevel.MAJOR


def test_breaking_hyphen_footer_marks_major() -> None:
    info = parse_commit("fix: x\n\nBREAKING-CHANGE: y")
    assert info.level is BumpLevel.MAJOR


def test_breaking_footer_must_be_at_line_start_of_body() -> None:
    info = parse_commit("fix: x\n\nmentions BREAKING CHANGE: inline")
    assert info.breaking is False
    assert info.level is BumpLevel.PATCH


def test_only_first_line_is_title() -> None:
    info = parse_commit("fix: x\nfeat: not a title")
    assert info.type == "fix"
    assert info.level is BumpLevel.PATCH


def test_surrounding_whitespace_is_ignored() -> None:
    assert parse_commit("  feat: x  \n").level is BumpLevel.MINOR


@pytest.mark.parametrize(
    "message",
    [
        "",
        "   ",
        "\n\n",
        "no colon here",
        "feat:missing space",
        "feat:",
        "feat: ",
        "Feat: capitalised type",
        "FEAT: upper",
        "feat(): empty scope",
        "feat(a)(b): double scope",
        "1feat: digits",
        "feat-x: hyphen",
        ": no type",
        "feat(scope: unclosed",
    ],
)
def test_parse_commit_malformed(message: str) -> None:
    with pytest.raises(MalformedCommitError):
        parse_commit(message)


def test_parse_commit_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        parse_commit(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_commit(b"feat: x")  # type: ignore[arg-type]


def test_commit_info_is_frozen() -> None:
    info = parse_commit("fix: x")
    with pytest.raises(AttributeError):
        info.level = BumpLevel.MAJOR  # type: ignore[misc]


# --- classify_commits / determine_bump ------------------------------------


def test_classify_commits_orders_deterministically() -> None:
    messages = [
        "docs: z",
        "fix: b",
        "feat(zeta): y",
        "fix!: breaking",
        "feat(alpha): x",
        "fix: a",
    ]
    result = classify_commits(messages)
    assert [(c.level, c.type, c.scope, c.description) for c in result] == [
        (BumpLevel.MAJOR, "fix", None, "breaking"),
        (BumpLevel.MINOR, "feat", "alpha", "x"),
        (BumpLevel.MINOR, "feat", "zeta", "y"),
        (BumpLevel.PATCH, "fix", None, "a"),
        (BumpLevel.PATCH, "fix", None, "b"),
        (BumpLevel.NONE, "docs", None, "z"),
    ]


def test_classify_commits_order_is_independent_of_input_order() -> None:
    messages = ["fix: b", "feat: a", "docs: c"]
    assert classify_commits(messages) == classify_commits(list(reversed(messages)))


def test_classify_commits_returns_tuple() -> None:
    assert classify_commits([]) == ()
    assert isinstance(classify_commits(["fix: x"]), tuple)


def test_classify_commits_accepts_generator() -> None:
    assert len(classify_commits(m for m in ["fix: a", "feat: b"])) == 2


def test_classify_commits_rejects_bare_string() -> None:
    with pytest.raises(TypeError):
        classify_commits("fix: x")  # type: ignore[arg-type]


def test_classify_commits_propagates_malformed() -> None:
    with pytest.raises(MalformedCommitError):
        classify_commits(["fix: ok", "nonsense"])


def test_determine_bump_empty_is_none() -> None:
    assert determine_bump([]) is BumpLevel.NONE


def test_determine_bump_only_non_releasing_types_is_none() -> None:
    assert determine_bump(["docs: a", "chore: b", "ci: c"]) is BumpLevel.NONE


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        (["fix: a"], BumpLevel.PATCH),
        (["fix: a", "feat: b"], BumpLevel.MINOR),
        (["fix: a", "feat: b", "feat!: c"], BumpLevel.MAJOR),
        (["docs: a", "perf: b"], BumpLevel.PATCH),
    ],
)
def test_determine_bump_takes_max(messages: list[str], expected: BumpLevel) -> None:
    assert determine_bump(messages) is expected


def test_bump_level_ordering() -> None:
    assert BumpLevel.NONE < BumpLevel.PATCH < BumpLevel.MINOR < BumpLevel.MAJOR


# --- next_version: stable -------------------------------------------------


@pytest.mark.parametrize(
    ("current", "messages", "expected"),
    [
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["perf: a"], "1.2.4"),
        ("1.2.3", ["feat: a", "fix: b"], "1.3.0"),
        ("1.2.3", ["feat!: a", "feat: b"], "2.0.0"),
        ("1.2.3", ["fix: a\n\nBREAKING CHANGE: x"], "2.0.0"),
        ("0.1.0", ["feat!: a"], "1.0.0"),
        ("0.1.0", ["feat: a"], "0.2.0"),
        ("0.0.1", ["fix: a"], "0.0.2"),
        ("1.2.3", ["docs: a"], "1.2.3"),
        ("1.2.3", [], "1.2.3"),
        ("1.2.3+build.9", ["fix: a"], "1.2.4"),
        ("1.2.3-rc.1", ["fix: a"], "1.2.3"),
        ("1.2.3-rc.1", [], "1.2.3"),
        ("1.2.3-rc.1", ["feat: a"], "1.3.0"),
        ("1.0.0-rc.1", ["feat!: a"], "2.0.0"),
        ("1.2.9", ["fix: a"], "1.2.10"),
        ("1.9.9", ["feat: a"], "1.10.0"),
    ],
)
def test_next_version_stable(current: str, messages: list[str], expected: str) -> None:
    assert str(next_version(current, messages)) == expected


def test_next_version_accepts_version_object() -> None:
    result = next_version(Version(1, 2, 3), ["feat: a"])
    assert result == Version(1, 3, 0)


def test_next_version_returns_version_instance() -> None:
    assert isinstance(next_version("1.0.0", ["fix: a"]), Version)


def test_next_version_drops_build_metadata() -> None:
    assert next_version("1.0.0+meta", []).build == ()


def test_next_version_accepts_generator_messages() -> None:
    assert str(next_version("1.0.0", (m for m in ["fix: a"]))) == "1.0.1"


def test_next_version_rejects_bare_string_messages() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", "fix: a")  # type: ignore[arg-type]


def test_next_version_rejects_malformed_messages() -> None:
    with pytest.raises(MalformedCommitError):
        next_version("1.0.0", ["bogus"])


def test_next_version_rejects_invalid_current() -> None:
    with pytest.raises(InvalidVersionError):
        next_version("1.0", ["fix: a"])


def test_next_version_rejects_wrong_current_type() -> None:
    with pytest.raises(TypeError):
        next_version(None, ["fix: a"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        next_version((1, 0, 0), ["fix: a"])  # type: ignore[arg-type]


# --- next_version: prerelease ---------------------------------------------


@pytest.mark.parametrize(
    ("current", "messages", "label", "expected"),
    [
        ("1.2.3", ["feat: a"], "rc", "1.3.0-rc.1"),
        ("1.2.3", ["fix: a"], "alpha", "1.2.4-alpha.1"),
        ("1.2.3", ["feat!: a"], "beta", "2.0.0-beta.1"),
        ("1.2.3", [], "rc", "1.2.3-rc.1"),
        ("1.2.3", ["docs: a"], "rc", "1.2.3-rc.1"),
        ("1.3.0-rc.1", ["fix: a"], "rc", "1.3.0-rc.2"),
        ("1.3.0-rc.1", [], "rc", "1.3.0-rc.2"),
        ("1.3.0-rc.9", ["fix: a"], "rc", "1.3.0-rc.10"),
        ("1.3.0-rc.1", ["feat: a"], "rc", "1.4.0-rc.1"),
        ("1.3.0-rc.1", ["fix: a"], "beta", "1.3.0-beta.1"),
        ("1.3.0-rc.1", ["fix: a"], None, "1.3.0"),
        ("1.3.0-rc.1", ["feat: a"], None, "1.4.0"),
        ("1.3.0-rc.1", ["feat: a"], "rc.2", None),
    ],
)
def test_next_version_prerelease(
    current: str, messages: list[str], label: str | None, expected: str | None
) -> None:
    if expected is None:
        with pytest.raises(SemverBumpError):
            next_version(current, messages, prerelease=label)
        return
    assert str(next_version(current, messages, prerelease=label)) == expected


def test_prerelease_none_drops_prerelease_for_release() -> None:
    assert str(next_version("2.0.0-rc.3", [])) == "2.0.0"


def test_prerelease_label_with_numeric_counter_restarts() -> None:
    # A different label on a prerelease core restarts the counter.
    assert str(next_version("1.0.0-beta.4", ["fix: a"], prerelease="rc")) == "1.0.0-rc.1"


@pytest.mark.parametrize("label", ["", "rc.1", "1", "01", "rc!", "rc 1", "a..b", "rc+x"])
def test_next_version_rejects_invalid_prerelease_label(label: str) -> None:
    with pytest.raises(SemverBumpError):
        next_version("1.0.0", ["fix: a"], prerelease=label)


def test_next_version_rejects_non_str_prerelease() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]


def test_next_version_prerelease_is_keyword_only() -> None:
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], "rc")  # type: ignore[misc]
