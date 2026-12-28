"""Deterministic tests for repo_ready.d28f_semver_bump_034."""

from __future__ import annotations

import dataclasses
import itertools

import pytest

from repo_ready.d28f_semver_bump_034 import (
    BumpLevel,
    BumpPlan,
    CommitParseError,
    ConventionalCommit,
    InvalidVersionError,
    SemverBumpError,
    Version,
    bump_level_for,
    bump_version,
    parse_commit_title,
    parse_version,
    semver_bump,
)


# --- parse_version -----------------------------------------------------------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("0.0.0", Version(0, 0, 0)),
        ("1.2.3", Version(1, 2, 3)),
        ("10.20.30", Version(10, 20, 30)),
        ("1.0.0-alpha", Version(1, 0, 0, ("alpha",))),
        ("1.0.0-alpha.1", Version(1, 0, 0, ("alpha", "1"))),
        ("1.0.0-0.3.7", Version(1, 0, 0, ("0", "3", "7"))),
        ("1.0.0-x.7.z.92", Version(1, 0, 0, ("x", "7", "z", "92"))),
        ("1.0.0+build.5", Version(1, 0, 0, (), ("build", "5"))),
        ("1.0.0-rc.1+exp.sha.5114f85", Version(1, 0, 0, ("rc", "1"), ("exp", "sha", "5114f85"))),
    ],
)
def test_parse_version_accepts_semver(text: str, expected: Version) -> None:
    assert parse_version(text) == expected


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
        "1.2.3\n",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "1.2.3-",
        "1.2.3-01",
        "1.2.3-alpha..1",
        "1.2.3-alpha_1",
        "1.2.3+",
        "1.2.3+build..1",
        "1.-2.3",
        "a.b.c",
    ],
)
def test_parse_version_rejects_malformed(text: str) -> None:
    with pytest.raises(InvalidVersionError):
        parse_version(text)


def test_parse_version_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        parse_version(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_version(b"1.2.3")  # type: ignore[arg-type]


def test_parse_version_handles_large_components() -> None:
    big = 10**30
    version = parse_version(f"{big}.0.0")
    assert version.major == big


def test_str_round_trip_drops_nothing_but_keeps_build() -> None:
    assert str(parse_version("1.2.3-rc.1+meta")) == "1.2.3-rc.1+meta"
    assert str(parse_version("0.1.0")) == "0.1.0"


# --- Version dataclass validation and ordering -------------------------------

def test_version_is_frozen() -> None:
    version = Version(1, 0, 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        version.major = 2  # type: ignore[misc]


@pytest.mark.parametrize("field", ["major", "minor", "patch"])
def test_version_rejects_negative_component(field: str) -> None:
    kwargs = {"major": 1, "minor": 0, "patch": 0, field: -1}
    with pytest.raises(InvalidVersionError):
        Version(**kwargs)


@pytest.mark.parametrize("field", ["major", "minor", "patch"])
def test_version_rejects_non_int_component(field: str) -> None:
    kwargs = {"major": 1, "minor": 0, "patch": 0, field: "1"}
    with pytest.raises(TypeError):
        Version(**kwargs)


@pytest.mark.parametrize("field", ["major", "minor", "patch"])
def test_version_rejects_bool_component(field: str) -> None:
    kwargs = {"major": 1, "minor": 0, "patch": 0, field: True}
    with pytest.raises(TypeError):
        Version(**kwargs)


def test_version_rejects_float_component() -> None:
    with pytest.raises(TypeError):
        Version(1.0, 0, 0)  # type: ignore[arg-type]


def test_version_prerelease_must_be_tuple() -> None:
    with pytest.raises(TypeError):
        Version(1, 0, 0, ["rc", "1"])  # type: ignore[arg-type]


def test_version_prerelease_item_must_be_str() -> None:
    with pytest.raises(TypeError):
        Version(1, 0, 0, ("rc", 1))  # type: ignore[arg-type]


def test_version_prerelease_identifier_must_be_valid() -> None:
    with pytest.raises(InvalidVersionError):
        Version(1, 0, 0, ("01",))
    with pytest.raises(InvalidVersionError):
        Version(1, 0, 0, ("",))


def test_version_build_must_be_tuple_of_valid_identifiers() -> None:
    with pytest.raises(TypeError):
        Version(1, 0, 0, (), ["b"])  # type: ignore[arg-type]
    with pytest.raises(InvalidVersionError):
        Version(1, 0, 0, (), ("bad_id",))


def test_build_metadata_does_not_affect_equality() -> None:
    assert Version(1, 0, 0, (), ("a",)) == Version(1, 0, 0, (), ("b",))
    assert hash(Version(1, 0, 0, (), ("a",))) == hash(Version(1, 0, 0, (), ("b",)))


def test_prerelease_orders_before_release() -> None:
    assert parse_version("1.0.0-rc.1") < parse_version("1.0.0")
    assert not parse_version("1.0.0") < parse_version("1.0.0-rc.1")


def test_semver_precedence_chain_is_strictly_increasing() -> None:
    chain = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
        "2.0.0",
        "2.1.0",
        "2.1.1",
    ]
    versions = [parse_version(text) for text in chain]
    assert versions == sorted(versions)
    assert all(a < b for a, b in zip(versions, versions[1:]))


def test_numeric_prerelease_identifiers_compare_numerically() -> None:
    assert parse_version("1.0.0-2") < parse_version("1.0.0-10")


def test_version_ordering_against_non_version_is_not_implemented() -> None:
    assert Version(1, 0, 0).__lt__("1.0.0") is NotImplemented


def test_version_str_renders_prerelease_and_build() -> None:
    assert str(Version(1, 2, 3, ("rc", "1"), ("b",))) == "1.2.3-rc.1+b"


# --- parse_commit_title ------------------------------------------------------

@pytest.mark.parametrize(
    "title, expected",
    [
        ("feat: add thing", ConventionalCommit("feat", None, "add thing", False)),
        ("fix(api): handle null", ConventionalCommit("fix", "api", "handle null", False)),
        ("feat!: drop py3.8", ConventionalCommit("feat", None, "drop py3.8", True)),
        ("refactor(core/x_y.z)!: rename", ConventionalCommit("refactor", "core/x_y.z", "rename", True)),
        ("docs: a: b (c)", ConventionalCommit("docs", None, "a: b (c)", False)),
    ],
)
def test_parse_commit_title_happy_paths(title: str, expected: ConventionalCommit) -> None:
    assert parse_commit_title(title) == expected


@pytest.mark.parametrize(
    "title",
    [
        "",
        "feat",
        "feat:",
        "feat:x",
        "feat: ",
        "feat:  ",
        "feat: trailing ",
        "Feat: upper type",
        "feat(): empty scope",
        "feat(api)!!: double bang",
        "feat(api:) bad",
        "feat(a b): space in scope",
        "feat: line\nbreak",
        "feat: line\rbreak",
        " feat: leading space",
        "fe-at: hyphen",
        "feat (api): space before scope",
        "123: numeric type",
    ],
)
def test_parse_commit_title_rejects_malformed(title: str) -> None:
    with pytest.raises(CommitParseError):
        parse_commit_title(title)


def test_parse_commit_title_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        parse_commit_title(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_commit_title(["feat: x"])  # type: ignore[arg-type]


# --- ConventionalCommit validation -------------------------------------------

def test_conventional_commit_rejects_bad_type_value() -> None:
    with pytest.raises(CommitParseError):
        ConventionalCommit("Feat", None, "x")


def test_conventional_commit_rejects_bad_type_kind() -> None:
    with pytest.raises(TypeError):
        ConventionalCommit(["feat"], None, "x")  # type: ignore[arg-type]


def test_conventional_commit_rejects_bad_scope() -> None:
    with pytest.raises(CommitParseError):
        ConventionalCommit("feat", "", "x")
    with pytest.raises(TypeError):
        ConventionalCommit("feat", 3, "x")  # type: ignore[arg-type]


def test_conventional_commit_rejects_bad_description() -> None:
    with pytest.raises(CommitParseError):
        ConventionalCommit("feat", None, "")
    with pytest.raises(CommitParseError):
        ConventionalCommit("feat", None, " x")
    with pytest.raises(CommitParseError):
        ConventionalCommit("feat", None, "x\ny")
    with pytest.raises(TypeError):
        ConventionalCommit("feat", None, None)  # type: ignore[arg-type]


def test_conventional_commit_rejects_non_bool_breaking() -> None:
    with pytest.raises(TypeError):
        ConventionalCommit("feat", None, "x", 1)  # type: ignore[arg-type]


# --- bump_level_for ----------------------------------------------------------

@pytest.mark.parametrize(
    "commit, level",
    [
        (ConventionalCommit("feat", None, "x"), BumpLevel.MINOR),
        (ConventionalCommit("fix", None, "x"), BumpLevel.PATCH),
        (ConventionalCommit("perf", "db", "x"), BumpLevel.PATCH),
        (ConventionalCommit("docs", None, "x"), BumpLevel.NONE),
        (ConventionalCommit("chore", None, "x"), BumpLevel.NONE),
        (ConventionalCommit("refactor", None, "x"), BumpLevel.NONE),
        (ConventionalCommit("docs", None, "x", True), BumpLevel.MAJOR),
        (ConventionalCommit("fix", None, "x", True), BumpLevel.MAJOR),
    ],
)
def test_bump_level_for_maps_types(commit: ConventionalCommit, level: BumpLevel) -> None:
    assert bump_level_for(commit) is level


def test_bump_level_for_rejects_non_commit() -> None:
    with pytest.raises(TypeError):
        bump_level_for("feat: x")  # type: ignore[arg-type]


def test_bump_level_ordering() -> None:
    assert BumpLevel.NONE < BumpLevel.PATCH < BumpLevel.MINOR < BumpLevel.MAJOR


# --- bump_version ------------------------------------------------------------

@pytest.mark.parametrize(
    "current, level, expected",
    [
        ("1.2.3", BumpLevel.PATCH, "1.2.4"),
        ("1.2.3", BumpLevel.MINOR, "1.3.0"),
        ("1.2.3", BumpLevel.MAJOR, "2.0.0"),
        ("0.0.0", BumpLevel.PATCH, "0.0.1"),
        ("0.9.9", BumpLevel.MINOR, "0.10.0"),
        ("1.2.3+build", BumpLevel.PATCH, "1.2.4"),
        ("1.2.3-rc.1", BumpLevel.PATCH, "1.2.3"),
        ("1.2.3-rc.1", BumpLevel.MAJOR, "1.2.3"),
    ],
)
def test_bump_version_core_rules(current: str, level: BumpLevel, expected: str) -> None:
    assert str(bump_version(parse_version(current), level)) == expected


def test_bump_version_none_level_returns_none() -> None:
    assert bump_version(Version(1, 0, 0), BumpLevel.NONE) is None
    assert bump_version(Version(1, 0, 0), BumpLevel.NONE, "rc") is None


def test_bump_version_stable_with_channel() -> None:
    assert str(bump_version(Version(1, 2, 3), BumpLevel.MINOR, "rc")) == "1.3.0-rc.1"


def test_bump_version_prerelease_graduates_without_channel() -> None:
    assert str(bump_version(parse_version("1.0.0-rc.2"), BumpLevel.PATCH)) == "1.0.0"


def test_bump_version_prerelease_increments_same_channel() -> None:
    assert str(bump_version(parse_version("1.0.0-rc.2"), BumpLevel.PATCH, "rc")) == "1.0.0-rc.3"


def test_bump_version_prerelease_without_counter_starts_at_one() -> None:
    assert str(bump_version(parse_version("1.0.0-rc"), BumpLevel.PATCH, "rc")) == "1.0.0-rc.1"


def test_bump_version_prerelease_other_channel_restarts_counter() -> None:
    assert str(bump_version(parse_version("1.0.0-rc.4"), BumpLevel.PATCH, "beta")) == "1.0.0-beta.1"


def test_bump_version_rejects_wrong_types() -> None:
    with pytest.raises(TypeError):
        bump_version("1.0.0", BumpLevel.PATCH)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        bump_version(Version(1, 0, 0), 1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        bump_version(Version(1, 0, 0), BumpLevel.PATCH, 5)  # type: ignore[arg-type]


@pytest.mark.parametrize("channel", ["", "1rc", "rc.1", "r c", "rc_1", "-rc"])
def test_bump_version_rejects_invalid_channel(channel: str) -> None:
    with pytest.raises(InvalidVersionError):
        bump_version(Version(1, 0, 0), BumpLevel.PATCH, channel)


def test_bump_version_huge_numbers_do_not_overflow() -> None:
    big = 10**40
    assert bump_version(Version(big, 0, 0), BumpLevel.MAJOR) == Version(big + 1, 0, 0)


# --- semver_bump: happy paths ------------------------------------------------

def test_semver_bump_patch_from_fix() -> None:
    plan = semver_bump("1.2.3", ["fix: crash"])
    assert plan.level is BumpLevel.PATCH
    assert str(plan.next_version) == "1.2.4"


def test_semver_bump_minor_from_feat() -> None:
    plan = semver_bump("1.2.3", ["fix: a", "feat(api): b"])
    assert plan.level is BumpLevel.MINOR
    assert str(plan.next_version) == "1.3.0"


def test_semver_bump_major_from_breaking_marker() -> None:
    plan = semver_bump("1.2.3", ["feat: a", "refactor!: b"])
    assert plan.level is BumpLevel.MAJOR
    assert str(plan.next_version) == "2.0.0"


def test_semver_bump_breaking_on_zero_major_goes_to_one() -> None:
    assert str(semver_bump("0.4.2", ["fix!: drop"]).next_version) == "1.0.0"


def test_semver_bump_accepts_version_object() -> None:
    assert str(semver_bump(Version(0, 1, 0), ["feat: x"]).next_version) == "0.2.0"


def test_semver_bump_accepts_iterator_and_generator() -> None:
    gen = (t for t in ["fix: a", "feat: b"])
    assert str(semver_bump("1.0.0", gen).next_version) == "1.1.0"


def test_semver_bump_accepts_tuple() -> None:
    assert str(semver_bump("1.0.0", ("fix: a",)).next_version) == "1.0.1"


def test_semver_bump_with_channel_on_stable() -> None:
    plan = semver_bump("1.2.3", ["feat: a"], prerelease="rc")
    assert str(plan.next_version) == "1.3.0-rc.1"


def test_semver_bump_prerelease_series_progression() -> None:
    plan = semver_bump("1.3.0-rc.1", ["fix: a"], prerelease="rc")
    assert str(plan.next_version) == "1.3.0-rc.2"
    plan = semver_bump(plan.next_version, ["fix: b"])
    assert str(plan.next_version) == "1.3.0"


def test_semver_bump_prerelease_does_not_double_bump_core() -> None:
    plan = semver_bump("1.3.0-rc.1", ["feat!: break"], prerelease="rc")
    assert plan.level is BumpLevel.MAJOR
    assert str(plan.next_version) == "1.3.0-rc.2"


def test_semver_bump_no_releasable_commits_returns_none() -> None:
    plan = semver_bump("1.2.3", ["docs: readme", "chore: deps"])
    assert plan.level is BumpLevel.NONE
    assert plan.next_version is None
    assert plan.releasable == ()
    assert len(plan.ignored) == 2


def test_semver_bump_no_titles_returns_none() -> None:
    plan = semver_bump("1.2.3", [])
    assert plan.next_version is None
    assert plan.releasable == ()
    assert plan.ignored == ()


def test_semver_bump_empty_with_channel_returns_none() -> None:
    assert semver_bump("1.2.3", [], prerelease="rc").next_version is None


def test_semver_bump_drops_build_metadata() -> None:
    assert str(semver_bump("1.2.3+sha.1", ["fix: a"]).next_version) == "1.2.4"


def test_semver_bump_plan_is_frozen_and_reports_current() -> None:
    plan = semver_bump("1.2.3", ["fix: a"])
    assert isinstance(plan, BumpPlan)
    assert plan.current == Version(1, 2, 3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.level = BumpLevel.MAJOR  # type: ignore[misc]


# --- semver_bump: deterministic ordering -------------------------------------

TITLES = [
    "docs: readme",
    "feat(zeta): z",
    "fix(api): crash",
    "feat(alpha): a",
    "perf: faster",
    "chore: deps",
    "fix: plain",
    "refactor(core)!: rename",
]


def test_semver_bump_result_independent_of_input_order() -> None:
    reference = semver_bump("2.0.0", TITLES, prerelease="rc")
    for perm in itertools.islice(itertools.permutations(TITLES), 0, None, 997):
        assert semver_bump("2.0.0", list(perm), prerelease="rc") == reference


def test_semver_bump_sorts_releasable_by_level_then_text() -> None:
    plan = semver_bump("1.0.0", TITLES)
    assert plan.releasable[0].breaking is True
    assert [c.description for c in plan.releasable] == [
        "rename",
        "a",
        "z",
        "plain",
        "crash",
        "faster",
    ]
    assert [c.type for c in plan.ignored] == ["chore", "docs"]


def test_semver_bump_duplicate_titles_are_kept() -> None:
    plan = semver_bump("1.0.0", ["fix: a", "fix: a"])
    assert len(plan.releasable) == 2
    assert str(plan.next_version) == "1.0.1"


# --- semver_bump: invalid input ----------------------------------------------

def test_semver_bump_rejects_malformed_title_anywhere() -> None:
    with pytest.raises(CommitParseError):
        semver_bump("1.0.0", ["fix: ok", "not a conventional title"])


def test_semver_bump_rejects_bad_version_string() -> None:
    with pytest.raises(InvalidVersionError):
        semver_bump("1.0", ["fix: a"])


def test_semver_bump_rejects_wrong_current_type() -> None:
    with pytest.raises(TypeError):
        semver_bump(100, ["fix: a"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        semver_bump(None, ["fix: a"])  # type: ignore[arg-type]


def test_semver_bump_rejects_single_string_as_titles() -> None:
    with pytest.raises(TypeError):
        semver_bump("1.0.0", "fix: a")  # type: ignore[arg-type]


def test_semver_bump_rejects_bytes_as_titles() -> None:
    with pytest.raises(TypeError):
        semver_bump("1.0.0", b"fix: a")  # type: ignore[arg-type]


def test_semver_bump_rejects_none_titles() -> None:
    with pytest.raises(TypeError):
        semver_bump("1.0.0", None)  # type: ignore[arg-type]


def test_semver_bump_rejects_non_iterable_titles() -> None:
    with pytest.raises(TypeError):
        semver_bump("1.0.0", 42)  # type: ignore[arg-type]


def test_semver_bump_rejects_non_str_item() -> None:
    with pytest.raises(TypeError):
        semver_bump("1.0.0", ["fix: a", None])  # type: ignore[list-item]


def test_semver_bump_rejects_list_item_without_hashing() -> None:
    with pytest.raises(TypeError):
        semver_bump("1.0.0", [["fix: a"]])  # type: ignore[list-item]


def test_semver_bump_rejects_bad_channel() -> None:
    with pytest.raises(InvalidVersionError):
        semver_bump("1.0.0", ["fix: a"], prerelease="1rc")
    with pytest.raises(TypeError):
        semver_bump("1.0.0", ["fix: a"], prerelease=3)  # type: ignore[arg-type]


def test_empty_string_channel_is_error_not_none() -> None:
    with pytest.raises(InvalidVersionError):
        semver_bump("1.0.0", ["fix: a"], prerelease="")


def test_all_errors_share_base_class() -> None:
    assert issubclass(InvalidVersionError, SemverBumpError)
    assert issubclass(CommitParseError, SemverBumpError)
    assert issubclass(SemverBumpError, ValueError)
