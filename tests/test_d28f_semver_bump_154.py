import dataclasses
import itertools

import pytest

from repo_ready.d28f_semver_bump_154 import (
    BumpLevel,
    BumpResult,
    SemverBumpError,
    Version,
    classify_title,
    next_version,
    parse_version,
)


def bump(current, titles, **kwargs):
    return str(next_version(current, titles, **kwargs).next)


# parse_version


@pytest.mark.parametrize(
    "text, expected",
    [
        ("0.0.0", Version(0, 0, 0)),
        ("1.2.3", Version(1, 2, 3)),
        ("10.20.30-rc.1", Version(10, 20, 30, ("rc", "1"))),
        ("1.0.0-alpha-1.0+build.5", Version(1, 0, 0, ("alpha-1", "0"), ("build", "5"))),
        ("1.0.0+001", Version(1, 0, 0, (), ("001",))),
        (
            "123456789012345678901.0.0",
            Version(123456789012345678901, 0, 0),
        ),
    ],
)
def test_parse_version_valid(text, expected):
    version = parse_version(text)
    assert version == expected
    assert str(version) == text


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1",
        "1.2",
        "1.2.3.4",
        "v1.2.3",
        " 1.2.3",
        "1.2.3\n",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "-1.2.3",
        "1.2.3-",
        "1.2.3-rc..1",
        "1.2.3-01",
        "1.2.3-rc.01",
        "1.2.3+",
        "1.2.3-rc_1",
        "a.b.c",
    ],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(SemverBumpError, match="invalid semver version"):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, b"1.2.3", ("1", "2", "3")])
def test_parse_version_rejects_non_strings(value):
    with pytest.raises(SemverBumpError, match="version must be a string"):
        parse_version(value)


def test_error_is_value_error():
    assert issubclass(SemverBumpError, ValueError)


def test_version_base_drops_metadata():
    assert parse_version("1.2.3-rc.1+abc").base == Version(1, 2, 3)


def test_dataclasses_are_frozen():
    version = Version(1, 0, 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        version.major = 2  # type: ignore[misc]
    result = next_version(version, [])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.level = BumpLevel.MAJOR  # type: ignore[misc]


# classify_title


@pytest.mark.parametrize(
    "title, level",
    [
        ("feat: add login", BumpLevel.MINOR),
        ("feat(auth): add login", BumpLevel.MINOR),
        ("FEAT: shouty type", BumpLevel.MINOR),
        ("fix: handle null", BumpLevel.PATCH),
        ("fix(parser): handle null", BumpLevel.PATCH),
        ("perf: faster loop", BumpLevel.PATCH),
        ("docs: update readme", BumpLevel.NONE),
        ("chore(deps): bump lib", BumpLevel.NONE),
        ("refactor: tidy", BumpLevel.NONE),
        ("feat!: drop python 3.8", BumpLevel.MAJOR),
        ("fix(api)!: rename field", BumpLevel.MAJOR),
        ("chore!: drop support", BumpLevel.MAJOR),
    ],
)
def test_classify_title(title, level):
    assert classify_title(title) is level


@pytest.mark.parametrize(
    "title",
    [
        "",
        "   ",
        "add login",
        "feat add login",
        "feat:add login",
        "feat:  ",
        "feat: ",
        " feat: leading space",
        "feat(): empty scope",
        "feat(a b): spaced scope",
        "feat!!: double bang",
        "feat! (scope): misplaced",
        "feat2: digits",
        "feat: first line\nsecond line",
        ": no type",
    ],
)
def test_classify_title_rejects_malformed(title):
    with pytest.raises(SemverBumpError, match="not a conventional commit title"):
        classify_title(title)


@pytest.mark.parametrize("value", [None, 1, b"feat: x"])
def test_classify_title_rejects_non_strings(value):
    with pytest.raises(SemverBumpError, match="commit title must be a string"):
        classify_title(value)


# next_version: releases


@pytest.mark.parametrize(
    "current, titles, expected",
    [
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["feat: a"], "1.3.0"),
        ("1.2.3", ["feat!: a"], "2.0.0"),
        ("1.2.3", ["fix: a", "feat: b", "docs: c"], "1.3.0"),
        ("1.2.3", ["fix: a", "refactor!: b", "feat: c"], "2.0.0"),
        ("0.0.0", ["fix: a"], "0.0.1"),
        ("0.0.0", ["feat: a"], "0.1.0"),
        ("0.9.9", ["feat!: a"], "1.0.0"),
        ("1.2.3+build.7", ["fix: a"], "1.2.4"),
        ("99999999999999999999.0.0", ["feat!: a"], "100000000000000000000.0.0"),
    ],
)
def test_release_bumps(current, titles, expected):
    assert bump(current, titles) == expected


def test_result_fields():
    result = next_version("1.2.3", ["feat: a"])
    assert result == BumpResult(Version(1, 2, 3), Version(1, 3, 0), BumpLevel.MINOR)
    assert result.changed is True


def test_accepts_version_instance():
    assert bump(Version(1, 2, 3), ["fix: a"]) == "1.2.4"


@pytest.mark.parametrize("titles", [[], (), ["docs: a", "chore: b", "test: c"]])
def test_no_releasable_commits_keeps_version(titles):
    result = next_version("1.2.3-rc.1+meta", titles)
    assert result.level is BumpLevel.NONE
    assert result.next == result.current == parse_version("1.2.3-rc.1+meta")
    assert result.changed is False


def test_no_releasable_commits_ignores_prerelease_label():
    assert bump("1.2.3", ["docs: a"], prerelease="rc") == "1.2.3"


def test_accepts_generator_of_titles():
    assert bump("1.0.0", (t for t in ["fix: a", "feat: b"])) == "1.1.0"


def test_result_independent_of_title_order():
    titles = ["fix: a", "feat: b", "docs: c", "perf!: d"]
    results = {bump("1.4.2", list(order)) for order in itertools.permutations(titles)}
    assert results == {"2.0.0"}


def test_repeated_calls_are_deterministic():
    titles = ["fix: a", "feat(x): b"]
    assert next_version("2.0.0-beta.3", titles, prerelease="beta") == next_version(
        "2.0.0-beta.3", titles, prerelease="beta"
    )


# next_version: finalising prereleases


@pytest.mark.parametrize(
    "current, titles, expected",
    [
        ("1.2.3-rc.1", ["fix: a"], "1.2.3"),
        ("1.2.0-rc.1", ["feat: a"], "1.2.0"),
        ("1.2.3-rc.1", ["feat: a"], "1.3.0"),
        ("1.0.0-rc.1", ["feat!: a"], "1.0.0"),
        ("1.2.0-rc.1", ["feat!: a"], "2.0.0"),
        ("1.0.1-alpha", ["feat!: a"], "2.0.0"),
        ("2.0.0-beta.2+sha.1", ["fix: a"], "2.0.0"),
    ],
)
def test_prerelease_is_finalised(current, titles, expected):
    assert bump(current, titles) == expected


# next_version: producing prereleases


@pytest.mark.parametrize(
    "current, titles, label, expected",
    [
        ("1.2.3", ["fix: a"], "rc", "1.2.4-rc.1"),
        ("1.2.3", ["feat: a"], "beta", "1.3.0-beta.1"),
        ("1.2.3", ["feat!: a"], "alpha", "2.0.0-alpha.1"),
        ("1.3.0-rc.1", ["fix: a"], "rc", "1.3.0-rc.2"),
        ("1.3.0-rc.9", ["feat: a"], "rc", "1.3.0-rc.10"),
        ("1.3.0-alpha.4", ["fix: a"], "beta", "1.3.0-beta.1"),
        ("1.3.0-rc", ["fix: a"], "rc", "1.3.0-rc.1"),
        ("1.3.0-rc.1", ["feat!: a"], "rc", "2.0.0-rc.1"),
        ("1.3.1-rc.2", ["feat: a"], "rc", "1.4.0-rc.1"),
        ("1.2.3+build", ["fix: a"], "rc", "1.2.4-rc.1"),
        ("1.2.3", ["fix: a"], "pre-1", "1.2.4-pre-1.1"),
    ],
)
def test_prerelease_bumps(current, titles, label, expected):
    assert bump(current, titles, prerelease=label) == expected


@pytest.mark.parametrize(
    "current, label",
    [
        ("1.3.0-rc.1", "beta"),
        ("1.3.0-rc.1", "alpha"),
        ("1.3.0-beta.1.x", "beta"),
    ],
)
def test_prerelease_that_would_go_backwards_is_rejected(current, label):
    with pytest.raises(SemverBumpError, match="would not advance"):
        next_version(current, ["fix: a"], prerelease=label)


@pytest.mark.parametrize("label", ["", "1", "007", "rc.1", "rc 1", "rc_1", " rc", 1, b"rc"])
def test_invalid_prerelease_label(label):
    with pytest.raises(SemverBumpError, match="prerelease must be"):
        next_version("1.0.0", ["fix: a"], prerelease=label)


# next_version: invalid input


@pytest.mark.parametrize("current", ["", "v1.0.0", "1.0", None, 100, Version(-1, 0, 0)])
def test_invalid_current_version(current):
    with pytest.raises(SemverBumpError):
        next_version(current, ["fix: a"])


@pytest.mark.parametrize("titles", ["fix: a", b"fix: a", None, 42])
def test_titles_must_be_iterable_of_strings(titles):
    with pytest.raises(SemverBumpError, match="titles must be an iterable"):
        next_version("1.0.0", titles)


def test_malformed_title_reports_index():
    with pytest.raises(SemverBumpError, match=r"^titles\[1\]: not a conventional"):
        next_version("1.0.0", ["fix: a", "oops", "feat: b"])


def test_non_string_title_reports_index():
    with pytest.raises(SemverBumpError, match=r"^titles\[0\]: commit title must be"):
        next_version("1.0.0", [None])
