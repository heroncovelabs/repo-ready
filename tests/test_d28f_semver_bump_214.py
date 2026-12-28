import dataclasses

import pytest

from repo_ready.d28f_semver_bump_214 import (
    BumpLevel,
    BumpResult,
    ConventionalCommit,
    SemverBumpError,
    Version,
    compare_versions,
    next_version,
    parse_commit_title,
    parse_version,
)


def bump(current, titles, prerelease=None) -> str:
    return str(next_version(current, titles, prerelease).next)


# --- parse_version ---------------------------------------------------------


def test_parse_version_full():
    v = parse_version("1.2.3-rc.1+build.5")
    assert v == Version(1, 2, 3, ("rc", "1"), ("build", "5"))
    assert str(v) == "1.2.3-rc.1+build.5"
    assert v.core == (1, 2, 3)


def test_parse_version_boundaries():
    assert parse_version("0.0.0") == Version(0, 0, 0)
    big = 10**30
    assert parse_version(f"{big}.0.0").major == big
    assert parse_version("1.0.0-0A.is.legal").prerelease == ("0A", "is", "legal")
    assert parse_version("1.0.0+001").build == ("001",)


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
        "1.2.3+",
        "1.2.3+a..b",
        "1.2.3-r_c",
        "a.b.c",
    ],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(SemverBumpError, match="invalid semantic version"):
        parse_version(text)


def test_parse_version_rejects_non_string():
    with pytest.raises(TypeError):
        parse_version(123)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "fields",
    [
        (-1, 0, 0),
        (1, 0, 0, ("01",)),
        (1, 0, 0, ("rc.1",)),
        (1, 0, 0, ("",)),
        (1, 0, 0, (), ("a_b",)),
    ],
)
def test_version_constructor_rejects_invalid_fields(fields):
    with pytest.raises(SemverBumpError, match="invalid semantic version"):
        Version(*fields)


def test_version_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        parse_version("1.0.0").major = 2  # type: ignore[misc]


# --- precedence --------------------------------------------------------------


def test_spec_precedence_order():
    ordered = [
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
    shuffled = [parse_version(t) for t in reversed(ordered)]
    result = sorted(shuffled, key=Version.precedence_key)
    assert [str(v) for v in result] == ordered


def test_compare_versions_ignores_build_metadata():
    a, b = parse_version("1.0.0+a"), parse_version("1.0.0+b")
    assert compare_versions(a, b) == 0
    assert compare_versions(parse_version("1.0.0-rc.1"), a) == -1
    assert compare_versions(parse_version("1.0.1"), a) == 1


# --- parse_commit_title -----------------------------------------------------


def test_parse_commit_title_full():
    commit = parse_commit_title("feat(api)!: drop legacy endpoint")
    assert commit == ConventionalCommit("feat", "api", True, "drop legacy endpoint")
    assert commit.level is BumpLevel.MAJOR


def test_parse_commit_title_normalizes_type_and_whitespace():
    commit = parse_commit_title("  FIX: handle null  \n")
    assert commit == ConventionalCommit("fix", None, False, "handle null")


@pytest.mark.parametrize(
    ("title", "level"),
    [
        ("feat: add thing", BumpLevel.MINOR),
        ("fix(core): repair", BumpLevel.PATCH),
        ("perf: faster", BumpLevel.PATCH),
        ("docs: typo", BumpLevel.NONE),
        ("chore(deps): bump", BumpLevel.NONE),
        ("chore!: drop python 3.8", BumpLevel.MAJOR),
        ("ci-build: tweak", BumpLevel.NONE),
    ],
)
def test_commit_levels(title, level):
    assert parse_commit_title(title).level is level


@pytest.mark.parametrize(
    "title",
    [
        "",
        "   ",
        "update readme",
        "feat:missing space",
        "feat: ",
        "feat : spaced colon",
        "feat(): empty scope",
        "feat( api ): padded scope",
        "feat(a(b)): nested",
        "feat!(api): bang before scope",
        "1feat: digit first",
        "feat: line one\nline two",
        "Merge branch 'main'",
    ],
)
def test_parse_commit_title_rejects_malformed(title):
    with pytest.raises(SemverBumpError):
        parse_commit_title(title)


def test_parse_commit_title_rejects_non_string():
    with pytest.raises(TypeError):
        parse_commit_title(None)  # type: ignore[arg-type]


# --- next_version: stable releases ------------------------------------------


@pytest.mark.parametrize(
    ("current", "titles", "expected"),
    [
        ("1.2.3", ["fix: a"], "1.2.4"),
        ("1.2.3", ["feat: a", "fix: b"], "1.3.0"),
        ("1.2.3", ["fix: a", "feat(x)!: b", "feat: c"], "2.0.0"),
        ("0.0.0", ["fix: a"], "0.0.1"),
        ("0.9.9", ["feat!: a"], "1.0.0"),
        ("1.2.3+build.7", ["fix: a"], "1.2.4"),
    ],
)
def test_stable_bumps(current, titles, expected):
    assert bump(current, titles) == expected


def test_result_fields_preserve_input_order():
    result = next_version("1.0.0", ["docs: a", "feat: b", "fix: c"])
    assert isinstance(result, BumpResult)
    assert result.current == Version(1, 0, 0)
    assert result.level is BumpLevel.MINOR
    assert [c.type for c in result.commits] == ["docs", "feat", "fix"]
    assert result.changed is True


def test_empty_titles_leave_version_unchanged():
    result = next_version("1.2.3-rc.1+b", [])
    assert result.next == result.current == parse_version("1.2.3-rc.1+b")
    assert result.level is BumpLevel.NONE
    assert result.commits == ()
    assert result.changed is False


def test_non_releasable_commits_leave_version_unchanged():
    result = next_version("1.2.3", ["docs: a", "chore: b"], prerelease="rc")
    assert str(result.next) == "1.2.3"
    assert result.level is BumpLevel.NONE


def test_accepts_version_instance_and_generator():
    titles = (t for t in ["fix: a"])
    assert bump(Version(2, 0, 0), titles) == "2.0.1"


def test_deterministic():
    titles = ["fix: a", "feat(ui): b", "docs: c"]
    assert next_version("1.0.0", titles) == next_version("1.0.0", list(titles))


# --- next_version: prereleases ----------------------------------------------


@pytest.mark.parametrize(
    ("current", "titles", "label", "expected"),
    [
        ("1.2.3", ["fix: a"], "rc", "1.2.4-rc.1"),
        ("1.2.3", ["feat: a"], "beta", "1.3.0-beta.1"),
        ("1.2.3", ["feat!: a"], "alpha", "2.0.0-alpha.1"),
        ("1.3.0-rc.1", ["fix: a"], "rc", "1.3.0-rc.2"),
        ("1.3.0-rc.9", ["feat: a"], "rc", "1.3.0-rc.10"),
        ("1.3.0-beta.4", ["fix: a"], "rc", "1.3.0-rc.1"),
        ("1.3.0-rc", ["fix: a"], "rc", "1.3.0-rc.1"),
        ("1.3.0-rc.1", ["feat!: a"], "rc", "2.0.0-rc.1"),
        ("1.2.4-rc.1", ["feat: a"], "rc", "1.3.0-rc.1"),
        ("2.0.0-rc.1", ["feat!: a"], "rc", "2.0.0-rc.2"),
    ],
)
def test_prerelease_bumps(current, titles, label, expected):
    assert bump(current, titles, label) == expected


@pytest.mark.parametrize(
    ("current", "titles", "expected"),
    [
        ("1.3.0-rc.2", ["fix: a"], "1.3.0"),
        ("1.3.0-rc.2", ["feat: a"], "1.3.0"),
        ("1.2.4-rc.1", ["feat: a"], "1.3.0"),
        ("1.3.0-rc.2", ["fix!: a"], "2.0.0"),
        ("2.0.0-beta.1+sha.1", ["feat!: a"], "2.0.0"),
    ],
)
def test_prerelease_promoted_to_release(current, titles, expected):
    assert bump(current, titles) == expected


@pytest.mark.parametrize(
    ("current", "label"),
    [("1.3.0-rc.2", "alpha"), ("1.3.0-rc.1.2", "rc")],
)
def test_prerelease_cannot_go_backwards(current, label):
    with pytest.raises(SemverBumpError, match="would not be greater"):
        next_version(current, ["fix: a"], prerelease=label)


# --- next_version: invalid input --------------------------------------------


@pytest.mark.parametrize("label", ["", "1", "rc.1", "r c", "rc_1", "rc\n"])
def test_invalid_prerelease_label(label):
    with pytest.raises(SemverBumpError, match="invalid prerelease label"):
        next_version("1.0.0", ["fix: a"], prerelease=label)


def test_invalid_prerelease_label_type():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: a"], prerelease=1)  # type: ignore[arg-type]


def test_invalid_current():
    with pytest.raises(SemverBumpError):
        next_version("v1.0.0", ["fix: a"])
    with pytest.raises(TypeError):
        next_version((1, 0, 0), ["fix: a"])  # type: ignore[arg-type]


def test_titles_must_not_be_a_single_string():
    with pytest.raises(TypeError, match="not a single string"):
        next_version("1.0.0", "fix: a")


def test_malformed_title_reports_index():
    with pytest.raises(SemverBumpError, match=r"titles\[1\]: not a conventional"):
        next_version("1.0.0", ["fix: a", "oops", "feat: b"])


def test_non_string_title_reports_index():
    with pytest.raises(TypeError, match=r"titles\[0\]"):
        next_version("1.0.0", [42])  # type: ignore[list-item]
