import dataclasses

import pytest

from repo_ready.d28f_semver_bump_234 import (
    BumpLevel,
    BumpResult,
    CommitTitle,
    SemverBumpError,
    Version,
    next_version,
    parse_commit_title,
    parse_version,
)


def bump(current, titles, prerelease=None) -> str:
    return str(next_version(current, titles, prerelease).version)


# --- parse_version ---------------------------------------------------------


def test_parse_full_version():
    v = parse_version("1.2.3-rc.1+build.5")
    assert v == Version(1, 2, 3, ("rc", "1"), ("build", "5"))
    assert str(v) == "1.2.3-rc.1+build.5"
    assert v.is_prerelease


def test_parse_boundary_values():
    assert parse_version("0.0.0") == Version(0, 0, 0)
    big = 2**64
    assert parse_version(f"{big}.0.0").major == big
    assert str(parse_version("1.0.0-0")) == "1.0.0-0"
    assert parse_version("1.0.0-0a.x-y").prerelease == ("0a", "x-y")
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
        "1.2.3-01",
        "1.2.3-rc..1",
        "1.2.3-rc_1",
        "1.2.3+",
        "1.2.3+a..b",
        "a.b.c",
    ],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(SemverBumpError, match="invalid semantic version"):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, b"1.2.3", (1, 2, 3)])
def test_parse_version_rejects_non_strings(value):
    with pytest.raises(SemverBumpError, match="version must be a string"):
        parse_version(value)


def test_error_is_value_error():
    assert issubclass(SemverBumpError, ValueError)


# --- Version ---------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"major": -1, "minor": 0, "patch": 0},
        {"major": 1.0, "minor": 0, "patch": 0},
        {"major": True, "minor": 0, "patch": 0},
        {"major": 1, "minor": "2", "patch": 0},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": ["rc"]},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": ("01",)},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": ("",)},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": (1,)},
        {"major": 1, "minor": 0, "patch": 0, "build": ("a b",)},
    ],
)
def test_version_constructor_validates(kwargs):
    with pytest.raises(SemverBumpError):
        Version(**kwargs)


def test_version_is_frozen():
    v = Version(1, 0, 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.major = 2  # type: ignore[misc]


def test_precedence_follows_semver_spec():
    ordered = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
        "1.0.1",
        "1.1.0",
        "2.0.0",
        "10.0.0",
    ]
    shuffled = list(reversed(ordered))
    result = sorted((parse_version(s) for s in shuffled), key=Version.precedence_key)
    assert [str(v) for v in result] == ordered


def test_precedence_ignores_build_metadata():
    a = parse_version("1.0.0+a")
    b = parse_version("1.0.0+b")
    assert a.precedence_key() == b.precedence_key()
    assert a != b


# --- parse_commit_title ----------------------------------------------------


def test_parse_commit_title_fields():
    c = parse_commit_title("feat(api)!: drop v1 endpoints")
    assert c == CommitTitle("feat", "api", True, "drop v1 endpoints")
    assert c.level is BumpLevel.MAJOR


@pytest.mark.parametrize(
    ("title", "level"),
    [
        ("feat: add flag", BumpLevel.MINOR),
        ("FEAT: shout", BumpLevel.MINOR),
        ("fix: off by one", BumpLevel.PATCH),
        ("perf(io): faster reads", BumpLevel.PATCH),
        ("docs: typo", BumpLevel.NONE),
        ("chore(deps): bump x", BumpLevel.NONE),
        ("refactor!: rename module", BumpLevel.MAJOR),
        ("custom-type: anything", BumpLevel.NONE),
    ],
)
def test_commit_levels(title, level):
    assert parse_commit_title(title).level is level


def test_scope_is_optional():
    assert parse_commit_title("fix: x").scope is None
    assert parse_commit_title("fix(core/io): x").scope == "core/io"


@pytest.mark.parametrize(
    "title",
    [
        "",
        "add feature",
        "feat add feature",
        "feat:no space",
        "feat: ",
        "feat:  leading space",
        "feat: trailing space ",
        "feat: two\nlines",
        "feat: x\n",
        "feat(): empty scope",
        "feat( api): spaced scope",
        "feat(a)(b): double scope",
        "feat!!: double bang",
        "feat !: space before bang",
        " feat: leading space",
        "1feat: digit first",
        "Merge branch 'main'",
    ],
)
def test_malformed_titles_rejected(title):
    with pytest.raises(SemverBumpError, match="malformed conventional commit title"):
        parse_commit_title(title)


@pytest.mark.parametrize("value", [None, 1, b"feat: x"])
def test_non_string_title_rejected(value):
    with pytest.raises(SemverBumpError, match="commit title must be a string"):
        parse_commit_title(value)


# --- next_version: stable releases -----------------------------------------


@pytest.mark.parametrize(
    ("titles", "expected"),
    [
        (["fix: a"], "1.2.4"),
        (["feat: a"], "1.3.0"),
        (["feat!: a"], "2.0.0"),
        (["fix: a", "feat: b", "docs: c"], "1.3.0"),
        (["docs: a", "fix(x)!: b", "feat: c"], "2.0.0"),
    ],
)
def test_stable_bumps(titles, expected):
    assert bump("1.2.3", titles) == expected


def test_highest_bump_wins_regardless_of_order():
    titles = ["fix: a", "feat: b", "chore!: c"]
    assert bump("1.2.3", titles) == bump("1.2.3", list(reversed(titles))) == "2.0.0"


def test_pre_one_zero_versions_bump_normally():
    assert bump("0.0.0", ["fix: a"]) == "0.0.1"
    assert bump("0.4.7", ["feat: a"]) == "0.5.0"
    assert bump("0.4.7", ["feat!: a"]) == "1.0.0"


def test_build_metadata_is_dropped():
    assert bump("1.2.3+sha.abc", ["fix: a"]) == "1.2.4"


def test_large_numbers_do_not_overflow():
    big = 2**63 - 1
    assert bump(f"1.{big}.0", ["feat: a"]) == f"1.{big + 1}.0"


def test_accepts_version_instance_and_generator():
    result = next_version(Version(1, 0, 0), (t for t in ["fix: a", "feat!: b"]))
    assert result.version == Version(2, 0, 0)
    assert result.breaking == ("feat!: b",)


def test_result_fields():
    result = next_version("1.2.3", ["feat!: a", "fix: b", "docs(x)!: c"])
    assert result == BumpResult(
        previous=Version(1, 2, 3),
        version=Version(2, 0, 0),
        level=BumpLevel.MAJOR,
        breaking=("feat!: a", "docs(x)!: c"),
    )
    assert result.changed
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.level = BumpLevel.NONE  # type: ignore[misc]


# --- next_version: no-op inputs ---------------------------------------------


def test_empty_titles_leave_version_unchanged():
    result = next_version("1.2.3+b.1", [])
    assert result.version == result.previous == parse_version("1.2.3+b.1")
    assert result.level is BumpLevel.NONE
    assert result.breaking == ()
    assert not result.changed


def test_non_releasable_titles_leave_version_unchanged():
    result = next_version("1.2.3-rc.1", ["docs: a", "chore: b"], prerelease="rc")
    assert str(result.version) == "1.2.3-rc.1"
    assert not result.changed


# --- next_version: prereleases ----------------------------------------------


def test_stable_to_prerelease():
    assert bump("1.2.3", ["fix: a"], "rc") == "1.2.4-rc.1"
    assert bump("1.2.3", ["feat: a"], "beta") == "1.3.0-beta.1"
    assert bump("1.2.3", ["feat!: a"], "alpha") == "2.0.0-alpha.1"


def test_continue_prerelease_line():
    assert bump("1.3.0-rc.1", ["fix: a"], "rc") == "1.3.0-rc.2"
    assert bump("1.3.0-rc.9", ["feat: a"], "rc") == "1.3.0-rc.10"
    assert bump("2.0.0-rc.1", ["feat!: a"], "rc") == "2.0.0-rc.2"


def test_prerelease_escalates_when_base_does_not_cover_bump():
    assert bump("1.2.4-rc.3", ["feat: a"], "rc") == "1.3.0-rc.1"
    assert bump("1.3.0-rc.3", ["feat!: a"], "rc") == "2.0.0-rc.1"
    assert bump("1.2.4-rc.3", ["feat!: a"]) == "2.0.0"


def test_switching_to_later_label_restarts_counter():
    assert bump("1.3.0-alpha.4", ["fix: a"], "beta") == "1.3.0-beta.1"
    assert bump("1.3.0-beta", ["fix: a"], "beta") == "1.3.0-beta.1"


@pytest.mark.parametrize(("current", "label"), [("1.3.0-rc.1", "beta"), ("1.3.0-beta.x", "beta")])
def test_prerelease_that_would_not_advance_is_rejected(current, label):
    with pytest.raises(SemverBumpError, match="would not advance"):
        next_version(current, ["fix: a"], prerelease=label)


def test_finalise_prerelease():
    assert bump("1.3.0-rc.2", ["fix: a"]) == "1.3.0"
    assert bump("1.3.0-rc.2+b.7", ["feat: a"]) == "1.3.0"
    assert bump("2.0.0-beta.1", ["feat!: a"]) == "2.0.0"


def test_prerelease_result_always_advances():
    current = parse_version("1.3.0-rc.1")
    for titles in (["fix: a"], ["feat: a"], ["feat!: a"]):
        for label in ("rc", "zeta"):
            result = next_version(current, titles, prerelease=label).version
            assert result.precedence_key() > current.precedence_key()


@pytest.mark.parametrize("label", ["", "1", "01", "r c", "rc.1", "rc+1", "rc_1", 5, b"rc"])
def test_invalid_prerelease_label(label):
    with pytest.raises(SemverBumpError, match="invalid prerelease label"):
        next_version("1.0.0", ["fix: a"], prerelease=label)


# --- next_version: invalid input --------------------------------------------


def test_invalid_current_version():
    with pytest.raises(SemverBumpError, match="invalid semantic version"):
        next_version("v1.0.0", ["fix: a"])
    with pytest.raises(SemverBumpError, match="version must be a string"):
        next_version(None, ["fix: a"])  # type: ignore[arg-type]


@pytest.mark.parametrize("titles", ["feat: a", b"feat: a", None, 3])
def test_titles_must_be_iterable_of_strings(titles):
    with pytest.raises(SemverBumpError, match="iterable of strings"):
        next_version("1.0.0", titles)  # type: ignore[arg-type]


def test_one_malformed_title_fails_the_whole_batch():
    with pytest.raises(SemverBumpError, match="'oops'"):
        next_version("1.0.0", ["feat: a", "oops", "fix: b"])
    with pytest.raises(SemverBumpError, match="must be a string"):
        next_version("1.0.0", ["feat: a", None])  # type: ignore[list-item]


def test_deterministic_results():
    titles = ["fix: a", "feat(x)!: b", "feat: c", "perf!: d"]
    first = next_version("3.1.4-rc.2", titles, prerelease="rc")
    assert all(next_version("3.1.4-rc.2", titles, prerelease="rc") == first for _ in range(5))
    assert first.breaking == ("feat(x)!: b", "perf!: d")
    assert str(first.version) == "4.0.0-rc.1"
