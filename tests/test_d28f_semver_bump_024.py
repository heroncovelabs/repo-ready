import pytest

from repo_ready.d28f_semver_bump_024 import (
    BumpLevel,
    BumpResult,
    CommitTitle,
    Version,
    apply_bump,
    bump_version,
    classify_commit,
    compare_versions,
    determine_bump,
    parse_commit_title,
    sort_versions,
)

# --- Version parsing and validation -----------------------------------------


def test_parse_full_version_round_trips():
    v = Version.parse("1.2.3-rc.1+build.5")
    assert v == Version(1, 2, 3, ("rc", "1"), ("build", "5"))
    assert str(v) == "1.2.3-rc.1+build.5"
    assert v.is_prerelease is True


def test_parse_plain_and_zero_versions():
    assert Version.parse("0.0.0") == Version(0, 0, 0)
    assert str(Version(10, 20, 30)) == "10.20.30"
    assert Version.parse("1.0.0").is_prerelease is False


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
        "-1.2.3",
        "1.2.3-",
        "1.2.3+",
        "1.2.3-rc..1",
        "1.2.3-01",
        "1.2.3-rc_1",
        "1.2.3+build..1",
        "a.b.c",
    ],
)
def test_parse_rejects_malformed_versions(text):
    with pytest.raises(ValueError):
        Version.parse(text)


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        Version.parse(123)  # type: ignore[arg-type]


def test_constructor_validates_fields():
    with pytest.raises(ValueError):
        Version(-1, 0, 0)
    with pytest.raises(TypeError):
        Version(True, 0, 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Version(1, 0, 0, ["rc"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Version(1, 0, 0, ("",))
    with pytest.raises(ValueError):
        Version(1, 0, 0, build=("a+b",))


def test_large_numbers_are_supported():
    v = Version.parse("999999999999.0.0")
    assert apply_bump(v, BumpLevel.MAJOR) == Version(1000000000000, 0, 0)


# --- Precedence ---------------------------------------------------------------


def test_sort_versions_follows_semver_spec_example():
    ordered = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
    ]
    shuffled = [ordered[i] for i in (7, 3, 0, 5, 1, 6, 4, 2)]
    assert [str(v) for v in sort_versions(shuffled)] == ordered


def test_compare_versions_ignores_build_metadata():
    assert compare_versions("1.0.0+a", "1.0.0+b") == 0
    assert compare_versions("1.0.0-rc.1", "1.0.0") == -1
    assert compare_versions("2.0.0", "1.99.99") == 1
    assert compare_versions("1.10.0", "1.9.0") == 1


def test_sort_versions_is_deterministic_for_equal_precedence():
    first = sort_versions(["1.0.0+b", "1.0.0+a", "1.0.0"])
    second = sort_versions(["1.0.0+a", "1.0.0", "1.0.0+b"])
    assert [str(v) for v in first] == ["1.0.0", "1.0.0+a", "1.0.0+b"]
    assert first == second


def test_sort_versions_empty_and_invalid():
    assert sort_versions([]) == []
    with pytest.raises(TypeError):
        sort_versions("1.0.0")
    with pytest.raises(ValueError):
        sort_versions(["1.0.0", "bogus"])


# --- Commit title parsing -----------------------------------------------------


def test_parse_commit_title_with_scope_and_breaking():
    assert parse_commit_title("feat(api)!: drop v1 endpoints") == CommitTitle(
        type="feat", description="drop v1 endpoints", scope="api", breaking=True
    )


def test_parse_commit_title_normalises_type_and_whitespace():
    assert parse_commit_title("  FIX: handle nulls  ") == CommitTitle(
        type="fix", description="handle nulls"
    )


def test_parse_breaking_change_footer_style_title():
    commit = parse_commit_title("BREAKING CHANGE: config format changed")
    assert commit.breaking is True
    assert commit.description == "config format changed"
    assert parse_commit_title("BREAKING-CHANGE: x").breaking is True


@pytest.mark.parametrize(
    "title",
    [
        "",
        "   ",
        "update readme",
        "feat:",
        "feat: ",
        "feat:missing space",
        "feat(): empty scope",
        "feat( api ): padded scope",
        "feat(a(b)): nested",
        "1feat: numeric start",
        "feat: line one\nline two",
        "Merge branch 'main'",
        "BREAKING CHANGE:",
    ],
)
def test_parse_commit_title_rejects_malformed(title):
    with pytest.raises(ValueError):
        parse_commit_title(title)


def test_parse_commit_title_rejects_non_string():
    with pytest.raises(TypeError):
        parse_commit_title(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("title", "level"),
    [
        ("feat: add x", BumpLevel.MINOR),
        ("fix: y", BumpLevel.PATCH),
        ("perf(db): faster", BumpLevel.PATCH),
        ("docs: typo", BumpLevel.NONE),
        ("chore!: drop py3.10", BumpLevel.MAJOR),
        ("BREAKING CHANGE: z", BumpLevel.MAJOR),
    ],
)
def test_classify_commit(title, level):
    assert classify_commit(title) is level


def test_classify_commit_accepts_parsed_and_rejects_other_types():
    assert classify_commit(CommitTitle("feat", "x")) is BumpLevel.MINOR
    with pytest.raises(TypeError):
        classify_commit(42)  # type: ignore[arg-type]


# --- Bump level aggregation ---------------------------------------------------


def test_determine_bump_picks_strongest_level():
    assert determine_bump(["docs: a", "fix: b", "feat: c"]) is BumpLevel.MINOR
    assert determine_bump(["fix: b", "refactor!: c", "feat: d"]) is BumpLevel.MAJOR


def test_determine_bump_is_order_independent():
    titles = ["fix: a", "feat: b", "docs: c"]
    assert determine_bump(titles) is determine_bump(list(reversed(titles)))


def test_determine_bump_empty_is_none():
    assert determine_bump([]) is BumpLevel.NONE
    assert determine_bump(iter(())) is BumpLevel.NONE


def test_determine_bump_strict_and_lenient():
    titles = ["Merge branch 'dev'", "fix: a"]
    with pytest.raises(ValueError):
        determine_bump(titles)
    assert determine_bump(titles, strict=False) is BumpLevel.PATCH


def test_determine_bump_rejects_bad_containers_and_items():
    with pytest.raises(TypeError):
        determine_bump("feat: a")
    with pytest.raises(TypeError):
        determine_bump(["feat: a", None], strict=False)  # type: ignore[list-item]


# --- Applying bumps -----------------------------------------------------------


@pytest.mark.parametrize(
    ("current", "level", "expected"),
    [
        ("1.2.3", BumpLevel.PATCH, "1.2.4"),
        ("1.2.3", BumpLevel.MINOR, "1.3.0"),
        ("1.2.3", BumpLevel.MAJOR, "2.0.0"),
        ("0.0.0", BumpLevel.PATCH, "0.0.1"),
        ("0.9.9", BumpLevel.MAJOR, "1.0.0"),
        ("1.2.3+build.7", BumpLevel.PATCH, "1.2.4"),
    ],
)
def test_apply_bump_stable(current, level, expected):
    assert str(apply_bump(current, level)) == expected


@pytest.mark.parametrize(
    ("current", "level", "expected"),
    [
        ("1.2.3-rc.1", BumpLevel.PATCH, "1.2.3"),
        ("1.2.0-rc.1", BumpLevel.MINOR, "1.2.0"),
        ("1.2.3-rc.1", BumpLevel.MINOR, "1.3.0"),
        ("2.0.0-rc.1", BumpLevel.MAJOR, "2.0.0"),
        ("2.0.0-rc.1", BumpLevel.PATCH, "2.0.0"),
        ("2.1.0-rc.1", BumpLevel.MAJOR, "3.0.0"),
    ],
)
def test_apply_bump_promotes_pending_prerelease(current, level, expected):
    assert str(apply_bump(current, level)) == expected


@pytest.mark.parametrize(
    ("current", "level", "channel", "expected"),
    [
        ("1.2.3", BumpLevel.MINOR, "rc", "1.3.0-rc.1"),
        ("1.3.0-rc.1", BumpLevel.MINOR, "rc", "1.3.0-rc.2"),
        ("1.3.0-rc.9", BumpLevel.PATCH, "rc", "1.3.0-rc.10"),
        ("1.3.0-alpha.4", BumpLevel.MINOR, "beta", "1.3.0-beta.1"),
        ("1.3.0-rc.2", BumpLevel.MAJOR, "rc", "2.0.0-rc.1"),
        ("1.3.0-rc", BumpLevel.PATCH, "rc", "1.3.0-rc.1"),
    ],
)
def test_apply_bump_into_prerelease_channel(current, level, channel, expected):
    assert str(apply_bump(current, level, prerelease=channel)) == expected


def test_apply_bump_none_returns_current():
    v = Version.parse("1.2.3-rc.1+meta")
    assert apply_bump(v, BumpLevel.NONE) is v
    assert apply_bump(v, BumpLevel.NONE, prerelease="rc") is v


def test_apply_bump_rejects_channel_regression():
    with pytest.raises(ValueError, match="would not advance"):
        apply_bump("1.3.0-beta.2", BumpLevel.MINOR, prerelease="alpha")


@pytest.mark.parametrize("channel", ["", "1", "rc.1", "r c", "rc+1"])
def test_apply_bump_rejects_invalid_channel(channel):
    with pytest.raises(ValueError):
        apply_bump("1.0.0", BumpLevel.PATCH, prerelease=channel)


def test_apply_bump_rejects_bad_argument_types():
    with pytest.raises(TypeError):
        apply_bump("1.0.0", 1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        apply_bump("1.0.0", BumpLevel.PATCH, prerelease=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        apply_bump(None, BumpLevel.PATCH)  # type: ignore[arg-type]


# --- End to end ---------------------------------------------------------------


def test_bump_version_happy_path():
    result = bump_version("1.4.2", ["fix(cli): flag", "feat: new export", "docs: x"])
    assert result == BumpResult(
        current=Version(1, 4, 2),
        next=Version(1, 5, 0),
        level=BumpLevel.MINOR,
    )
    assert result.changed is True


def test_bump_version_breaking_change_with_prerelease():
    result = bump_version(Version(1, 4, 2), ["feat!: rewrite"], prerelease="rc")
    assert str(result.next) == "2.0.0-rc.1"
    assert result.level is BumpLevel.MAJOR


def test_bump_version_without_releasable_commits():
    result = bump_version("1.4.2", [])
    assert result.next == result.current
    assert result.level is BumpLevel.NONE
    assert result.changed is False


def test_bump_version_lenient_records_skipped_in_order():
    titles = ["wip", "fix: a", "Merge pull request #1", "chore: b"]
    result = bump_version("0.1.0", titles, strict=False)
    assert str(result.next) == "0.1.1"
    assert result.skipped == ("wip", "Merge pull request #1")


def test_bump_version_strict_raises_on_malformed_title():
    with pytest.raises(ValueError, match="conventional commit"):
        bump_version("0.1.0", ["fix: a", "oops"])


def test_bump_version_rejects_invalid_current():
    with pytest.raises(ValueError):
        bump_version("1.0", ["fix: a"])
