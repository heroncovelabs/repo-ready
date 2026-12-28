import dataclasses

import pytest

from repo_ready.d28f_semver_bump_094 import (
    BUMP_MAJOR,
    BUMP_MINOR,
    BUMP_NONE,
    BUMP_PATCH,
    BumpResult,
    ParsedCommit,
    Version,
    format_version,
    next_version,
    parse_commit_title,
    parse_version,
)


# ---- parse_version / format_version -------------------------------------


def test_parse_plain_version():
    assert parse_version("1.2.3") == Version(1, 2, 3, ())


def test_parse_zero_version():
    assert parse_version("0.0.0") == Version(0, 0, 0)


def test_parse_prerelease_and_build_metadata_ignored():
    v = parse_version("1.0.0-rc.1+build.5")
    assert v == Version(1, 0, 0, ("rc", "1"))
    assert format_version(v) == "1.0.0-rc.1"


def test_parse_prerelease_numeric_zero_allowed():
    assert parse_version("1.0.0-0").prerelease == ("0",)


def test_parse_large_integers_are_exact():
    big = 10**30
    assert parse_version(f"{big}.0.0").major == big


@pytest.mark.parametrize(
    "text",
    ["", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.03", "v1.2.3", " 1.2.3",
     "1.2.3 ", "1.2.3-", "1.2.3-01", "1.2.3-a..b", "1.2.3+", "1.2.-3"],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 1, 1.5, b"1.0.0", ["1.0.0"], ("1", 0, 0)])
def test_parse_version_rejects_non_str(value):
    with pytest.raises(TypeError):
        parse_version(value)


def test_format_version_roundtrip():
    text = "2.10.0-alpha.beta.3"
    assert format_version(parse_version(text)) == text


def test_format_version_rejects_non_version():
    with pytest.raises(TypeError):
        format_version("1.0.0")


# ---- Version validation -------------------------------------------------


@pytest.mark.parametrize("kwargs", [
    {"major": True}, {"minor": 1.0}, {"patch": "1"}, {"major": None},
])
def test_version_rejects_non_int_components(kwargs):
    base = {"major": 1, "minor": 0, "patch": 0}
    base.update(kwargs)
    with pytest.raises(TypeError):
        Version(**base)


def test_version_rejects_negative_component():
    with pytest.raises(ValueError):
        Version(-1, 0, 0)


def test_version_rejects_list_prerelease():
    with pytest.raises(TypeError):
        Version(1, 0, 0, ["rc", "1"])


def test_version_rejects_non_str_prerelease_identifier():
    with pytest.raises(TypeError):
        Version(1, 0, 0, (1,))


def test_version_rejects_invalid_prerelease_identifier():
    with pytest.raises(ValueError):
        Version(1, 0, 0, ("rc.1",))


def test_version_rejects_leading_zero_numeric_identifier():
    with pytest.raises(ValueError):
        Version(1, 0, 0, ("01",))


def test_version_is_frozen():
    v = Version(1, 0, 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.major = 2  # type: ignore[misc]


# ---- parse_commit_title -------------------------------------------------


def test_parse_simple_feat():
    assert parse_commit_title("feat: add thing") == ParsedCommit("feat", None, False, "add thing")


def test_parse_scope_and_breaking_bang():
    assert parse_commit_title("fix(api)!: drop field") == ParsedCommit(
        "fix", "api", True, "drop field")


def test_parse_bang_without_scope():
    assert parse_commit_title("chore!: x").breaking is True


def test_parse_malformed_titles_return_none():
    bad = [
        "", "feat", "feat:", "feat: ", "feat:x", "Feat: x", "feat(): x",
        "feat(a)(b): x", "1feat: x", " feat: x", "feat: x ", "feat: x\nmore",
        "fe at: x", "feat(a\nb): x",
    ]
    for title in bad:
        assert parse_commit_title(title) is None, title


@pytest.mark.parametrize("value", [None, 5, b"feat: x", ["feat: x"]])
def test_parse_commit_title_rejects_non_str(value):
    with pytest.raises(TypeError):
        parse_commit_title(value)


# ---- next_version: bump levels ------------------------------------------


def test_feat_bumps_minor():
    r = next_version("1.2.3", ["feat: x"])
    assert r.bump == BUMP_MINOR
    assert format_version(r.version) == "1.3.0"


def test_fix_bumps_patch():
    r = next_version("1.2.3", ["fix: x"])
    assert r.bump == BUMP_PATCH
    assert format_version(r.version) == "1.2.4"


def test_perf_bumps_patch():
    assert next_version("1.2.3", ["perf: x"]).bump == BUMP_PATCH


def test_breaking_bang_bumps_major():
    r = next_version("1.2.3", ["fix(core)!: x"])
    assert r.bump == BUMP_MAJOR
    assert format_version(r.version) == "2.0.0"


def test_breaking_non_feat_type_bumps_major():
    assert next_version("1.2.3", ["docs!: x"]).bump == BUMP_MAJOR


def test_other_types_do_not_bump():
    r = next_version("1.2.3", ["docs: x", "chore: y", "ci: z"])
    assert r.bump == BUMP_NONE
    assert format_version(r.version) == "1.2.3"


def test_strongest_bump_wins_regardless_of_order():
    a = next_version("1.2.3", ["fix: a", "feat: b", "docs: c"])
    b = next_version("1.2.3", ["docs: c", "feat: b", "fix: a"])
    assert a.bump == b.bump == BUMP_MINOR
    assert a.version == b.version == Version(1, 3, 0)


def test_major_beats_minor_and_patch():
    r = next_version("1.2.3", ["feat: a", "fix!: b", "fix: c"])
    assert r.bump == BUMP_MAJOR
    assert r.version == Version(2, 0, 0)


def test_minor_bump_resets_patch():
    assert next_version("1.2.9", ["feat: a"]).version == Version(1, 3, 0)


def test_empty_titles_leave_version_unchanged():
    r = next_version("1.2.3", [])
    assert r.bump == BUMP_NONE
    assert r.version == Version(1, 2, 3)
    assert r.commits == ()
    assert r.malformed == ()


def test_accepts_version_object_and_tuple_titles():
    r = next_version(Version(0, 1, 0), ("feat: a",))
    assert r.version == Version(0, 2, 0)
    assert r.current == Version(0, 1, 0)


def test_zero_major_breaking_goes_to_one():
    assert next_version("0.9.4", ["feat!: x"]).version == Version(1, 0, 0)


def test_boundary_large_patch_increments_exactly():
    big = 10**20
    assert next_version(f"1.0.{big}", ["fix: x"]).version == Version(1, 0, big + 1)


def test_result_is_bump_result_with_parsed_commits():
    r = next_version("1.0.0", ["fix(a): one", "not a title"])
    assert isinstance(r, BumpResult)
    assert r.commits == (ParsedCommit("fix", "a", False, "one"),)


# ---- malformed records ---------------------------------------------------


def test_malformed_titles_reported_in_input_order_and_ignored():
    r = next_version("1.0.0", ["bogus", "fix: real", "Nope: x", ""])
    assert r.malformed == ("bogus", "Nope: x", "")
    assert r.bump == BUMP_PATCH
    assert r.version == Version(1, 0, 1)


def test_only_malformed_titles_leave_version_unchanged():
    r = next_version("1.0.0", ["bogus"])
    assert r.bump == BUMP_NONE
    assert r.malformed == ("bogus",)


def test_non_str_title_raises_type_error():
    with pytest.raises(TypeError):
        next_version("1.0.0", ["fix: ok", 3])


def test_non_str_title_none_raises_type_error():
    with pytest.raises(TypeError):
        next_version("1.0.0", [None])


def test_non_str_title_list_raises_type_error():
    with pytest.raises(TypeError):
        next_version("1.0.0", [["fix: x"]])


def test_titles_none_raises_type_error():
    with pytest.raises(TypeError):
        next_version("1.0.0", None)


def test_titles_single_string_raises_type_error():
    with pytest.raises(TypeError):
        next_version("1.0.0", "fix: x")


def test_titles_bytes_raises_type_error():
    with pytest.raises(TypeError):
        next_version("1.0.0", b"fix: x")


def test_titles_non_iterable_raises_type_error():
    with pytest.raises(TypeError):
        next_version("1.0.0", 42)


def test_current_invalid_string_raises_value_error():
    with pytest.raises(ValueError):
        next_version("1.0", [])


def test_current_wrong_type_raises_type_error():
    with pytest.raises(TypeError):
        next_version(None, [])
    with pytest.raises(TypeError):
        next_version((1, 0, 0), [])


# ---- prerelease handling -------------------------------------------------


def test_prerelease_starts_at_one():
    r = next_version("1.2.3", ["feat: x"], prerelease="rc")
    assert format_version(r.version) == "1.3.0-rc.1"


def test_prerelease_increments_existing_counter():
    r = next_version("1.3.0-rc.1", ["fix: x"], prerelease="rc")
    assert format_version(r.version) == "1.3.0-rc.2"


def test_prerelease_counter_resets_for_new_core():
    r = next_version("1.3.1-rc.4", ["feat: x"], prerelease="rc")
    assert format_version(r.version) == "1.4.0-rc.1"


def test_prerelease_same_core_keeps_counting():
    r = next_version("1.3.0-rc.4", ["feat: x"], prerelease="rc")
    assert format_version(r.version) == "1.3.0-rc.5"


def test_prerelease_label_change_restarts_counter():
    r = next_version("1.3.0-alpha.4", ["fix: x"], prerelease="rc")
    assert format_version(r.version) == "1.3.0-rc.1"


def test_prerelease_label_change_keeps_nonzero_core():
    r = next_version("1.3.1-alpha.4", ["fix: x"], prerelease="rc")
    assert format_version(r.version) == "1.3.1-rc.1"


def test_prerelease_non_numeric_suffix_restarts_counter():
    r = next_version("1.3.0-rc.x", ["fix: x"], prerelease="rc")
    assert format_version(r.version) == "1.3.0-rc.1"


def test_prerelease_with_no_commits_leaves_version_unchanged():
    r = next_version("1.3.0-rc.1", ["docs: x"], prerelease="rc")
    assert format_version(r.version) == "1.3.0-rc.1"


def test_patch_release_from_prerelease_keeps_core():
    r = next_version("1.3.0-rc.2", ["fix: x"])
    assert format_version(r.version) == "1.3.0"


def test_minor_release_from_prerelease_with_zero_patch_keeps_core():
    r = next_version("2.1.0-rc.1", ["feat: x"])
    assert format_version(r.version) == "2.1.0"


def test_minor_release_from_prerelease_with_nonzero_patch_bumps_minor():
    r = next_version("2.1.1-rc.1", ["feat: x"])
    assert format_version(r.version) == "2.2.0"


def test_major_release_from_prerelease_keeps_core_when_minor_patch_zero():
    r = next_version("2.0.0-rc.1", ["feat!: x"])
    assert format_version(r.version) == "2.0.0"


def test_major_release_from_prerelease_with_minor_bumps_major():
    r = next_version("2.1.0-rc.1", ["feat!: x"])
    assert format_version(r.version) == "3.0.0"


def test_plain_release_drops_prerelease_on_bump():
    r = next_version("1.3.1-rc.2", ["feat: x"])
    assert format_version(r.version) == "1.4.0"


@pytest.mark.parametrize("label", ["", "1", "rc.1", "r c", "01x!", 5, b"rc"])
def test_invalid_prerelease_label_rejected(label):
    with pytest.raises((TypeError, ValueError)):
        next_version("1.0.0", ["fix: x"], prerelease=label)


def test_prerelease_none_means_plain_release():
    r = next_version("1.0.0", ["fix: x"], prerelease=None)
    assert format_version(r.version) == "1.0.1"


def test_prerelease_label_with_hyphen_is_valid():
    r = next_version("1.0.0", ["fix: x"], prerelease="release-candidate")
    assert format_version(r.version) == "1.0.1-release-candidate.1"


# ---- determinism ---------------------------------------------------------


def test_repeated_calls_are_deterministic():
    titles = ["feat(a): x", "bogus", "fix!: y"]
    assert next_version("1.0.0", titles) == next_version("1.0.0", titles)


def test_commit_order_preserved_in_result():
    r = next_version("1.0.0", ["fix: b", "feat: a", "docs: c"])
    assert [c.description for c in r.commits] == ["b", "a", "c"]
