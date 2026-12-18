import pytest

from repo_ready.semver_tag_audit import audit_semver_tags, parse_semver_tag


def test_clean_monotonic_sequence():
    r = audit_semver_tags(["v0.1.0", "v0.2.0", "v1.0.0", "v1.0.1"])
    assert r["valid"] == ["v0.1.0", "v0.2.0", "v1.0.0", "v1.0.1"]
    assert r["malformed"] == []
    assert r["duplicates"] == []
    assert r["non_monotonic"] == []
    assert r["orphans"] == []
    assert r["monotonic"] is True
    assert r["ok"] is True


def test_empty_input_is_ok():
    r = audit_semver_tags([])
    assert r["valid"] == []
    assert r["ok"] is True
    assert r["monotonic"] is True


def test_valid_tags_sorted_in_valid_list():
    r = audit_semver_tags(["v1.0.0", "v0.9.9"])
    assert r["valid"] == ["v0.9.9", "v1.0.0"]
    assert r["non_monotonic"] == ["v0.9.9"]
    assert r["monotonic"] is False
    assert r["ok"] is False


def test_numeric_not_lexical_ordering():
    r = audit_semver_tags(["v1.2.0", "v1.10.0"])
    assert r["monotonic"] is True
    assert r["valid"] == ["v1.2.0", "v1.10.0"]


def test_duplicate_is_reported_and_non_monotonic():
    r = audit_semver_tags(["v1.0.0", "v1.0.0"])
    assert r["duplicates"] == ["v1.0.0"]
    assert r["non_monotonic"] == ["v1.0.0"]
    assert r["orphans"] == ["v1.0.0"]
    assert r["valid"] == ["v1.0.0"]
    assert r["ok"] is False


def test_out_of_order_flagged_as_orphan():
    r = audit_semver_tags(["v2.0.0", "v1.5.0", "v2.1.0"])
    assert r["non_monotonic"] == ["v1.5.0"]
    assert r["orphans"] == ["v1.5.0"]
    assert r["monotonic"] is False


@pytest.mark.parametrize(
    "bad",
    [
        "1.0.0",
        "v1.0",
        "v1.0.0.0",
        "v1.0.x",
        "V1.0.0",
        "v01.0.0",
        "v1.00.0",
        "v-1.0.0",
        "v1.0.0-rc1",
        "v1.0.0 ",
        " v1.0.0",
        "",
        "release-1.0.0",
    ],
)
def test_malformed_tags_flagged(bad):
    r = audit_semver_tags([bad])
    assert r["malformed"] == [bad]
    assert r["valid"] == []
    assert r["ok"] is False


def test_non_string_is_malformed():
    r = audit_semver_tags([None, 3])
    assert r["malformed"] == ["None", "3"]
    assert r["ok"] is False


def test_malformed_does_not_affect_monotonic_check():
    r = audit_semver_tags(["v1.0.0", "junk", "v1.1.0"])
    assert r["malformed"] == ["junk"]
    assert r["monotonic"] is True
    assert r["ok"] is False


def test_parse_semver_tag():
    assert parse_semver_tag("v3.2.1") == (3, 2, 1)
    assert parse_semver_tag("3.2.1") is None
    assert parse_semver_tag(None) is None


def test_accepts_generator():
    r = audit_semver_tags(t for t in ["v0.0.1", "v0.0.2"])
    assert r["ok"] is True
