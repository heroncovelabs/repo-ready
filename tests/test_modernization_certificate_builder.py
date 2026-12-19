import json

import pytest

from repo_ready.modernization_certificate_builder import (
    FORBIDDEN_KEYS,
    REDACTED,
    SCHEMA_VERSION,
    build_modernization_certificate,
    certificate_digest,
    render_certificate_html,
    verify_certificate_digest,
)


def delivery(**overrides):
    base = {
        "id": "C-1",
        "repo": "acme/api",
        "title": "upgrade runtime",
        "grade": "graded",
        "status": "completed",
        "receipt_id": "rcpt-1",
        "checks": [
            {"name": "pytest", "status": "passed"},
            {"name": "lint", "status": "passed"},
        ],
        "merged_without_repair": True,
    }
    base.update(overrides)
    return base


def test_happy_path_certifies_completed_graded_contract():
    cert = build_modernization_certificate({"name": "Q3"}, [delivery()])

    assert cert["schema_version"] == SCHEMA_VERSION
    assert cert["campaign"] == "Q3"
    assert len(cert["contracts"]) == 1
    contract = cert["contracts"][0]
    assert contract["id"] == "C-1"
    assert contract["receipt_id"] == "rcpt-1"
    assert contract["grade"] == "graded"
    assert contract["status"] == "completed"
    assert contract["checks_passed"] == 2
    assert contract["checks_failed"] == 0
    assert contract["merged_without_repair"] is True
    assert cert["totals"] == {
        "contracts": 1,
        "completed": 1,
        "graded": 1,
        "checks": 2,
        "checks_passed": 2,
        "checks_failed": 0,
        "merged_without_repair": 1,
    }
    assert cert["all_merged_without_repair"] is True
    assert verify_certificate_digest(cert)


def test_non_graded_and_incomplete_deliveries_are_skipped():
    deliveries = [
        delivery(id="C-1"),
        delivery(id="C-2", grade="ungraded"),
        delivery(id="C-3", status="in_progress"),
        delivery(id="C-4", grade="", status=""),
        "not a mapping",
        None,
    ]
    cert = build_modernization_certificate({}, deliveries)

    assert [c["id"] for c in cert["contracts"]] == ["C-1"]
    assert cert["totals"]["contracts"] == 1


def test_grade_and_status_are_case_insensitive():
    cert = build_modernization_certificate({}, [delivery(grade="GRADED", status="Completed")])
    assert cert["totals"]["contracts"] == 1


def test_contracts_and_checks_are_sorted_deterministically():
    deliveries = [
        delivery(id="C-2", checks=[{"name": "z", "status": "passed"}]),
        delivery(id="C-1", checks=[{"name": "b", "status": "passed"}, {"name": "a", "status": "failed"}]),
    ]
    cert = build_modernization_certificate({}, deliveries)

    assert [c["id"] for c in cert["contracts"]] == ["C-1", "C-2"]
    assert [c["name"] for c in cert["contracts"][0]["checks"]] == ["a", "b"]
    assert cert["contracts"][0]["checks_passed"] == 1
    assert cert["contracts"][0]["checks_failed"] == 1


def test_input_order_does_not_change_digest():
    a = build_modernization_certificate({"name": "Q3"}, [delivery(id="C-1"), delivery(id="C-2")])
    b = build_modernization_certificate({"name": "Q3"}, [delivery(id="C-2"), delivery(id="C-1")])
    assert a["digest"] == b["digest"]


def test_digest_is_canonical_sha256_of_certificate_without_digest():
    import hashlib

    cert = build_modernization_certificate({"name": "Q3"}, [delivery()])
    payload = {k: v for k, v in cert.items() if k != "digest"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert cert["digest"] == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert len(cert["digest"]) == 64
    assert cert["digest"] == certificate_digest(cert)


def test_tampering_breaks_digest():
    cert = build_modernization_certificate({"name": "Q3"}, [delivery()])
    cert["contracts"][0]["receipt_id"] = "rcpt-2"
    assert verify_certificate_digest(cert) is False


def test_verify_rejects_missing_or_malformed_digest():
    cert = build_modernization_certificate({}, [delivery()])
    assert verify_certificate_digest({}) is False
    assert verify_certificate_digest({"digest": "not-a-digest"}) is False
    assert verify_certificate_digest({"digest": 42}) is False


def test_unknown_check_statuses_are_dropped():
    cert = build_modernization_certificate(
        {},
        [delivery(checks=[{"name": "pytest", "status": "passed"}, {"name": "x", "status": "flaky"}, {"status": "passed"}])],
    )
    contract = cert["contracts"][0]
    assert contract["checks"] == [{"name": "pytest", "status": "passed"}]
    assert cert["totals"]["checks"] == 1


def test_merged_without_repair_false_marks_certificate_partial():
    cert = build_modernization_certificate(
        {}, [delivery(id="C-1"), delivery(id="C-2", merged_without_repair=False)]
    )
    assert cert["totals"]["merged_without_repair"] == 1
    assert cert["all_merged_without_repair"] is False


def test_empty_deliveries_produce_empty_certificate():
    cert = build_modernization_certificate({"name": "Q3"}, [])
    assert cert["contracts"] == []
    assert cert["totals"]["contracts"] == 0
    assert cert["all_merged_without_repair"] is False
    assert verify_certificate_digest(cert)


def test_campaign_deliveries_used_when_argument_empty():
    cert = build_modernization_certificate({"campaign": "Q3", "deliveries": [delivery()]}, [])
    assert cert["campaign"] == "Q3"
    assert cert["totals"]["contracts"] == 1


def test_model_and_provider_names_never_appear():
    cert = build_modernization_certificate(
        {"name": "Q3", "model": "gpt-4", "provider": "openai"},
        [
            delivery(
                model="claude-3",
                provider="anthropic",
                title="migrated with OpenAI tooling",
                repo="acme/api",
            )
        ],
    )
    text = json.dumps(cert).lower()
    for name in ("gpt-4", "openai", "claude", "anthropic"):
        assert name not in text
    assert REDACTED in cert["contracts"][0]["title"]
    for key in FORBIDDEN_KEYS:
        assert key not in cert
        assert key not in cert["contracts"][0]


def test_build_rejects_bad_arguments():
    with pytest.raises(TypeError):
        build_modernization_certificate([], [])
    with pytest.raises(TypeError):
        build_modernization_certificate({}, "nope")


def test_render_html_is_self_contained_and_escaped():
    cert = build_modernization_certificate(
        {"name": "<script>alert(1)</script>"},
        [delivery(title="a & b <b>", repo="acme/api")],
    )
    page = render_certificate_html(cert)

    assert page.startswith("<!DOCTYPE html>")
    assert page.rstrip().endswith("</html>")
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "a &amp; b &lt;b&gt;" in page
    assert cert["digest"] in page
    assert "verified" in page
    assert "http://" not in page and "https://" not in page
    assert "<link" not in page and "<script" not in page


def test_render_html_marks_tampered_certificate_unverified():
    cert = build_modernization_certificate({}, [delivery()])
    cert["totals"]["checks"] = 99
    page = render_certificate_html(cert)
    assert "unverified" in page


def test_render_html_handles_empty_certificate():
    page = render_certificate_html({})
    assert "No completed graded contracts were certified." in page
    assert "unavailable" in page


def test_render_html_rejects_non_mapping():
    with pytest.raises(TypeError):
        render_certificate_html([])


def test_render_html_is_deterministic():
    cert = build_modernization_certificate({"name": "Q3"}, [delivery()])
    assert render_certificate_html(cert) == render_certificate_html(cert)
