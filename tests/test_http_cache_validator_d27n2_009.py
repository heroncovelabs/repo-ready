import unittest
from email.utils import formatdate

from repo_ready.http_cache_validator_d27n2_009 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    compute_current_age,
    compute_freshness_lifetime,
    decide,
    parse_cache_control,
    parse_delta_seconds,
)

T0 = 1_700_000_000.0  # response arrival time used across tests


def http_date(ts: float) -> str:
    return formatdate(ts, usegmt=True)


def resp(cc: str | None = None, **extra: str) -> dict:
    headers = {"Date": http_date(T0)}
    if cc is not None:
        headers["Cache-Control"] = cc
    headers.update(extra)
    return headers


class TestParseCacheControl(unittest.TestCase):
    def test_max_age_name_and_value_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=60")
        self.assertTrue(cc.max_age)
        self.assertEqual(cc.get("max-age"), "60")

    def test_s_maxage_case_insensitive(self) -> None:
        cc = parse_cache_control("S-Maxage=30")
        self.assertTrue(cc.s_maxage)
        self.assertEqual(cc.get("s-maxage"), "30")

    def test_no_cache_case_insensitive(self) -> None:
        self.assertTrue(parse_cache_control("No-Cache").no_cache)

    def test_no_store_case_insensitive(self) -> None:
        self.assertTrue(parse_cache_control("NO-STORE").no_store)

    def test_stale_while_revalidate_case_insensitive(self) -> None:
        cc = parse_cache_control("Stale-While-Revalidate=5")
        self.assertTrue(cc.stale_while_revalidate)
        self.assertEqual(cc.get("stale-while-revalidate"), "5")

    def test_immutable_case_insensitive(self) -> None:
        self.assertTrue(parse_cache_control("IMMUTABLE").immutable)

    def test_private_case_insensitive(self) -> None:
        self.assertTrue(parse_cache_control("PRIVATE").private)

    def test_public_case_insensitive(self) -> None:
        self.assertTrue(parse_cache_control("Public").public)

    def test_multiple_header_lines_are_combined(self) -> None:
        cc = parse_cache_control(["max-age=10", "no-store"])
        self.assertTrue(cc.max_age)
        self.assertTrue(cc.no_store)

    def test_quoted_value_is_unwrapped(self) -> None:
        self.assertEqual(parse_cache_control('max-age="42"').get("max-age"), "42")

    def test_comma_inside_quotes_does_not_split(self) -> None:
        cc = parse_cache_control('private="a,b", max-age=5')
        self.assertTrue(cc.private)
        self.assertEqual(cc.get("max-age"), "5")

    def test_empty_and_none_headers(self) -> None:
        self.assertEqual(parse_cache_control(None).directives, {})
        self.assertEqual(parse_cache_control("").directives, {})

    def test_conflicting_duplicate_is_marked_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(parse_delta_seconds(cc.get("max-age")))

    def test_identical_duplicate_is_accepted(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(parse_delta_seconds(cc.get("max-age")), 10)


class TestDeltaSeconds(unittest.TestCase):
    def test_digits_parse(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("3600"), 3600)

    def test_quoted_digits_parse(self) -> None:
        self.assertEqual(parse_delta_seconds('"120"'), 120)

    def test_above_2_pow_31_clamps(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds(str(2**40)), 2**31)

    def test_exactly_2_pow_31_is_kept(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_negative_is_malformed(self) -> None:
        self.assertIsNone(parse_delta_seconds("-1"))

    def test_non_digit_is_malformed(self) -> None:
        for raw in ["1.5", "abc", "1e3", "+5", " ", "", "0x10", "١٢"]:
            with self.subTest(raw=raw):
                self.assertIsNone(parse_delta_seconds(raw))

    def test_missing_is_malformed(self) -> None:
        self.assertIsNone(parse_delta_seconds(None))


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_used(self) -> None:
        self.assertEqual(
            compute_freshness_lifetime(resp("max-age=60"), shared=False), 60
        )

    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        r = resp("max-age=60, s-maxage=300")
        self.assertEqual(compute_freshness_lifetime(r, shared=True), 300)

    def test_s_maxage_ignored_by_private_cache(self) -> None:
        r = resp("max-age=60, s-maxage=300")
        self.assertEqual(compute_freshness_lifetime(r, shared=False), 60)

    def test_s_maxage_only_private_cache_has_no_lifetime(self) -> None:
        self.assertEqual(
            compute_freshness_lifetime(resp("s-maxage=300"), shared=False), 0
        )

    def test_malformed_s_maxage_does_not_fall_back_in_shared_cache(self) -> None:
        for bad in ["s-maxage=-5", "s-maxage=abc", "s-maxage", 's-maxage="1.5"']:
            with self.subTest(bad=bad):
                r = resp(f"max-age=60, {bad}")
                self.assertEqual(compute_freshness_lifetime(r, shared=True), 0)

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        r = resp("max-age=60, s-maxage=-5")
        self.assertEqual(compute_freshness_lifetime(r, shared=False), 60)

    def test_expires_minus_date_used_without_max_age(self) -> None:
        r = resp(Expires=http_date(T0 + 120))
        self.assertEqual(compute_freshness_lifetime(r, shared=False), 120)

    def test_invalid_expires_is_expired(self) -> None:
        r = resp(Expires="not a date")
        self.assertEqual(compute_freshness_lifetime(r, shared=False), 0)

    def test_no_directives_no_lifetime(self) -> None:
        self.assertEqual(compute_freshness_lifetime(resp(), shared=True), 0)

    def test_malformed_max_age_gives_zero(self) -> None:
        for bad in ["max-age=-1", "max-age=x", "max-age"]:
            with self.subTest(bad=bad):
                r = resp(bad)
                self.assertEqual(compute_freshness_lifetime(r, shared=False), 0)

    def test_huge_max_age_clamped(self) -> None:
        r = resp("max-age=99999999999999")
        self.assertEqual(compute_freshness_lifetime(r, shared=False), 2**31)


class TestCurrentAge(unittest.TestCase):
    def test_age_zero_when_fresh_arrival(self) -> None:
        self.assertEqual(
            compute_current_age(resp(), response_time=T0, now=T0), 0
        )

    def test_resident_time_adds_to_age(self) -> None:
        self.assertEqual(
            compute_current_age(resp(), response_time=T0, now=T0 + 25), 25
        )

    def test_age_header_counts(self) -> None:
        r = resp(Age="100")
        self.assertEqual(compute_current_age(r, response_time=T0, now=T0 + 5), 105)

    def test_age_header_above_limit_clamps(self) -> None:
        r = resp(Age=str(2**40))
        self.assertEqual(
            compute_current_age(r, response_time=T0, now=T0), 2**31
        )

    def test_malformed_age_header_is_maximally_old(self) -> None:
        for bad in ["-3", "soon", "1.0"]:
            with self.subTest(bad=bad):
                r = resp(Age=bad)
                age = compute_current_age(r, response_time=T0, now=T0)
                self.assertEqual(age, 2**31)


class TestDecide(unittest.TestCase):
    def test_fresh_store_fresh_shared(self) -> None:
        d = decide(None, resp("max-age=60"), shared=True, response_time=T0, now=T0 + 10)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.freshness_lifetime, 60)
        self.assertEqual(d.current_age, 10)

    def test_stale_revalidates(self) -> None:
        d = decide(None, resp("max-age=60"), shared=False, response_time=T0, now=T0 + 61)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_s_maxage_expiry_in_shared_cache(self) -> None:
        # max-age would still be fresh at +61s, but shared cache uses s-maxage=30.
        r = resp("max-age=600, s-maxage=30")
        shared = decide(None, r, shared=True, response_time=T0, now=T0 + 61)
        private = decide(None, r, shared=False, response_time=T0, now=T0 + 61)
        self.assertEqual(shared.action, ACTION_REVALIDATE)
        self.assertEqual(private.action, ACTION_STORE_FRESH)

    def test_private_response_bypassed_in_shared_only(self) -> None:
        r = resp("private, max-age=60")
        self.assertEqual(
            decide(None, r, shared=True, response_time=T0, now=T0).action,
            ACTION_BYPASS,
        )
        self.assertEqual(
            decide(None, r, shared=False, response_time=T0, now=T0).action,
            ACTION_STORE_FRESH,
        )

    def test_public_response_stored_in_shared(self) -> None:
        r = resp("public, max-age=60")
        d = decide(None, r, shared=True, response_time=T0, now=T0)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_no_store_precedence_over_fresh_lifetime(self) -> None:
        r = resp("no-store, max-age=600, s-maxage=600")
        for shared in (True, False):
            with self.subTest(shared=shared):
                d = decide(None, r, shared=shared, response_time=T0, now=T0)
                self.assertEqual(d.action, ACTION_BYPASS)
                self.assertFalse(d.storable)

    def test_no_store_precedence_over_public(self) -> None:
        r = resp("public, no-store, max-age=600")
        self.assertEqual(
            decide(None, r, shared=True, response_time=T0, now=T0).action,
            ACTION_BYPASS,
        )

    def test_request_no_store_bypasses(self) -> None:
        req = {"Cache-Control": "no-store"}
        d = decide(req, resp("max-age=600"), shared=True, response_time=T0, now=T0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_is_case_insensitive_in_decision(self) -> None:
        d = decide(None, resp("NO-STORE"), shared=False, response_time=T0, now=T0)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_cache_always_revalidates(self) -> None:
        d = decide(None, resp("no-cache, max-age=600"), shared=False,
                   response_time=T0, now=T0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_no_cache_revalidates(self) -> None:
        req = {"Cache-Control": "No-Cache"}
        d = decide(req, resp("max-age=600"), shared=False, response_time=T0, now=T0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_stale_while_revalidate_serves_stale_inside_window(self) -> None:
        r = resp("max-age=60, stale-while-revalidate=30")
        d = decide(None, r, shared=False, response_time=T0, now=T0 + 80)
        self.assertEqual(d.action, ACTION_SERVE_STALE)
        self.assertEqual(d.current_age, 80)

    def test_stale_while_revalidate_window_expires(self) -> None:
        r = resp("max-age=60, stale-while-revalidate=30")
        d = decide(None, r, shared=False, response_time=T0, now=T0 + 90)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_stale_while_revalidate_malformed_is_ignored(self) -> None:
        for bad in ["stale-while-revalidate=-1", "stale-while-revalidate=x"]:
            with self.subTest(bad=bad):
                r = resp(f"max-age=60, {bad}")
                d = decide(None, r, shared=False, response_time=T0, now=T0 + 61)
                self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_stale_while_revalidate_does_not_help_no_cache(self) -> None:
        r = resp("no-cache, max-age=60, stale-while-revalidate=300")
        d = decide(None, r, shared=False, response_time=T0, now=T0 + 61)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_max_age_zero_forces_revalidation(self) -> None:
        req = {"Cache-Control": "max-age=0"}
        d = decide(req, resp("max-age=600"), shared=False, response_time=T0, now=T0 + 1)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_max_age_malformed_forces_revalidation(self) -> None:
        req = {"Cache-Control": "max-age=-4"}
        d = decide(req, resp("max-age=600"), shared=False, response_time=T0, now=T0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_response_headers_never_raise_and_revalidate(self) -> None:
        r = resp("max-age=-1, s-maxage=abc", Age="-9", Expires="garbage")
        for shared in (True, False):
            with self.subTest(shared=shared):
                d = decide(None, r, shared=shared, response_time=T0, now=T0)
                self.assertEqual(d.action, ACTION_REVALIDATE)
                self.assertEqual(d.freshness_lifetime, 0)

    def test_malformed_s_maxage_in_shared_is_stale_not_max_age(self) -> None:
        r = resp("max-age=600, s-maxage=-1")
        d = decide(None, r, shared=True, response_time=T0, now=T0 + 1)
        self.assertEqual(d.action, ACTION_REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 0)

    def test_malformed_s_maxage_in_private_uses_max_age(self) -> None:
        r = resp("max-age=600, s-maxage=-1")
        d = decide(None, r, shared=False, response_time=T0, now=T0 + 1)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_missing_directive_value_is_malformed_not_crash(self) -> None:
        r = resp("max-age")
        d = decide(None, r, shared=False, response_time=T0, now=T0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_no_headers_at_all_revalidates(self) -> None:
        d = decide(None, None, shared=True, response_time=T0, now=T0)
        self.assertEqual(d.action, ACTION_REVALIDATE)


if __name__ == "__main__":
    unittest.main()
