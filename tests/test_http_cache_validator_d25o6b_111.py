import unittest

from repo_ready.http_cache_validator_d25o6b_111 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)

T0 = 1_000_000  # response_time / request_time baseline (epoch seconds)


def _decide(req="", resp="", *, shared=True, now=T0, **kw):
    kw.setdefault("request_time", T0)
    kw.setdefault("response_time", T0)
    return decide(req, resp, shared=shared, now=now, **kw)


class TestParseCaseInsensitive(unittest.TestCase):
    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("Max-Age=60, S-MAXAGE=30, NO-Cache, No-STORE")
        self.assertEqual(cc.value("max-age"), 60)
        self.assertEqual(cc.value("MAX-AGE"), 60)
        self.assertEqual(cc.value("s-maxage"), 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_stale_while_revalidate_immutable_private_public(self):
        cc = parse_cache_control("STALE-WHILE-REVALIDATE=10, Immutable, PRIVATE, public")
        self.assertEqual(cc.value("stale-while-revalidate"), 10)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)

    def test_request_min_fresh_and_must_revalidate(self):
        cc = parse_cache_control("min-fresh=5, Must-Revalidate")
        self.assertEqual(cc.value("min-fresh"), 5)
        self.assertTrue(cc.must_revalidate)

    def test_quoted_delta_seconds_accepted(self):
        cc = parse_cache_control('max-age="120"')
        self.assertEqual(cc.value("max-age"), 120)
        self.assertFalse(cc.is_malformed("max-age"))

    def test_quoted_string_with_comma_does_not_split(self):
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age=5')
        self.assertTrue(cc.private)
        self.assertEqual(cc.value("max-age"), 5)

    def test_multiple_header_lines_joined(self):
        cc = parse_cache_control(["max-age=1", "no-store"])
        self.assertEqual(cc.value("max-age"), 1)
        self.assertTrue(cc.no_store)

    def test_empty_and_none(self):
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_unknown_directive_ignored(self):
        cc = parse_cache_control("x-custom=1, max-age=3")
        self.assertEqual(cc.value("max-age"), 3)


class TestSMaxageOverride(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_over_max_age(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)

    def test_private_cache_ignores_s_maxage(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_private_cache_ignores_s_maxage_when_max_age_missing(self):
        cc = parse_cache_control("s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_shared_cache_s_maxage_zero_is_stale_even_with_max_age(self):
        cc = parse_cache_control("max-age=500, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_decision_shared_vs_private_differ(self):
        resp = "max-age=10, s-maxage=100"
        shared = _decide("", resp, shared=True, now=T0 + 50)
        private = _decide("", resp, shared=False, now=T0 + 50)
        self.assertEqual(shared.action, "store_fresh")
        self.assertEqual(private.action, "revalidate")


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_bypasses_even_with_max_age(self):
        d = _decide("", "no-store, max-age=600", now=T0 + 1)
        self.assertEqual(d.action, "bypass")

    def test_request_no_store_bypasses_fresh_response(self):
        d = _decide("no-store", "max-age=600", now=T0 + 1)
        self.assertEqual(d.action, "bypass")

    def test_no_store_beats_stale_while_revalidate(self):
        d = _decide("", "no-store, max-age=1, stale-while-revalidate=100", now=T0 + 5)
        self.assertEqual(d.action, "bypass")

    def test_no_store_beats_no_cache(self):
        d = _decide("", "no-store, no-cache", now=T0)
        self.assertEqual(d.action, "bypass")

    def test_private_response_bypassed_in_shared_cache_only(self):
        self.assertEqual(
            _decide("", "private, max-age=600", shared=True, now=T0).action, "bypass"
        )
        self.assertEqual(
            _decide("", "private, max-age=600", shared=False, now=T0).action,
            "store_fresh",
        )


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_stale_inside_window_serves_stale(self):
        d = _decide("", "max-age=10, stale-while-revalidate=30", now=T0 + 25)
        self.assertEqual(d.action, "serve_stale")
        self.assertEqual(d.age, 25)
        self.assertEqual(d.lifetime, 10)

    def test_stale_at_window_edge_still_serves_stale(self):
        d = _decide("", "max-age=10, stale-while-revalidate=30", now=T0 + 40)
        self.assertEqual(d.action, "serve_stale")

    def test_stale_past_window_revalidates(self):
        d = _decide("", "max-age=10, stale-while-revalidate=30", now=T0 + 41)
        self.assertEqual(d.action, "revalidate")

    def test_fresh_within_lifetime_is_store_fresh_not_serve_stale(self):
        d = _decide("", "max-age=10, stale-while-revalidate=30", now=T0 + 5)
        self.assertEqual(d.action, "store_fresh")

    def test_no_cache_disables_stale_while_revalidate(self):
        d = _decide("", "no-cache, max-age=10, stale-while-revalidate=30", now=T0 + 15)
        self.assertEqual(d.action, "revalidate")

    def test_must_revalidate_disables_stale_while_revalidate(self):
        d = _decide("", "must-revalidate, max-age=10, stale-while-revalidate=30", now=T0 + 15)
        self.assertEqual(d.action, "revalidate")

    def test_malformed_stale_while_revalidate_gives_no_window(self):
        d = _decide("", "max-age=10, stale-while-revalidate=-5", now=T0 + 11)
        self.assertEqual(d.action, "revalidate")


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed_and_stale(self):
        cc = parse_cache_control("max-age=-1")
        self.assertTrue(cc.is_malformed("max-age"))
        self.assertIsNone(cc.value("max-age"))
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_non_integer_max_age_is_malformed(self):
        for raw in ("max-age=1.5", "max-age=1e3", "max-age=0x10", "max-age=+5", "max-age=abc"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(raw)
                self.assertTrue(cc.is_malformed("max-age"))
                self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_missing_value_is_malformed(self):
        self.assertTrue(parse_cache_control("max-age").is_malformed("max-age"))
        self.assertTrue(parse_cache_control("max-age=").is_malformed("max-age"))
        self.assertTrue(parse_cache_control('max-age=""').is_malformed("max-age"))

    def test_quoted_non_digit_is_malformed(self):
        self.assertTrue(parse_cache_control('max-age="-3"').is_malformed("max-age"))
        self.assertTrue(parse_cache_control('max-age="5s"').is_malformed("max-age"))

    def test_malformed_s_maxage_in_shared_cache_does_not_fall_back_to_max_age(self):
        cc = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertTrue(cc.is_malformed("s-maxage"))
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_ignored_by_private_cache(self):
        cc = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_malformed_s_maxage_makes_shared_decision_stale(self):
        d = _decide("", "max-age=600, s-maxage=oops", now=T0 + 1)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.lifetime, 0)

    def test_malformed_max_age_in_private_decision_is_stale(self):
        d = _decide("", "max-age=x", shared=False, now=T0)
        self.assertEqual(d.action, "revalidate")

    def test_conflicting_duplicate_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertTrue(cc.is_malformed("max-age"))
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_identical_duplicate_max_age_is_fine(self):
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertFalse(cc.is_malformed("max-age"))
        self.assertEqual(cc.value("max-age"), 10)

    def test_malformed_request_max_age_forces_revalidation(self):
        d = _decide("max-age=-1", "max-age=600", now=T0 + 1)
        self.assertEqual(d.action, "revalidate")

    def test_malformed_age_header_counts_as_stale(self):
        self.assertIsNone(parse_age("-4"))
        self.assertIsNone(parse_age("soon"))
        self.assertIsNone(parse_age(""))
        d = _decide("", "max-age=600", age_malformed=True, now=T0 + 1)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.age, MAX_DELTA_SECONDS + 1)

    def test_valid_age_header_parsed(self):
        self.assertEqual(parse_age('"42"'), 42)
        self.assertEqual(parse_age("42"), 42)

    def test_never_raises_on_odd_input(self):
        for raw in (None, 42, [None], ",,,", "=", "=5", '"', "max-age=\"", "\\"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(raw)
                self.assertIsInstance(cc, CacheControl)

    def test_expires_invalid_counts_as_expired(self):
        cc = parse_cache_control("")
        self.assertEqual(
            freshness_lifetime(cc, shared=True, date=T0, expires=None, expires_present=True), 0
        )


class TestDeltaClamp(unittest.TestCase):
    def test_value_above_2_31_counts_as_2_31(self):
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.value("max-age"), MAX_DELTA_SECONDS)
        self.assertEqual(freshness_lifetime(cc, shared=False), 2**31)

    def test_value_exactly_2_31_unchanged(self):
        cc = parse_cache_control("max-age=2147483648")
        self.assertEqual(cc.value("max-age"), 2**31)

    def test_value_below_limit_unchanged(self):
        self.assertEqual(parse_cache_control("max-age=2147483647").value("max-age"), 2**31 - 1)


class TestFreshnessAndAge(unittest.TestCase):
    def test_expires_heuristic_used_without_max_age(self):
        cc = parse_cache_control("")
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 60, expires_present=True),
            60,
        )

    def test_max_age_beats_expires(self):
        cc = parse_cache_control("max-age=5")
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 60, expires_present=True),
            5,
        )

    def test_current_age_includes_resident_time(self):
        self.assertEqual(current_age(request_time=T0, response_time=T0, now=T0 + 7), 7)

    def test_current_age_uses_apparent_age_from_date(self):
        age = current_age(request_time=T0, response_time=T0, now=T0 + 1, date=T0 - 30)
        self.assertEqual(age, 31)

    def test_current_age_uses_age_header_when_larger(self):
        age = current_age(request_time=T0, response_time=T0, now=T0, age_value=50)
        self.assertEqual(age, 50)

    def test_fresh_when_age_below_lifetime(self):
        d = _decide("", "max-age=10", now=T0 + 9)
        self.assertEqual((d.action, d.age, d.lifetime), ("store_fresh", 9, 10))

    def test_stale_at_exact_lifetime(self):
        self.assertEqual(_decide("", "max-age=10", now=T0 + 10).action, "revalidate")

    def test_zero_lifetime_is_stale(self):
        self.assertEqual(_decide("", "max-age=0", now=T0).action, "revalidate")

    def test_request_max_age_limits_freshness(self):
        self.assertEqual(_decide("max-age=5", "max-age=600", now=T0 + 6).action, "revalidate")
        self.assertEqual(_decide("max-age=5", "max-age=600", now=T0 + 4).action, "store_fresh")

    def test_request_min_fresh(self):
        self.assertEqual(_decide("min-fresh=20", "max-age=30", now=T0 + 15).action, "revalidate")
        self.assertEqual(_decide("min-fresh=10", "max-age=30", now=T0 + 15).action, "store_fresh")

    def test_request_no_cache_forces_revalidation(self):
        self.assertEqual(_decide("no-cache", "max-age=600", now=T0).action, "revalidate")

    def test_response_no_cache_forces_revalidation(self):
        self.assertEqual(_decide("", "no-cache, max-age=600", now=T0).action, "revalidate")

    def test_immutable_parsed_and_response_still_fresh_within_lifetime(self):
        d = _decide("", "max-age=600, immutable", now=T0 + 1)
        self.assertEqual(d.action, "store_fresh")


if __name__ == "__main__":
    unittest.main()
