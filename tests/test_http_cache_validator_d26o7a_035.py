import unittest

from repo_ready.http_cache_validator_d26o7a_035 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

DATE = "Wed, 21 Oct 2015 07:28:00 GMT"
DATE_TS = 1445412480.0


class ParseCacheControlTests(unittest.TestCase):
    def test_max_age_parsed(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.malformed, frozenset())

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, S-MaxAge=20, No-Cache, NO-STORE, Private, PUBLIC, Immutable")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)

    def test_stale_while_revalidate_parsed(self) -> None:
        cc = parse_cache_control("max-age=5, stale-while-revalidate=30")
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_immutable_and_must_revalidate_flags(self) -> None:
        cc = parse_cache_control("max-age=31536000, immutable, must-revalidate")
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.must_revalidate)
        self.assertFalse(cc.no_store)

    def test_quoted_delta_seconds_accepted(self) -> None:
        cc = parse_cache_control('max-age="120"')
        self.assertEqual(cc.max_age, 120)
        self.assertEqual(cc.malformed, frozenset())

    def test_quoted_field_list_does_not_split_on_comma(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age=7')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 7)
        self.assertEqual(cc.malformed, frozenset())

    def test_no_cache_with_field_list_is_a_flag(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie"')
        self.assertTrue(cc.no_cache)

    def test_multiple_header_values_are_combined(self) -> None:
        cc = parse_cache_control(["max-age=3", "no-store"])
        self.assertEqual(cc.max_age, 3)
        self.assertTrue(cc.no_store)

    def test_none_and_empty_give_defaults(self) -> None:
        for value in (None, "", " , ,"):
            cc = parse_cache_control(value)
            self.assertIsNone(cc.max_age)
            self.assertFalse(cc.no_store)
            self.assertEqual(cc.malformed, frozenset())

    def test_unknown_directive_goes_to_extensions(self) -> None:
        cc = parse_cache_control("community=\"UCI\", foo")
        self.assertEqual(cc.extensions, (("community", '"UCI"'), ("foo", None)))

    def test_present_records_every_directive_name(self) -> None:
        cc = parse_cache_control("s-maxage=1, no-cache")
        self.assertEqual(cc.present, frozenset({"s-maxage", "no-cache"}))


class DeltaSecondsTests(unittest.TestCase):
    def test_plain_digits(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("  42 "), 42)

    def test_value_above_2_pow_31_counts_as_2_pow_31(self) -> None:
        self.assertEqual(MAX_DELTA_SECONDS, 2**31)
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)
        self.assertEqual(parse_delta_seconds("99999999999999999999999"), 2**31)

    def test_huge_max_age_directive_is_clamped(self) -> None:
        cc = parse_cache_control("max-age=9999999999999")
        self.assertEqual(cc.max_age, 2**31)
        self.assertEqual(cc.malformed, frozenset())

    def test_missing_value_is_malformed(self) -> None:
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds(""))
        self.assertIsNone(parse_delta_seconds('""'))

    def test_negative_value_is_malformed(self) -> None:
        self.assertIsNone(parse_delta_seconds("-1"))
        self.assertIsNone(parse_delta_seconds('"-1"'))

    def test_non_digit_values_are_malformed(self) -> None:
        for bad in ("1.5", "+1", "0x10", "ten", "1e3", "12s", "\u0661\u0662", '"5"x', '"5'):
            with self.subTest(value=bad):
                self.assertIsNone(parse_delta_seconds(bad))


class MalformedHeaderTests(unittest.TestCase):
    def test_malformed_max_age_is_reported_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-5")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, frozenset({"max-age"}))

    def test_bare_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertEqual(cc.malformed, frozenset({"max-age"}))

    def test_non_integer_s_maxage_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage=1.5")
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.malformed, frozenset({"s-maxage"}))

    def test_malformed_stale_while_revalidate_is_malformed(self) -> None:
        cc = parse_cache_control("stale-while-revalidate=abc")
        self.assertEqual(cc.malformed, frozenset({"stale-while-revalidate"}))

    def test_conflicting_duplicate_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=6")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, frozenset({"max-age"}))

    def test_identical_duplicate_max_age_is_fine(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())

    def test_valid_and_malformed_duplicate_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=-1")
        self.assertEqual(cc.malformed, frozenset({"max-age"}))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        resp = parse_cache_control("max-age=-5")
        life = freshness_lifetime(resp, shared=False)
        self.assertEqual(life, 0)
        decision = decide(None, resp, shared=False, freshness_lifetime=life, current_age=0)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_max_age_does_not_fall_back_to_expires(self) -> None:
        resp = parse_cache_control("max-age=abc")
        self.assertEqual(
            freshness_lifetime(resp, shared=False, date=DATE, expires="Thu, 22 Oct 2015 07:28:00 GMT"),
            0,
        )

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for bad in ("-1", "soon", "1.5", ""):
            with self.subTest(age=bad):
                age = current_age(now=100.0, response_time=100.0, age=bad)
                self.assertEqual(age, 0.0)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        decision = decide("max-age=-1", "max-age=100", shared=False, freshness_lifetime=100, current_age=1)
        self.assertEqual(decision.action, "revalidate")

    def test_unparseable_expires_gives_zero_lifetime(self) -> None:
        self.assertEqual(
            freshness_lifetime(None, shared=False, date=DATE, expires="not a date"),
            0,
        )

    def test_missing_date_makes_expires_unusable(self) -> None:
        self.assertEqual(
            freshness_lifetime(None, shared=True, expires="Thu, 22 Oct 2015 07:28:00 GMT"),
            0,
        )


class FreshnessLifetimeTests(unittest.TestCase):
    def test_max_age_used_by_private_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60", shared=False), 60)

    def test_max_age_used_by_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60", shared=True), 60)

    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=True), 600)

    def test_s_maxage_ignored_by_private_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=False), 60)

    def test_s_maxage_alone_ignored_by_private_cache(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=600", shared=False), 0)

    def test_s_maxage_alone_used_by_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=600", shared=True), 600)

    def test_malformed_s_maxage_is_stale_in_shared_cache_without_fallback(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=-1", shared=True), 0)

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=-1", shared=False), 60)

    def test_quoted_s_maxage_in_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime('s-maxage="30", max-age=5', shared=True), 30)

    def test_s_maxage_clamped_to_2_pow_31(self) -> None:
        self.assertEqual(freshness_lifetime(f"s-maxage={2**40}", shared=True), 2**31)

    def test_expires_used_when_no_max_age(self) -> None:
        self.assertEqual(
            freshness_lifetime(None, shared=False, date=DATE, expires="Wed, 21 Oct 2015 08:28:00 GMT"),
            3600,
        )

    def test_expires_in_the_past_gives_zero(self) -> None:
        self.assertEqual(
            freshness_lifetime(None, shared=False, date=DATE, expires="Wed, 21 Oct 2015 06:28:00 GMT"),
            0,
        )

    def test_max_age_beats_expires(self) -> None:
        self.assertEqual(
            freshness_lifetime("max-age=5", shared=False, date=DATE, expires="Thu, 22 Oct 2015 07:28:00 GMT"),
            5,
        )

    def test_no_directives_gives_zero(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)


class CurrentAgeTests(unittest.TestCase):
    def test_age_from_date_header(self) -> None:
        age = current_age(now=DATE_TS + 30, response_time=DATE_TS + 10, date=DATE)
        # apparent age 10 s, resident time 20 s
        self.assertEqual(age, 30.0)

    def test_age_header_wins_when_larger_than_apparent_age(self) -> None:
        age = current_age(now=DATE_TS, response_time=DATE_TS, date=DATE, age="500")
        self.assertEqual(age, 500.0)

    def test_response_delay_counts(self) -> None:
        age = current_age(now=110.0, response_time=105.0, request_time=100.0, age="2")
        # corrected_age_value = 2 + 5 = 7, resident = 5
        self.assertEqual(age, 12.0)

    def test_age_never_negative(self) -> None:
        age = current_age(now=DATE_TS - 100, response_time=DATE_TS - 100, date=DATE)
        self.assertEqual(age, 0.0)

    def test_age_clamped_to_2_pow_31(self) -> None:
        self.assertEqual(current_age(now=0.0, response_time=0.0, age=str(2**40)), float(2**31))


class DecideTests(unittest.TestCase):
    def _decide(self, req, resp, *, shared=False, life=60, age=0):
        return decide(req, resp, shared=shared, freshness_lifetime=life, current_age=age)

    def test_fresh_response_is_stored_fresh(self) -> None:
        self.assertEqual(self._decide(None, "max-age=60", life=60, age=10).action, "store_fresh")

    def test_fresh_check_is_strict(self) -> None:
        self.assertEqual(self._decide(None, "max-age=60", life=60, age=60).action, "revalidate")

    def test_stale_without_swr_revalidates(self) -> None:
        d = self._decide(None, "max-age=60", life=60, age=61)
        self.assertEqual((d.action, d.reason), ("revalidate", "stale"))

    def test_no_store_in_response_bypasses_even_when_fresh(self) -> None:
        d = self._decide(None, "max-age=600, no-store", life=600, age=0)
        self.assertEqual(d.action, "bypass")
        self.assertEqual(d.reason, "response no-store")

    def test_no_store_in_request_bypasses_even_when_fresh(self) -> None:
        d = self._decide("no-store", "max-age=600", life=600, age=0)
        self.assertEqual(d.action, "bypass")
        self.assertEqual(d.reason, "request no-store")

    def test_no_store_takes_precedence_over_no_cache(self) -> None:
        d = self._decide("no-cache, no-store", "no-cache", life=0, age=0)
        self.assertEqual(d.action, "bypass")

    def test_no_store_takes_precedence_over_serve_stale(self) -> None:
        d = self._decide(None, "max-age=1, stale-while-revalidate=99, no-store", life=1, age=5)
        self.assertEqual(d.action, "bypass")

    def test_request_no_cache_forces_revalidation_of_fresh_response(self) -> None:
        d = self._decide("no-cache", "max-age=600", life=600, age=0)
        self.assertEqual((d.action, d.reason), ("revalidate", "request no-cache"))

    def test_response_no_cache_forces_revalidation(self) -> None:
        d = self._decide(None, "no-cache, max-age=600", life=600, age=0)
        self.assertEqual((d.action, d.reason), ("revalidate", "response no-cache"))

    def test_request_max_age_stricter_than_age_revalidates(self) -> None:
        d = self._decide("max-age=5", "max-age=600", life=600, age=10)
        self.assertEqual((d.action, d.reason), ("revalidate", "request max-age exceeded"))

    def test_request_max_age_satisfied_still_stores_fresh(self) -> None:
        self.assertEqual(self._decide("max-age=50", "max-age=600", life=600, age=10).action, "store_fresh")

    def test_stale_while_revalidate_serves_stale_inside_window(self) -> None:
        d = self._decide(None, "max-age=60, stale-while-revalidate=30", life=60, age=80)
        self.assertEqual((d.action, d.reason), ("serve_stale", "within stale-while-revalidate"))

    def test_stale_while_revalidate_window_boundary_is_inclusive(self) -> None:
        self.assertEqual(
            self._decide(None, "max-age=60, stale-while-revalidate=30", life=60, age=90).action,
            "serve_stale",
        )

    def test_stale_while_revalidate_window_exceeded_revalidates(self) -> None:
        self.assertEqual(
            self._decide(None, "max-age=60, stale-while-revalidate=30", life=60, age=91).action,
            "revalidate",
        )

    def test_malformed_stale_while_revalidate_gives_no_window(self) -> None:
        self.assertEqual(
            self._decide(None, "max-age=60, stale-while-revalidate=-3", life=60, age=61).action,
            "revalidate",
        )

    def test_private_response_bypasses_shared_cache(self) -> None:
        d = self._decide(None, "private, max-age=600", shared=True, life=600, age=0)
        self.assertEqual((d.action, d.reason), ("bypass", "private response in shared cache"))

    def test_private_response_stored_fresh_by_private_cache(self) -> None:
        self.assertEqual(
            self._decide(None, "private, max-age=600", shared=False, life=600, age=0).action,
            "store_fresh",
        )

    def test_public_response_stored_fresh_by_shared_cache(self) -> None:
        self.assertEqual(
            self._decide(None, "public, max-age=600", shared=True, life=600, age=0).action,
            "store_fresh",
        )

    def test_immutable_fresh_response_stored_fresh(self) -> None:
        self.assertEqual(
            self._decide(None, "max-age=31536000, immutable", life=31536000, age=3).action,
            "store_fresh",
        )

    def test_decide_accepts_parsed_cache_control(self) -> None:
        resp = parse_cache_control("max-age=60")
        self.assertIsInstance(resp, CacheControl)
        self.assertEqual(self._decide(None, resp, life=60, age=1).action, "store_fresh")

    def test_end_to_end_shared_s_maxage_fresh_while_private_is_stale(self) -> None:
        header = "max-age=10, s-maxage=100"
        age = 50.0
        shared = decide(
            None, header, shared=True,
            freshness_lifetime=freshness_lifetime(header, shared=True), current_age=age,
        )
        private = decide(
            None, header, shared=False,
            freshness_lifetime=freshness_lifetime(header, shared=False), current_age=age,
        )
        self.assertEqual(shared.action, "store_fresh")
        self.assertEqual(private.action, "revalidate")

    def test_end_to_end_malformed_s_maxage_shared_is_stale_not_max_age(self) -> None:
        header = "max-age=100, s-maxage=oops"
        life = freshness_lifetime(header, shared=True)
        d = decide(None, header, shared=True, freshness_lifetime=life, current_age=1)
        self.assertEqual(d.action, "revalidate")


if __name__ == "__main__":
    unittest.main()
