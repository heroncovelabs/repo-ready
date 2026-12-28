import unittest

from repo_ready.http_cache_validator_d27n2_136 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    CacheControl,
    current_age,
    decide_action,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-Maxage=120, No-Cache, NO-STORE, Must-Revalidate, "
            "Stale-While-Revalidate=30, Immutable, Private, Public"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)

    def test_none_and_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_non_string_header_is_ignored(self) -> None:
        self.assertEqual(parse_cache_control(123), CacheControl())  # type: ignore[arg-type]

    def test_quoted_and_field_list_forms(self) -> None:
        cc = parse_cache_control('max-age="90", private="Set-Cookie", no-cache="Age"')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)

    def test_malformed_negative_and_non_integer_ages_are_ignored(self) -> None:
        for header in [
            "max-age=-1",
            "max-age=abc",
            "max-age=1.5",
            "max-age=",
            "max-age",
            "max-age=1e3",
            "s-maxage=-5",
            "stale-while-revalidate=-1",
            "max-age=\u00b2",
        ]:
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertIsNone(cc.stale_while_revalidate)

    def test_conflicting_duplicate_age_is_invalid(self) -> None:
        self.assertIsNone(parse_cache_control("max-age=10, max-age=20").max_age)
        self.assertEqual(parse_cache_control("max-age=10, max-age=10").max_age, 10)

    def test_invalid_age_does_not_hide_other_directives(self) -> None:
        cc = parse_cache_control("max-age=-1, no-store")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.no_store)

    def test_parse_age_header(self) -> None:
        self.assertEqual(parse_age_header(" 42 "), 42)
        self.assertEqual(parse_age_header("0"), 0)
        self.assertIsNone(parse_age_header("-3"))
        self.assertIsNone(parse_age_header("x"))
        self.assertIsNone(parse_age_header(""))
        self.assertIsNone(parse_age_header(None))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)

    def test_s_maxage_ignored_for_private_cache(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_max_age_precedes_expires(self) -> None:
        cc = parse_cache_control("max-age=5")
        self.assertEqual(freshness_lifetime(cc, shared=True, expires_delta=99), 5)

    def test_expires_used_without_max_age(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True, expires_delta=40), 40)

    def test_negative_expires_delta_is_ignored(self) -> None:
        self.assertIsNone(freshness_lifetime(CacheControl(), shared=True, expires_delta=-1))

    def test_no_lifetime(self) -> None:
        self.assertIsNone(freshness_lifetime(CacheControl(), shared=False))


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_added(self) -> None:
        self.assertEqual(
            current_age(age_header=None, date_value=1000, response_time=1000, now=1015),
            15,
        )

    def test_age_header_used_when_larger_than_apparent_age(self) -> None:
        self.assertEqual(
            current_age(age_header="50", date_value=1000, response_time=1000, now=1010),
            60,
        )

    def test_apparent_age_used_when_larger(self) -> None:
        self.assertEqual(
            current_age(age_header="5", date_value=1000, response_time=1030, now=1030),
            30,
        )

    def test_malformed_age_header_treated_as_zero(self) -> None:
        self.assertEqual(
            current_age(age_header="-9", date_value=1000, response_time=1000, now=1002),
            2,
        )
        self.assertEqual(
            current_age(age_header="junk", date_value=1000, response_time=1000, now=1002),
            2,
        )

    def test_clock_skew_clamped_to_zero(self) -> None:
        self.assertEqual(
            current_age(age_header=None, date_value=2000, response_time=1000, now=900),
            0,
        )


class TestDecideAction(unittest.TestCase):
    def decide(self, req: str, resp: str, *, shared: bool, lifetime, age: int) -> str:
        return decide_action(
            parse_cache_control(req),
            parse_cache_control(resp),
            shared=shared,
            lifetime=lifetime,
            age=age,
        )

    def test_fresh_response_is_store_fresh(self) -> None:
        self.assertEqual(self.decide("", "max-age=60", shared=True, lifetime=60, age=59), ACTION_STORE_FRESH)

    def test_stale_without_swr_revalidates(self) -> None:
        self.assertEqual(self.decide("", "max-age=60", shared=True, lifetime=60, age=60), ACTION_REVALIDATE)

    def test_no_store_precedence_request_and_response(self) -> None:
        self.assertEqual(self.decide("no-store", "max-age=60", shared=True, lifetime=60, age=0), ACTION_BYPASS)
        self.assertEqual(self.decide("", "max-age=60, no-store", shared=False, lifetime=60, age=0), ACTION_BYPASS)
        self.assertEqual(
            self.decide("no-store", "max-age=60, stale-while-revalidate=99", shared=True, lifetime=60, age=61),
            ACTION_BYPASS,
        )

    def test_no_store_beats_s_maxage(self) -> None:
        self.assertEqual(
            self.decide("", "s-maxage=600, no-store", shared=True, lifetime=600, age=1),
            ACTION_BYPASS,
        )

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(self.decide("", "private, max-age=60", shared=True, lifetime=60, age=0), ACTION_BYPASS)
        self.assertEqual(self.decide("", "private, max-age=60", shared=False, lifetime=60, age=0), ACTION_STORE_FRESH)

    def test_stale_while_revalidate_serves_stale_inside_window(self) -> None:
        resp = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(self.decide("", resp, shared=True, lifetime=60, age=89), ACTION_SERVE_STALE)
        self.assertEqual(self.decide("", resp, shared=True, lifetime=60, age=90), ACTION_REVALIDATE)

    def test_must_revalidate_blocks_stale_while_revalidate(self) -> None:
        resp = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(self.decide("", resp, shared=True, lifetime=60, age=61), ACTION_REVALIDATE)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(self.decide("", "no-cache, max-age=60", shared=True, lifetime=60, age=0), ACTION_REVALIDATE)
        self.assertEqual(self.decide("no-cache", "max-age=60", shared=True, lifetime=60, age=0), ACTION_REVALIDATE)

    def test_request_max_age_limits_age(self) -> None:
        self.assertEqual(self.decide("max-age=5", "max-age=60", shared=True, lifetime=60, age=6), ACTION_REVALIDATE)
        self.assertEqual(self.decide("max-age=5", "max-age=60", shared=True, lifetime=60, age=5), ACTION_STORE_FRESH)

    def test_unknown_lifetime_revalidates(self) -> None:
        self.assertEqual(self.decide("", "public", shared=True, lifetime=None, age=0), ACTION_REVALIDATE)

    def test_zero_lifetime_is_stale(self) -> None:
        self.assertEqual(self.decide("", "max-age=0", shared=True, lifetime=0, age=0), ACTION_REVALIDATE)

    def test_malformed_max_age_leaves_no_lifetime(self) -> None:
        cc = parse_cache_control("max-age=-10")
        self.assertIsNone(freshness_lifetime(cc, shared=True))
        self.assertEqual(self.decide("", "max-age=-10", shared=True, lifetime=None, age=0), ACTION_REVALIDATE)


if __name__ == "__main__":
    unittest.main()
