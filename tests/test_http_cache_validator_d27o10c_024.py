import unittest

from repo_ready.http_cache_validator_d27o10c_024 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class ParseDirectivesTests(unittest.TestCase):
    def test_parses_all_named_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, immutable, private, must-revalidate"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.must_revalidate)
        self.assertFalse(cc.public)
        self.assertEqual(cc.malformed, frozenset())

    def test_public_directive(self) -> None:
        cc = parse_cache_control("Public, max-age=5")
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, S-MaxAge=20, No-Store, PRIVATE, Immutable")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.immutable)

    def test_quoted_delta_seconds_are_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="45"').max_age, 45)

    def test_delta_value_clamped_to_2_31(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)
        self.assertEqual(parse_delta_seconds(str(2**31 - 1)), 2**31 - 1)

    def test_multiple_header_lines_are_joined(self) -> None:
        cc = parse_cache_control(["max-age=1", "no-store"])
        self.assertEqual(cc.max_age, 1)
        self.assertTrue(cc.no_store)

    def test_no_header_gives_empty_directives(self) -> None:
        cc = parse_cache_control(None)
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)
        self.assertEqual(cc.present, frozenset())

    def test_quoted_comma_does_not_split_directive(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Age", max-age=7')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 7)
        self.assertEqual(cc.malformed, frozenset())


class MalformedHeaderTests(unittest.TestCase):
    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self) -> None:
        for value in ("1.5", "abc", "1e3", "+5", "5s", "", '"', '"5', "5\"", '"6"0"', "0x10", " 1 2"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_non_ascii_digits_are_malformed(self) -> None:
        self.assertIsNone(parse_delta_seconds("\u0661\u0662"))
        self.assertIsNone(parse_delta_seconds("\uff11"))

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertIn("max-age", cc.malformed)
        self.assertIn("s-maxage", cc.malformed)
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)

    def test_conflicting_duplicates_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_identical_duplicates_are_fine(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, frozenset())

    def test_malformed_header_never_raises(self) -> None:
        for header in ("", ",,,", "=", "max-age==3", '"', "\\", "max-age=\"\\\"5\"", "\x00\xff"):
            with self.subTest(header=header):
                parse_cache_control(header)
                freshness_lifetime(header, shared=True)
                decide_cache_action(header, header, shared=True, age=5)

    def test_malformed_age_header_is_rejected(self) -> None:
        for bad in ("-5", "abc", "1.0", ""):
            with self.subTest(bad=bad):
                age = current_age(
                    response_time=100, request_time=100, now=110, age_header=bad
                )
                self.assertEqual(age, 10)

    def test_valid_age_header_counts(self) -> None:
        age = current_age(response_time=100, request_time=100, now=110, age_header="30")
        self.assertEqual(age, 40)


class FreshnessLifetimeTests(unittest.TestCase):
    def test_shared_cache_s_maxage_overrides_max_age(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=True), 600)

    def test_private_cache_ignores_s_maxage(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=False), 60)
        self.assertEqual(freshness_lifetime("s-maxage=600", shared=False), 0)

    def test_malformed_s_maxage_does_not_fall_back_in_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=-1", shared=True), 0)

    def test_malformed_s_maxage_ignored_in_private_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=-1", shared=False), 60)

    def test_malformed_max_age_gives_zero(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=oops", shared=False), 0)

    def test_no_directive_gives_zero(self) -> None:
        self.assertEqual(freshness_lifetime(None, shared=True), 0)

    def test_lifetime_clamped(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=9999999999", shared=False), 2**31)


class CurrentAgeTests(unittest.TestCase):
    def test_age_grows_with_residence_time(self) -> None:
        self.assertEqual(current_age(response_time=1000, request_time=1000, now=1042), 42)

    def test_apparent_age_from_date_header(self) -> None:
        age = current_age(response_time=1000, request_time=1000, now=1000, date=970)
        self.assertEqual(age, 30)

    def test_age_never_negative_on_clock_skew(self) -> None:
        self.assertEqual(current_age(response_time=1000, request_time=1000, now=900), 0)


class DecisionTests(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=60", shared=True, age=10),
            CacheAction.STORE_FRESH,
        )

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=60", shared=True, age=60),
            CacheAction.REVALIDATE,
        )

    def test_s_maxage_override_in_shared_cache(self) -> None:
        # Fresh for the shared cache via s-maxage even though max-age is 0.
        self.assertEqual(
            decide_cache_action("max-age=0, s-maxage=100", shared=True, age=50),
            CacheAction.STORE_FRESH,
        )
        # Private cache ignores s-maxage and sees max-age=0: stale.
        self.assertEqual(
            decide_cache_action("max-age=0, s-maxage=100", shared=False, age=50),
            CacheAction.REVALIDATE,
        )

    def test_s_maxage_override_is_not_shortened_by_max_age(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=5, s-maxage=100", shared=True, age=50),
            CacheAction.STORE_FRESH,
        )

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=100, s-maxage=bogus", shared=True, age=1),
            CacheAction.REVALIDATE,
        )

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=100, s-maxage=bogus", shared=False, age=1),
            CacheAction.STORE_FRESH,
        )

    def test_no_store_on_response_takes_precedence(self) -> None:
        self.assertEqual(
            decide_cache_action("no-store, max-age=600", shared=False, age=0),
            CacheAction.BYPASS,
        )
        self.assertEqual(
            decide_cache_action("no-store, max-age=600, stale-while-revalidate=600", shared=True, age=700),
            CacheAction.BYPASS,
        )

    def test_no_store_on_request_takes_precedence(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=600", "no-store", shared=False, age=0),
            CacheAction.BYPASS,
        )

    def test_no_store_beats_no_cache(self) -> None:
        self.assertEqual(
            decide_cache_action("no-store, no-cache, max-age=600", shared=True, age=0),
            CacheAction.BYPASS,
        )

    def test_no_cache_forces_revalidation_even_when_fresh(self) -> None:
        self.assertEqual(
            decide_cache_action("no-cache, max-age=600", shared=True, age=0),
            CacheAction.REVALIDATE,
        )

    def test_request_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=600", "no-cache", shared=True, age=0),
            CacheAction.REVALIDATE,
        )

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(
            decide_cache_action("private, max-age=600", shared=True, age=0),
            CacheAction.BYPASS,
        )
        self.assertEqual(
            decide_cache_action("private, max-age=600", shared=False, age=0),
            CacheAction.STORE_FRESH,
        )

    def test_stale_while_revalidate_serves_stale_within_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, shared=True, age=60), CacheAction.SERVE_STALE)
        self.assertEqual(decide_cache_action(header, shared=True, age=90), CacheAction.SERVE_STALE)

    def test_stale_while_revalidate_window_expires(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(header, shared=True, age=91), CacheAction.REVALIDATE)

    def test_must_revalidate_disables_stale_while_revalidate(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide_cache_action(header, shared=True, age=70), CacheAction.REVALIDATE)

    def test_malformed_stale_while_revalidate_is_not_honoured(self) -> None:
        header = "max-age=60, stale-while-revalidate=-5"
        self.assertEqual(decide_cache_action(header, shared=True, age=61), CacheAction.REVALIDATE)

    def test_request_max_age_lowers_lifetime(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=600", "max-age=5", shared=False, age=10),
            CacheAction.REVALIDATE,
        )

    def test_malformed_request_max_age_counts_as_zero(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=600", "max-age=x", shared=False, age=0),
            CacheAction.REVALIDATE,
        )

    def test_immutable_does_not_extend_freshness(self) -> None:
        self.assertEqual(
            decide_cache_action("immutable, max-age=0", shared=True, age=1),
            CacheAction.REVALIDATE,
        )

    def test_decision_accepts_parsed_records(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide_cache_action(cc, shared=False, age=1), CacheAction.STORE_FRESH)

    def test_action_values_match_names(self) -> None:
        self.assertEqual(
            [a.value for a in CacheAction],
            ["store_fresh", "revalidate", "serve_stale", "bypass"],
        )


if __name__ == "__main__":
    unittest.main()
