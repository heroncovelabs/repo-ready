import unittest
from dataclasses import FrozenInstanceError
from email.utils import formatdate

from repo_ready.http_cache_validator_d26o7a_123 import (
    ACTIONS,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)

T0 = 1_700_000_000.0


def http_date(epoch: float) -> str:
    return formatdate(epoch, usegmt=True)


def resp(cache_control: str | None = None, **extra: str) -> dict[str, str]:
    headers = {"Date": http_date(T0)}
    if cache_control is not None:
        headers["Cache-Control"] = cache_control
    headers.update(extra)
    return headers


class ParseDirectivesTests(unittest.TestCase):
    def test_empty_and_none_give_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control("  ,  ,"), CacheControl())

    def test_numeric_directives_parsed(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=30, stale-while-revalidate=5, stale-if-error=7")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 30)
        self.assertEqual(cc.stale_while_revalidate, 5)
        self.assertEqual(cc.stale_if_error, 7)
        self.assertEqual(cc.malformed, frozenset())

    def test_directive_names_and_flags_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, No-Cache, NO-STORE, Must-Revalidate, IMMUTABLE, Private, PUBLIC")
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)

    def test_each_flag_parsed_on_its_own(self) -> None:
        self.assertTrue(parse_cache_control("no-cache").no_cache)
        self.assertTrue(parse_cache_control("no-store").no_store)
        self.assertTrue(parse_cache_control("must-revalidate").must_revalidate)
        self.assertTrue(parse_cache_control("immutable").immutable)
        self.assertTrue(parse_cache_control("private").private)
        self.assertTrue(parse_cache_control("public").public)

    def test_quoted_delta_seconds_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="120"').max_age, 120)

    def test_quoted_field_name_list_does_not_split_on_comma(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age=5')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("x-custom=abc, max-age=3, weird")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.malformed, frozenset())

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(b"max-age=1")  # type: ignore[arg-type]

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_cache_control("max-age=1").max_age = 2  # type: ignore[misc]

    def test_actions_constant(self) -> None:
        self.assertEqual(ACTIONS, ("bypass", "store_fresh", "serve_stale", "revalidate"))


class MalformedInputTests(unittest.TestCase):
    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_negative_quoted_is_malformed(self) -> None:
        self.assertTrue(parse_cache_control('max-age="-5"').is_malformed("max-age"))

    def test_non_integer_values_are_malformed(self) -> None:
        for value in ("1.5", "abc", "+3", "1e3", "0x10", "12s", '"1 2"', "", '""', "\u0661"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertTrue(cc.is_malformed("max-age"))

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage")
        self.assertIsNone(cc.s_maxage)
        self.assertTrue(cc.is_malformed("s-maxage"))
        self.assertTrue(parse_cache_control("max-age=").is_malformed("max-age"))

    def test_conflicting_duplicates_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=1, max-age=2")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_agreeing_duplicates_are_fine(self) -> None:
        cc = parse_cache_control("max-age=4, max-age=4")
        self.assertEqual(cc.max_age, 4)
        self.assertEqual(cc.malformed, frozenset())

    def test_huge_value_clamped_to_2_pow_31(self) -> None:
        self.assertEqual(parse_cache_control(f"max-age={2**31 + 1000}").max_age, MAX_DELTA_SECONDS)
        self.assertEqual(parse_cache_control("max-age=99999999999999999999999").max_age, 2**31)
        self.assertEqual(parse_cache_control(f"max-age={2**31}").max_age, 2**31)

    def test_malformed_header_never_raises(self) -> None:
        for value in ("=", "max-age==3", ",,,", '"unterminated', 'max-age="5', "\\", "s-maxage=\x00"):
            with self.subTest(value=value):
                parse_cache_control(value)

    def test_malformed_age_header_makes_response_stale(self) -> None:
        for age in ("-1", "abc", "1.5", ""):
            with self.subTest(age=age):
                headers = resp("max-age=100", Age=age)
                self.assertEqual(current_age(headers, now=T0), MAX_DELTA_SECONDS)
                d = decide(headers, now=T0)
                self.assertEqual(d.action, "revalidate")
                self.assertEqual(d.current_age, MAX_DELTA_SECONDS)

    def test_valid_age_header_counts(self) -> None:
        headers = resp("max-age=100", Age="30")
        self.assertEqual(current_age(headers, now=T0), 30)
        self.assertEqual(decide(headers, now=T0).action, "store_fresh")

    def test_malformed_date_header_falls_back_to_response_time(self) -> None:
        headers = {"Date": "not a date", "Cache-Control": "max-age=10"}
        self.assertEqual(current_age(headers, now=T0 + 3, response_time=T0), 3)


class FreshnessLifetimeTests(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        headers = resp("max-age=600, s-maxage=60")
        self.assertEqual(freshness_lifetime(headers, shared=True), 60)

    def test_private_cache_ignores_s_maxage(self) -> None:
        headers = resp("max-age=600, s-maxage=60")
        self.assertEqual(freshness_lifetime(headers, shared=False), 600)

    def test_private_cache_ignores_s_maxage_only(self) -> None:
        self.assertEqual(freshness_lifetime(resp("s-maxage=60"), shared=False), 0)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared_cache(self) -> None:
        headers = resp("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(headers, shared=True), 0)
        self.assertEqual(decide(headers, now=T0 + 1).action, "revalidate")

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        headers = resp("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(headers, shared=False), 600)

    def test_malformed_max_age_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(resp("max-age=abc"), shared=False), 0)

    def test_expires_used_without_max_age(self) -> None:
        headers = resp(Expires=http_date(T0 + 120))
        self.assertEqual(freshness_lifetime(headers), 120)

    def test_max_age_beats_expires(self) -> None:
        headers = resp("max-age=5", Expires=http_date(T0 + 120))
        self.assertEqual(freshness_lifetime(headers), 5)

    def test_bad_expires_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(resp(Expires="garbage")), 0)

    def test_no_freshness_info_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(resp()), 0)

    def test_lifetime_clamped(self) -> None:
        self.assertEqual(freshness_lifetime(resp(f"max-age={2**40}")), 2**31)


class CurrentAgeTests(unittest.TestCase):
    def test_age_grows_with_residence_time(self) -> None:
        self.assertEqual(current_age(resp("max-age=60"), now=T0 + 25), 25)

    def test_apparent_age_from_date_skew(self) -> None:
        headers = {"Date": http_date(T0 - 40)}
        self.assertEqual(current_age(headers, now=T0, response_time=T0), 40)

    def test_response_delay_counts(self) -> None:
        headers = resp("max-age=60", Age="5")
        self.assertEqual(current_age(headers, now=T0, request_time=T0 - 2, response_time=T0), 7)


class DecisionTests(unittest.TestCase):
    # ---- actions ----
    def test_fresh_shared_response_store_fresh(self) -> None:
        d = decide(resp("max-age=60"), now=T0 + 10)
        self.assertEqual(d.action, "store_fresh")
        self.assertEqual((d.freshness_lifetime, d.current_age), (60, 10))

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide(resp("max-age=60"), now=T0 + 60).action, "revalidate")

    def test_stale_within_swr_serves_stale(self) -> None:
        headers = resp("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(headers, now=T0 + 80).action, "serve_stale")
        self.assertEqual(decide(headers, now=T0 + 91).action, "revalidate")

    def test_must_revalidate_blocks_serving_stale(self) -> None:
        headers = resp("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(headers, now=T0 + 80).action, "revalidate")

    def test_no_cache_response_always_revalidates(self) -> None:
        headers = resp("max-age=60, no-cache, stale-while-revalidate=30")
        self.assertEqual(decide(headers, now=T0 + 1).action, "revalidate")

    def test_request_no_cache_revalidates_fresh_response(self) -> None:
        d = decide(resp("max-age=60"), {"Cache-Control": "No-Cache"}, now=T0 + 1)
        self.assertEqual(d.action, "revalidate")

    def test_request_max_age_exceeded_revalidates(self) -> None:
        self.assertEqual(decide(resp("max-age=60"), {"Cache-Control": "max-age=5"}, now=T0 + 10).action, "revalidate")
        self.assertEqual(decide(resp("max-age=60"), {"Cache-Control": "max-age=15"}, now=T0 + 10).action, "store_fresh")

    def test_shared_s_maxage_drives_decision(self) -> None:
        headers = resp("max-age=600, s-maxage=10")
        self.assertEqual(decide(headers, now=T0 + 20, shared=True).action, "revalidate")
        self.assertEqual(decide(headers, now=T0 + 20, shared=False).action, "store_fresh")

    def test_private_response_bypassed_by_shared_cache_only(self) -> None:
        headers = resp("max-age=60, private")
        self.assertEqual(decide(headers, now=T0, shared=True).action, "bypass")
        self.assertEqual(decide(headers, now=T0, shared=False).action, "store_fresh")

    # ---- no-store precedence ----
    def test_response_no_store_beats_freshness(self) -> None:
        d = decide(resp("max-age=600, s-maxage=600, no-store"), now=T0, shared=True)
        self.assertEqual(d.action, "bypass")
        self.assertEqual(d.reason, "no-store")

    def test_response_no_store_beats_private_cache(self) -> None:
        self.assertEqual(decide(resp("max-age=600, no-store"), now=T0, shared=False).action, "bypass")

    def test_request_no_store_beats_fresh_response(self) -> None:
        d = decide(resp("max-age=600"), {"Cache-Control": "no-store"}, now=T0 + 1)
        self.assertEqual(d.action, "bypass")

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        headers = resp("max-age=60, stale-while-revalidate=600, no-store")
        self.assertEqual(decide(headers, now=T0 + 100).action, "bypass")

    # ---- stale-while-revalidate ----
    def test_swr_window_boundary(self) -> None:
        headers = resp("max-age=10, stale-while-revalidate=5")
        self.assertEqual(decide(headers, now=T0 + 14).action, "serve_stale")
        self.assertEqual(decide(headers, now=T0 + 15).action, "serve_stale")
        self.assertEqual(decide(headers, now=T0 + 16).action, "revalidate")

    def test_swr_is_measured_from_staleness_not_from_storage(self) -> None:
        headers = resp("max-age=10, stale-while-revalidate=5")
        d = decide(headers, now=T0 + 12)
        self.assertEqual(d.action, "serve_stale")
        self.assertEqual(d.current_age, 12)

    def test_malformed_swr_is_ignored(self) -> None:
        headers = resp("max-age=10, stale-while-revalidate=-5")
        self.assertEqual(decide(headers, now=T0 + 11).action, "revalidate")

    def test_swr_does_not_extend_malformed_freshness(self) -> None:
        headers = resp("max-age=600, s-maxage=x, stale-while-revalidate=30")
        self.assertEqual(decide(headers, now=T0 + 1).action, "serve_stale")
        self.assertEqual(decide(headers, now=T0 + 31).action, "revalidate")

    def test_decisions_are_deterministic(self) -> None:
        headers = resp("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(headers, now=T0 + 70), decide(headers, now=T0 + 70))


class ShowcaseTests(unittest.TestCase):
    def test_s_maxage_override_drives_shared_decision_not_private(self) -> None:
        headers = resp("s-maxage=5, max-age=500")
        self.assertEqual(decide(headers, now=T0 + 6, shared=True).action, "revalidate")
        self.assertEqual(decide(headers, now=T0 + 6, shared=False).action, "store_fresh")

    def test_malformed_s_maxage_in_shared_is_stale_not_max_age(self) -> None:
        headers = resp('s-maxage="1 0", max-age=500')
        self.assertEqual(decide(headers, now=T0, shared=True).action, "revalidate")
        self.assertEqual(decide(headers, now=T0, shared=False).action, "store_fresh")


if __name__ == "__main__":
    unittest.main()
