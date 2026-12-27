import unittest

from repo_ready import http_cache_validator_d27o9a_199 as cv
from repo_ready.http_cache_validator_d27o9a_199 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)

EMPTY = CacheControl()


class TestParse(unittest.TestCase):
    def test_exports(self) -> None:
        for name in cv.__all__:
            self.assertTrue(hasattr(cv, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))

    def test_none_and_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), EMPTY)
        self.assertEqual(parse_cache_control(""), EMPTY)

    def test_case_insensitive(self) -> None:
        parsed = parse_cache_control("Max-Age=60, NO-CACHE, S-MAXAGE=10, Public")
        self.assertEqual(parsed.delta("max-age"), 60)
        self.assertEqual(parsed.delta("s-maxage"), 10)
        self.assertTrue(parsed.has("no-cache"))
        self.assertTrue(parsed.has("PUBLIC"))

    def test_quoted_delta(self) -> None:
        self.assertEqual(parse_cache_control('max-age="30"').delta("max-age"), 30)

    def test_immutable_and_private(self) -> None:
        parsed = parse_cache_control("max-age=31536000, immutable, private")
        self.assertTrue(parsed.has("immutable"))
        self.assertTrue(parsed.has("private"))

    def test_empty_elements_skipped(self) -> None:
        parsed = parse_cache_control(",, max-age=5 ,,no-store,")
        self.assertEqual(parsed.delta("max-age"), 5)
        self.assertTrue(parsed.has("no-store"))

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").delta("max-age"), 0)

    def test_first_delta_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=9").delta("max-age"), 5)

    def test_unknown_directive_ignored(self) -> None:
        parsed = parse_cache_control("x-custom=1, foo")
        self.assertEqual(parsed, EMPTY)

    def test_malformed_negative_and_non_integer(self) -> None:
        for value in ["-1", "1.5", "abc", "", "1e3", " ", '"', "5s", "+5", "\u0661"]:
            with self.subTest(value=value):
                parsed = parse_cache_control(f"max-age={value}")
                self.assertIsNone(parsed.delta("max-age"))
                self.assertEqual(parsed.malformed, ("max-age",))

    def test_malformed_without_value(self) -> None:
        parsed = parse_cache_control("stale-while-revalidate")
        self.assertIsNone(parsed.delta("stale-while-revalidate"))
        self.assertEqual(parsed.malformed, ("stale-while-revalidate",))

    def test_malformed_does_not_block_later_valid(self) -> None:
        parsed = parse_cache_control("max-age=-5, max-age=7")
        self.assertEqual(parsed.delta("max-age"), 7)
        self.assertEqual(parsed.malformed, ("max-age",))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(42)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_for_private(self) -> None:
        response = parse_cache_control("max-age=100, s-maxage=20")
        self.assertEqual(freshness_lifetime(response, shared=False), 100)

    def test_s_maxage_overrides_max_age_in_shared(self) -> None:
        response = parse_cache_control("max-age=100, s-maxage=20")
        self.assertEqual(freshness_lifetime(response, shared=True), 20)

    def test_s_maxage_zero_overrides_in_shared(self) -> None:
        response = parse_cache_control("max-age=100, s-maxage=0")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)

    def test_malformed_s_maxage_falls_back(self) -> None:
        response = parse_cache_control("max-age=100, s-maxage=-1")
        self.assertEqual(freshness_lifetime(response, shared=True), 100)

    def test_no_directive_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(EMPTY, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_added(self) -> None:
        age = current_age(age_header=None, date_time=1000, response_time=1000, request_time=1000, now=1030)
        self.assertEqual(age, 30)

    def test_age_header_counts(self) -> None:
        age = current_age(age_header=50, date_time=1000, response_time=1000, request_time=1000, now=1010)
        self.assertEqual(age, 60)

    def test_apparent_age_from_old_date(self) -> None:
        age = current_age(age_header=None, date_time=900, response_time=1000, request_time=1000, now=1000)
        self.assertEqual(age, 100)

    def test_negative_age_header_ignored(self) -> None:
        age = current_age(age_header=-99, date_time=1000, response_time=1000, request_time=1000, now=1005)
        self.assertEqual(age, 5)

    def test_response_delay_counted(self) -> None:
        age = current_age(age_header=10, date_time=1000, response_time=1004, request_time=1000, now=1004)
        self.assertEqual(age, 14)

    def test_bad_types_and_order(self) -> None:
        with self.assertRaises(TypeError):
            current_age(age_header=None, date_time="1", response_time=1, request_time=1, now=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            current_age(age_header=None, date_time=True, response_time=1, request_time=1, now=1)
        with self.assertRaises(ValueError):
            current_age(age_header=None, date_time=1, response_time=5, request_time=6, now=7)
        with self.assertRaises(ValueError):
            current_age(age_header=None, date_time=1, response_time=5, request_time=5, now=4)


class TestDecide(unittest.TestCase):
    def test_fresh_stores(self) -> None:
        response = parse_cache_control("max-age=60")
        result = decide(request=EMPTY, response=response, shared=False, age=10)
        self.assertEqual(result.action, "store_fresh")
        self.assertTrue(result.fresh)
        self.assertEqual((result.freshness_lifetime, result.current_age), (60, 10))

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        response = parse_cache_control("max-age=60")
        result = decide(request=EMPTY, response=response, shared=False, age=60)
        self.assertEqual(result.action, "revalidate")
        self.assertFalse(result.fresh)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=600, s-maxage=5")
        shared = decide(request=EMPTY, response=response, shared=True, age=10)
        private = decide(request=EMPTY, response=response, shared=False, age=10)
        self.assertEqual(shared.action, "revalidate")
        self.assertEqual(private.action, "store_fresh")

    def test_no_store_precedence_request(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("no-store")
        result = decide(request=request, response=response, shared=False, age=0)
        self.assertEqual(result.action, "bypass")
        self.assertEqual(result.reason, "no-store")

    def test_no_store_precedence_over_no_cache_and_stale_while_revalidate(self) -> None:
        response = parse_cache_control("no-store, no-cache, max-age=1, stale-while-revalidate=100")
        result = decide(request=EMPTY, response=response, shared=False, age=2)
        self.assertEqual(result.action, "bypass")

    def test_no_cache_forces_revalidate_even_when_fresh(self) -> None:
        response = parse_cache_control("max-age=600, no-cache")
        result = decide(request=EMPTY, response=response, shared=False, age=1)
        self.assertEqual(result.action, "revalidate")

    def test_request_no_cache_forces_revalidate(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(request=request, response=response, shared=False, age=1).action, "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30")
        inside = decide(request=EMPTY, response=response, shared=False, age=35)
        self.assertEqual(inside.action, "serve_stale")
        self.assertFalse(inside.fresh)

    def test_stale_while_revalidate_boundary(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30")
        at_edge = decide(request=EMPTY, response=response, shared=False, age=40)
        self.assertEqual(at_edge.action, "revalidate")
        just_inside = decide(request=EMPTY, response=response, shared=False, age=39)
        self.assertEqual(just_inside.action, "serve_stale")

    def test_malformed_swr_is_ignored(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=-5")
        result = decide(request=EMPTY, response=response, shared=False, age=11)
        self.assertEqual(result.action, "revalidate")

    def test_private_response_bypasses_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, private")
        self.assertEqual(decide(request=EMPTY, response=response, shared=True, age=1).action, "bypass")
        self.assertEqual(decide(request=EMPTY, response=response, shared=False, age=1).action, "store_fresh")

    def test_public_immutable_fresh(self) -> None:
        response = parse_cache_control("public, max-age=31536000, immutable")
        self.assertEqual(decide(request=EMPTY, response=response, shared=True, age=0).action, "store_fresh")

    def test_no_freshness_information_revalidates(self) -> None:
        result = decide(request=EMPTY, response=EMPTY, shared=True, age=0)
        self.assertEqual(result.action, "revalidate")
        self.assertEqual(result.freshness_lifetime, 0)

    def test_private_and_no_cache_together_in_shared_cache_bypasses(self) -> None:
        response = parse_cache_control("max-age=60, private, no-cache")
        result = decide(request=EMPTY, response=response, shared=True, age=1)
        self.assertEqual(result.action, "bypass")

    def test_malformed_max_age_with_valid_s_maxage_in_shared(self) -> None:
        response = parse_cache_control("max-age=abc, s-maxage=30")
        self.assertEqual(freshness_lifetime(response, shared=True), 30)
        self.assertEqual(decide(request=EMPTY, response=response, shared=True, age=29).action, "store_fresh")

    def test_empty_directive_after_malformed_is_empty_lifetime(self) -> None:
        response = parse_cache_control("max-age=-1,")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        self.assertEqual(response.malformed, ("max-age",))

    def test_invalid_age_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide(request=EMPTY, response=EMPTY, shared=False, age=-1)
        with self.assertRaises(TypeError):
            decide(request=EMPTY, response=EMPTY, shared=False, age=1.5)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
