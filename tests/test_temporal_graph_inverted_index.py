import unittest

from repo_ready.temporal_graph_inverted_index import (
    PRIVATE_REPO,
    PUBLIC_REPO,
    Provenance,
    TemporalFact,
    TemporalGraphIndex,
    tokenize,
)

PUBLIC_SRC = Provenance("public repo README", PUBLIC_REPO, "README.md#L10")
PRIVATE_SRC = Provenance("private repo notes", PRIVATE_REPO, "notes/graded.md")


def _fact(fact_id: str, **overrides: object) -> TemporalFact:
    values: dict[str, object] = {
        "fact_id": fact_id,
        "subject": "service-api",
        "predicate": "depends_on",
        "obj": "postgres",
        "valid_from": 100,
        "valid_to": None,
        "labels": frozenset({"dependency"}),
        "provenance": (PUBLIC_SRC,),
        "text": "",
    }
    values.update(overrides)
    return TemporalFact(**values)  # type: ignore[arg-type]


def _index() -> TemporalGraphIndex:
    return TemporalGraphIndex(
        [
            _fact("f3", obj="redis cache", valid_from=300, labels={"Dependency", "cache"}),
            _fact("f1", valid_from=100, valid_to=200, provenance=(PRIVATE_SRC,)),
            _fact(
                "f2",
                predicate="graded_by",
                obj="Graded review",
                valid_from=150,
                labels={"review"},
                provenance=(PUBLIC_SRC, PRIVATE_SRC),
                text="Graded job passed for the public repo",
            ),
            _fact("f4", obj="mysql", valid_from=200, valid_to=300),
        ]
    )


def _ids(facts: tuple[TemporalFact, ...]) -> list[str]:
    return [fact.fact_id for fact in facts]


class TestTokenize(unittest.TestCase):
    def test_lowercases_and_deduplicates(self) -> None:
        self.assertEqual(tokenize("Public-Repo public_repo v2!"), ("public", "repo", "v2"))

    def test_empty_text(self) -> None:
        self.assertEqual(tokenize("  --  "), ())

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            tokenize(42)  # type: ignore[arg-type]


class TestProvenance(unittest.TestCase):
    def test_rejects_unknown_visibility(self) -> None:
        with self.assertRaises(ValueError):
            Provenance("mirror", "internal")

    def test_rejects_empty_source(self) -> None:
        with self.assertRaises(ValueError):
            Provenance("   ", PUBLIC_REPO)

    def test_rejects_non_string_locator(self) -> None:
        with self.assertRaises(TypeError):
            Provenance("public repo README", PUBLIC_REPO, 7)  # type: ignore[arg-type]


class TestTemporalFact(unittest.TestCase):
    def test_normalizes_labels_and_provenance(self) -> None:
        fact = _fact(
            "f", labels=[" Cache ", "cache"], provenance=[PUBLIC_SRC, PRIVATE_SRC, PUBLIC_SRC]
        )
        self.assertEqual(fact.labels, frozenset({"cache"}))
        self.assertEqual(fact.provenance, (PRIVATE_SRC, PUBLIC_SRC))

    def test_validity_interval_is_half_open(self) -> None:
        fact = _fact("f", valid_from=100, valid_to=200)
        self.assertFalse(fact.is_valid_at(99))
        self.assertTrue(fact.is_valid_at(100))
        self.assertTrue(fact.is_valid_at(199))
        self.assertFalse(fact.is_valid_at(200))

    def test_open_interval_never_expires(self) -> None:
        self.assertTrue(_fact("f").is_valid_at(10**12))

    def test_rejects_invalid_inputs(self) -> None:
        cases: list[tuple[dict[str, object], type[Exception]]] = [
            ({"fact_id": ""}, ValueError),
            ({"subject": " "}, ValueError),
            ({"predicate": None}, TypeError),
            ({"obj": 3}, TypeError),
            ({"valid_from": 1.5}, TypeError),
            ({"valid_from": True}, TypeError),
            ({"valid_to": 100}, ValueError),
            ({"valid_to": 50}, ValueError),
            ({"labels": "cache"}, TypeError),
            ({"labels": ["ok", ""]}, ValueError),
            ({"labels": 5}, TypeError),
            ({"provenance": ()}, ValueError),
            ({"provenance": ("public repo",)}, TypeError),
            ({"text": None}, TypeError),
        ]
        for overrides, error in cases:
            with self.subTest(overrides=overrides):
                values = {"fact_id": "f", **overrides}
                with self.assertRaises(error):
                    _fact(**values)  # type: ignore[arg-type]

    def test_is_valid_at_rejects_non_integer(self) -> None:
        with self.assertRaises(TypeError):
            _fact("f").is_valid_at("100")  # type: ignore[arg-type]


class TestTemporalGraphIndex(unittest.TestCase):
    def test_len_contains_and_get(self) -> None:
        index = _index()
        self.assertEqual(len(index), 4)
        self.assertIn("f2", index)
        self.assertNotIn("missing", index)
        self.assertEqual(index.get("f3").obj, "redis cache")
        with self.assertRaises(KeyError):
            index.get("missing")

    def test_add_rejects_duplicates_and_wrong_type(self) -> None:
        index = _index()
        with self.assertRaises(ValueError):
            index.add(_fact("f1"))
        with self.assertRaises(TypeError):
            index.add("f9")  # type: ignore[arg-type]

    def test_empty_search_returns_all_in_time_order(self) -> None:
        self.assertEqual(_ids(_index().search()), ["f1", "f2", "f4", "f3"])

    def test_keyword_search_requires_all_tokens(self) -> None:
        index = _index()
        self.assertEqual(_ids(index.search("POSTGRES")), ["f1"])
        self.assertEqual(_ids(index.search("graded public repo")), ["f2"])
        self.assertEqual(_ids(index.search("redis postgres")), [])
        self.assertEqual(_ids(index.search("unknown")), [])

    def test_label_filter_is_case_insensitive_and_conjunctive(self) -> None:
        index = _index()
        self.assertEqual(_ids(index.search(labels=["DEPENDENCY"])), ["f1", "f4", "f3"])
        self.assertEqual(_ids(index.search(labels=["dependency", "cache"])), ["f3"])
        self.assertEqual(_ids(index.search(labels=["missing"])), [])

    def test_keyword_and_label_combined(self) -> None:
        index = _index()
        self.assertEqual(_ids(index.search("service api", labels=["review"])), ["f2"])

    def test_temporal_filter(self) -> None:
        index = _index()
        self.assertEqual(_ids(index.search(at=150)), ["f1", "f2"])
        self.assertEqual(_ids(index.search(at=200)), ["f2", "f4"])
        self.assertEqual(_ids(index.search(at=300)), ["f2", "f3"])
        self.assertEqual(_ids(index.search(at=0)), [])

    def test_visibility_filter(self) -> None:
        index = _index()
        self.assertEqual(_ids(index.search(visibility=PRIVATE_REPO)), ["f1", "f2"])
        self.assertEqual(_ids(index.search(visibility=PUBLIC_REPO)), ["f2", "f4", "f3"])

    def test_search_rejects_invalid_filters(self) -> None:
        index = _index()
        with self.assertRaises(TypeError):
            index.search(labels="cache")
        with self.assertRaises(ValueError):
            index.search(labels=[""])
        with self.assertRaises(TypeError):
            index.search(at=1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            index.search(visibility="shared")
        with self.assertRaises(TypeError):
            index.search(None)  # type: ignore[arg-type]

    def test_provenance_lookups(self) -> None:
        index = _index()
        self.assertEqual(index.provenance("f2"), (PRIVATE_SRC, PUBLIC_SRC))
        self.assertEqual(_ids(index.facts_from_source("private repo notes")), ["f1", "f2"])
        self.assertEqual(index.facts_from_source("elsewhere"), ())
        self.assertEqual(index.sources(), ("private repo notes", "public repo README"))
        with self.assertRaises(KeyError):
            index.provenance("missing")
        with self.assertRaises(ValueError):
            index.facts_from_source("")

    def test_history_and_labels(self) -> None:
        index = _index()
        self.assertEqual(
            _ids(index.history("service-api", "depends_on")), ["f1", "f4", "f3"]
        )
        self.assertEqual(index.history("service-api", "owns"), ())
        self.assertEqual(index.labels(), ("cache", "dependency", "review"))
        with self.assertRaises(TypeError):
            index.history("service-api", None)  # type: ignore[arg-type]

    def test_results_independent_of_insertion_order(self) -> None:
        facts = _index().search()
        reversed_index = TemporalGraphIndex(reversed(facts))
        self.assertEqual(reversed_index.search("service"), _index().search("service"))
        self.assertEqual(reversed_index.search(at=200), _index().search(at=200))


if __name__ == "__main__":
    unittest.main()
