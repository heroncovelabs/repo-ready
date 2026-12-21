"""Tests for the dataclass and TypedDict Markdown schema table generator."""

from __future__ import annotations

import dataclasses
import textwrap
import unittest

from repo_ready.dataclass_schema_doc_generator import (
    SIGNATURE,
    SchemaDefinition,
    SchemaField,
    extract_schemas,
    generate_schema_doc,
    render_schema_markdown,
)


def _source(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


ONTOLOGY_SOURCE = _source(
    '''
    from __future__ import annotations

    import dataclasses
    from dataclasses import KW_ONLY, dataclass, field
    from typing import ClassVar, NotRequired, Required, TypedDict


    @dataclass(frozen=True)
    class RepoRecord:
        """A repository tracked by the Graded review.

        Further detail that is not rendered.
        """

        slug: str
        """Owner and name of the public repo."""
        visibility: str = "public repo"
        tags: list[str] = field(default_factory=list)
        weight: float = field(default=1.0)
        registry: ClassVar[dict[str, str]] = {}
        _: KW_ONLY
        parent: "RepoRecord | None" = None


    @dataclasses.dataclass
    class PrivateRepoRecord(RepoRecord):
        token_ref: str = field()


    class GradeEntry(TypedDict, total=False):
        """One Graded result for a private repo."""

        score: Required[int]
        note: str
        """Free text | may contain pipes."""


    class DetailedGradeEntry(GradeEntry):
        reviewer_team: str
        extra: NotRequired[bool]


    Summary = TypedDict("Summary", {"count": int, "label": NotRequired[str]})


    class Plain:
        value: int = 0
    '''
)


class ExtractSchemasTests(unittest.TestCase):
    def setUp(self) -> None:
        self.schemas = {schema.name: schema for schema in extract_schemas(ONTOLOGY_SOURCE)}

    def test_finds_schemas_in_source_order(self) -> None:
        self.assertEqual(
            [schema.name for schema in extract_schemas(ONTOLOGY_SOURCE)],
            ["RepoRecord", "PrivateRepoRecord", "GradeEntry", "DetailedGradeEntry", "Summary"],
        )

    def test_dataclass_fields_defaults_and_descriptions(self) -> None:
        schema = self.schemas["RepoRecord"]
        self.assertEqual(schema.kind, "dataclass")
        self.assertEqual(schema.line, 9)
        self.assertEqual(schema.description, "A repository tracked by the Graded review.")
        self.assertEqual(
            schema.fields,
            (
                SchemaField("slug", "str", True, None, "Owner and name of the public repo."),
                SchemaField("visibility", "str", False, "'public repo'"),
                SchemaField("tags", "list[str]", False, "list()"),
                SchemaField("weight", "float", False, "1.0"),
                SchemaField("parent", "RepoRecord | None", False, "None"),
            ),
        )

    def test_dataclass_inherits_fields_from_earlier_dataclass(self) -> None:
        schema = self.schemas["PrivateRepoRecord"]
        self.assertEqual(
            [item.name for item in schema.fields],
            ["slug", "visibility", "tags", "weight", "parent", "token_ref"],
        )
        self.assertTrue(schema.fields[-1].required)
        self.assertIsNone(schema.fields[-1].default)

    def test_typeddict_totality_and_required_wrappers(self) -> None:
        schema = self.schemas["GradeEntry"]
        self.assertEqual(schema.kind, "typeddict")
        self.assertEqual(
            schema.fields,
            (
                SchemaField("score", "int", True),
                SchemaField("note", "str", False, None, "Free text | may contain pipes."),
            ),
        )

    def test_typeddict_subclass_inherits_and_uses_own_totality(self) -> None:
        schema = self.schemas["DetailedGradeEntry"]
        self.assertEqual(
            [(item.name, item.required) for item in schema.fields],
            [("score", True), ("note", False), ("reviewer_team", True), ("extra", False)],
        )
        self.assertEqual(schema.fields[-1].annotation, "bool")

    def test_functional_typeddict(self) -> None:
        schema = self.schemas["Summary"]
        self.assertEqual(
            schema.fields,
            (SchemaField("count", "int", True), SchemaField("label", "str", False)),
        )

    def test_functional_typeddict_total_false(self) -> None:
        (schema,) = extract_schemas(
            'import typing\nT = typing.TypedDict("T", {"a": int}, total=False)\n'
        )
        self.assertEqual(schema.fields, (SchemaField("a", "int", False),))

    def test_redefined_field_keeps_inherited_position(self) -> None:
        source = _source(
            """
            from dataclasses import dataclass

            @dataclass
            class Base:
                a: int
                b: int

            @dataclass
            class Child(Base):
                c: int = 3
                a: int = 1
            """
        )
        child = extract_schemas(source)[1]
        self.assertEqual(
            [(item.name, item.default) for item in child.fields],
            [("a", "1"), ("b", None), ("c", "3")],
        )

    def test_ignores_non_schema_and_nested_classes(self) -> None:
        source = _source(
            """
            from dataclasses import dataclass

            def build():
                @dataclass
                class Inner:
                    x: int

            class Outer:
                @dataclass
                class Nested:
                    y: int
            """
        )
        self.assertEqual(extract_schemas(source), [])

    def test_empty_schema_has_no_fields(self) -> None:
        (schema,) = extract_schemas("from typing import TypedDict\nclass E(TypedDict):\n    pass\n")
        self.assertEqual(schema.fields, ())
        self.assertEqual(schema.description, "")

    def test_to_dict_is_serializable_mapping(self) -> None:
        payload = self.schemas["Summary"].to_dict()
        self.assertEqual(
            payload,
            {
                "name": "Summary",
                "kind": "typeddict",
                "line": 43,
                "description": "",
                "fields": [
                    {"name": "count", "annotation": "int", "required": True, "default": None, "description": ""},
                    {"name": "label", "annotation": "str", "required": False, "default": None, "description": ""},
                ],
            },
        )

    def test_results_are_frozen(self) -> None:
        schema = self.schemas["Summary"]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schema.name = "Other"  # type: ignore[misc]


class InvalidInputTests(unittest.TestCase):
    def test_non_string_source(self) -> None:
        with self.assertRaises(TypeError):
            extract_schemas(b"class A: pass")  # type: ignore[arg-type]

    def test_syntax_error_reports_line(self) -> None:
        with self.assertRaisesRegex(ValueError, r"line 2"):
            extract_schemas("x = 1\nclass :\n")

    def test_duplicate_schema_name(self) -> None:
        source = _source(
            """
            from dataclasses import dataclass

            @dataclass
            class A:
                x: int

            @dataclass
            class A:
                y: int
            """
        )
        with self.assertRaisesRegex(ValueError, r"'A' is defined more than once \(lines 4 and 8\)"):
            extract_schemas(source)

    def test_field_with_default_and_factory(self) -> None:
        source = "from dataclasses import dataclass, field\n@dataclass\nclass A:\n    x: list = field(default=1, default_factory=list)\n"
        with self.assertRaisesRegex(ValueError, "both default and default_factory"):
            extract_schemas(source)

    def test_malformed_functional_typeddicts(self) -> None:
        cases = {
            'T = TypedDict("T")': "needs a name and a field mapping",
            'T = TypedDict(name, {"a": int})': "needs a string name",
            'T = TypedDict("T", fields)': "needs a literal dict",
            'T = TypedDict("T", {1: int})': "non-string key",
            'T = TypedDict("T", {"a": int}, total=flag)': "must be True or False",
        }
        for source, message in cases.items():
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, message):
                    extract_schemas(source)

    def test_non_literal_total_on_class(self) -> None:
        with self.assertRaisesRegex(ValueError, "total= of 'T'"):
            extract_schemas("class T(TypedDict, total=1):\n    a: int\n")

    def test_invalid_titles(self) -> None:
        with self.assertRaises(TypeError):
            render_schema_markdown([], title=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_schema_markdown([], title="   ")

    def test_non_schema_items(self) -> None:
        with self.assertRaises(TypeError):
            render_schema_markdown([{"name": "A"}])  # type: ignore[list-item]


class RenderMarkdownTests(unittest.TestCase):
    def test_full_document(self) -> None:
        source = _source(
            '''
            from dataclasses import dataclass, field
            from typing import TypedDict

            @dataclass
            class Repo:
                """A public repo entry."""

                name: str
                """Repository | slug."""
                tags: list[str] = field(default_factory=list)

            class Empty(TypedDict):
                pass
            '''
        )
        expected = _source(
            """
            # Ontology schemas

            ## `Repo`

            Dataclass defined at line 5.

            A public repo entry.

            | Field | Type | Required | Default | Description |
            | --- | --- | --- | --- | --- |
            | `name` | `str` | yes | - | Repository \\| slug. |
            | `tags` | `list[str]` | no | `list()` | - |

            ## `Empty`

            TypedDict defined at line 12.

            _No fields._

            """
        ) + f"_{SIGNATURE}_\n"
        self.assertEqual(generate_schema_doc(source, title="Ontology schemas"), expected)

    def test_no_schemas(self) -> None:
        self.assertEqual(
            generate_schema_doc("x = 1\n"),
            "# Schema reference\n\n_No dataclass or TypedDict schemas found._\n\n"
            f"_{SIGNATURE}_\n",
        )

    def test_cells_escape_pipes_and_backticks(self) -> None:
        schema = SchemaDefinition(
            name="Odd",
            kind="dataclass",
            fields=(SchemaField("x", "Literal['a|b']", False, "'`'", "multi\nline"),),
            line=1,
        )
        markdown = render_schema_markdown([schema])
        self.assertIn("| `x` | `Literal['a\\|b']` | no | `'''` | multi line |", markdown)

    def test_output_is_deterministic(self) -> None:
        first = generate_schema_doc(ONTOLOGY_SOURCE)
        second = generate_schema_doc(ONTOLOGY_SOURCE)
        self.assertEqual(first, second)
        self.assertTrue(first.endswith(f"_{SIGNATURE}_\n"))
        self.assertIn("The Ormas team", first)

    def test_title_is_collapsed_to_one_line(self) -> None:
        self.assertTrue(
            render_schema_markdown([], title="Private repo\nschemas").startswith(
                "# Private repo schemas\n"
            )
        )


if __name__ == "__main__":
    unittest.main()
