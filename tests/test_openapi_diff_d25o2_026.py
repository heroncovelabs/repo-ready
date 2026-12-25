import copy
import unittest

from repo_ready.openapi_diff_d25o2_026 import (
    BREAKING,
    NON_BREAKING,
    compare_openapi,
)

JSON = "application/json"
REQUEST = f"request:{JSON}"
RESPONSE = f"response:200:{JSON}"


def _spec(operation, method="post", path="/a", **extra):
    return {"openapi": "3.0.3", "paths": {path: {method: operation}}, **extra}


def _body(schema, required=True):
    return {"requestBody": {"required": required, "content": {JSON: {"schema": schema}}}}


def _response(schema):
    return {"responses": {"200": {"content": {JSON: {"schema": schema}}}}}


def _object(required=(), **properties):
    return {"type": "object", "required": list(required), "properties": properties}


def _records(diff):
    return [(c.kind, c.location, c.name, c.severity) for c in diff.changes]


STRING = {"type": "string"}


class TestEndpointsAndStatuses(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        spec = _spec(_body(_object(a=STRING)))
        for base, candidate in ((spec, copy.deepcopy(spec)), ({}, {})):
            diff = compare_openapi(base, candidate)
            self.assertEqual(diff.changes, ())
            self.assertFalse(diff.has_breaking_changes)

    def test_removed_and_added_endpoints_sorted(self) -> None:
        base = {"paths": {"/b": {"get": {}}, "/a": {"delete": {}, "get": {}}}}
        candidate = {"paths": {"/c": {"get": {}}}}
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in diff.changes],
            [
                ("/a", "get", "endpoint_removed"),
                ("/a", "delete", "endpoint_removed"),
                ("/b", "get", "endpoint_removed"),
                ("/c", "get", "endpoint_added"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_status_codes(self) -> None:
        diff = compare_openapi(
            _spec({"responses": {"200": {}, "404": {}}}),
            _spec({"responses": {200: {}, "201": {}}}),
        )
        self.assertEqual(
            _records(diff),
            [
                ("response_status_added", "response:201", "", NON_BREAKING),
                ("response_status_removed", "response:404", "", BREAKING),
            ],
        )


class TestParameters(unittest.TestCase):
    def test_new_and_newly_required(self) -> None:
        base = _spec({"parameters": [{"name": "q", "in": "query"}]})
        candidate = _spec(
            {
                "parameters": [
                    {"name": "q", "in": "query", "required": True},
                    {"name": "r", "in": "query", "required": True},
                    {"name": "s", "in": "query"},
                ]
            }
        )
        self.assertEqual(
            _records(compare_openapi(base, candidate)),
            [
                ("required_parameter_added", "query", "q", BREAKING),
                ("required_parameter_added", "query", "r", BREAKING),
                ("optional_parameter_added", "query", "s", NON_BREAKING),
            ],
        )

    def test_enum_narrowed_and_widened(self) -> None:
        def spec(values):
            parameter = {"name": "q", "in": "query", "schema": {"enum": values}}
            return _spec({"parameters": [parameter]})

        self.assertEqual(
            _records(compare_openapi(spec(["a", "b"]), spec(["a"]))),
            [("enum_narrowed", "query", "q", BREAKING)],
        )
        self.assertEqual(compare_openapi(spec(["a"]), spec(["a", "b"])).changes, ())


    def test_header_names_ignore_case(self) -> None:
        def spec(name, location="header", required=True):
            parameter = {"name": name, "in": location, "required": required}
            return _spec({"parameters": [parameter]})

        self.assertEqual(compare_openapi(spec("X-Request-Id"), spec("x-request-id")).changes, ())
        self.assertEqual(
            _records(compare_openapi(spec("X-Id", required=False), spec("x-id"))),
            [("required_parameter_added", "header", "x-id", BREAKING)],
        )
        self.assertTrue(
            compare_openapi(spec("id", "query"), spec("ID", "query")).has_breaking_changes
        )


class TestRequestBody(unittest.TestCase):
    def test_enum_added_to_unconstrained_items_and_additional_properties(self) -> None:
        enum = {"enum": ["a"]}
        cases = (
            ({"type": "array"}, {"type": "array", "items": enum}, "[]"),
            ({"type": "object"}, {"type": "object", "additionalProperties": enum}, "{*}"),
            ({"additionalProperties": True}, {"additionalProperties": enum}, "{*}"),
            ({"type": "array"}, {"type": "array", "items": {"items": enum}}, "[][]"),
        )
        for old, new, name in cases:
            with self.subTest(new=new):
                self.assertEqual(
                    _records(compare_openapi(_spec(_body(old)), _spec(_body(new)))),
                    [("enum_narrowed", REQUEST, name, BREAKING)],
                )

    def test_enum_added_to_array_parameter_items(self) -> None:
        def spec(schema):
            return _spec({"parameters": [{"name": "q", "in": "query", "schema": schema}]})

        diff = compare_openapi(
            spec({"type": "array"}), spec({"type": "array", "items": {"enum": ["a"]}})
        )
        self.assertEqual(_records(diff), [("enum_narrowed", "query", "q[]", BREAKING)])

    def test_allowing_additional_properties_is_not_narrowing(self) -> None:
        diff = compare_openapi(
            _spec(_body({"additionalProperties": False})),
            _spec(_body({"additionalProperties": {"enum": ["a"]}})),
        )
        self.assertEqual(diff.changes, ())

    def test_additive_optional_field(self) -> None:
        diff = compare_openapi(
            _spec(_body(_object(a=STRING))), _spec(_body(_object(a=STRING, b=STRING)))
        )
        self.assertEqual(
            _records(diff), [("optional_request_field_added", REQUEST, "b", NON_BREAKING)]
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_fields(self) -> None:
        diff = compare_openapi(
            _spec(_body(_object(a=STRING))),
            _spec(_body(_object(["a", "b"], a=STRING, b=STRING))),
        )
        self.assertEqual(
            _records(diff),
            [
                ("required_request_field_added", REQUEST, "a", BREAKING),
                ("required_request_field_added", REQUEST, "b", BREAKING),
            ],
        )

    def test_new_body(self) -> None:
        schema = _object(["a"], a={"enum": ["x"]})
        self.assertEqual(
            _records(compare_openapi(_spec({}), _spec(_body(schema, required=False)))),
            [("optional_request_body_added", "requestBody", "", NON_BREAKING)],
        )
        self.assertEqual(
            _records(compare_openapi(_spec({}), _spec(_body(schema)))),
            [
                ("required_request_field_added", REQUEST, "a", BREAKING),
                ("required_request_body_added", "requestBody", "", BREAKING),
            ],
        )

    def test_nested_diffs_through_ref_items_and_all_of(self) -> None:
        def spec(item):
            schema = _object(user={"allOf": [_object(tags={"type": "array", "items": item})]})
            return _spec(
                _body({"$ref": "#/components/schemas/Body"}),
                components={"schemas": {"Body": schema}},
            )

        base = spec(_object(kind={"enum": ["a", "b"]}))
        candidate = spec(_object(["id"], kind={"enum": ["a"]}, id=STRING))
        self.assertEqual(
            _records(compare_openapi(base, candidate)),
            [
                ("required_request_field_added", REQUEST, "user.tags[].id", BREAKING),
                ("enum_narrowed", REQUEST, "user.tags[].kind", BREAKING),
            ],
        )


class TestResponses(unittest.TestCase):
    def test_removed_and_added_nested_properties(self) -> None:
        base = _response(_object(user=_object(name=STRING, age=STRING)))
        candidate = _response(_object(user=_object(name=STRING, nick=STRING)))
        self.assertEqual(
            _records(compare_openapi(_spec(base), _spec(candidate))),
            [
                ("response_property_removed", RESPONSE, "user.age", BREAKING),
                ("response_property_added", RESPONSE, "user.nick", NON_BREAKING),
            ],
        )

    def test_removed_content_removes_properties(self) -> None:
        diff = compare_openapi(
            _spec(_response(_object(a=STRING))), _spec({"responses": {"200": {}}})
        )
        self.assertEqual(
            _records(diff), [("response_property_removed", RESPONSE, "a", BREAKING)]
        )

    def test_recursive_schema_terminates(self) -> None:
        def spec(**extra):
            node = _object(next={"$ref": "#/components/schemas/Node"}, **extra)
            return _spec(
                _response({"$ref": "#/components/schemas/Node"}),
                components={"schemas": {"Node": node}},
            )

        diff = compare_openapi(spec(v=STRING), spec())
        self.assertIn(("response_property_removed", RESPONSE, "v", BREAKING), _records(diff))


class TestErrorsAndOutput(unittest.TestCase):
    def test_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], {})
        with self.assertRaises(TypeError):
            compare_openapi({}, "{}")

    def test_malformed_documents(self) -> None:
        bad = (
            {"paths": []},
            _spec([]),
            _spec({"parameters": {}}),
            _spec({"parameters": [{"name": "q"}]}),
            _spec({"parameters": [{"$ref": "#/components/parameters/Missing"}]}),
            _spec({"parameters": [{"$ref": "other.yaml#/P"}]}),
        )
        for document in bad:
            with self.subTest(document=document), self.assertRaises(ValueError):
                compare_openapi(document, document)

    def test_to_dict(self) -> None:
        diff = compare_openapi(_spec({}), {})
        self.assertEqual(
            diff.to_dict(),
            {
                "has_breaking_changes": True,
                "changes": [
                    {
                        "path": "/a",
                        "method": "post",
                        "location": "",
                        "name": "",
                        "kind": "endpoint_removed",
                        "severity": BREAKING,
                    }
                ],
            },
        )


if __name__ == "__main__":
    unittest.main()
