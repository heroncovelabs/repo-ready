import copy
import json
import unittest

from repo_ready.openapi_diff_d25o4_102 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    OpenApiDiffReport,
    compare_openapi,
)


def _doc(paths: dict, components: dict | None = None) -> dict:
    document: dict = {"openapi": "3.0.3", "paths": paths}
    if components is not None:
        document["components"] = components
    return document


def _json_body(schema: dict) -> dict:
    return {"content": {"application/json": {"schema": schema}}}


def _pets(get_params=None, post_schema=None, responses=None) -> dict:
    get_op: dict = {"responses": responses or {"200": {"description": "ok"}}}
    if get_params is not None:
        get_op["parameters"] = get_params
    post_op: dict = {"responses": {"201": {"description": "created"}}}
    if post_schema is not None:
        post_op["requestBody"] = _json_body(post_schema)
    return {"get": get_op, "post": post_op}


def _kinds(report: OpenApiDiffReport) -> list[tuple[str, str]]:
    return [(c.severity, c.kind) for c in report.changes]


class TestIdenticalDocuments(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        doc = _doc({"/pets": _pets(get_params=[{"name": "limit", "in": "query"}])})
        report = compare_openapi(doc, copy.deepcopy(doc))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_empty_documents_have_no_changes(self) -> None:
        report = compare_openapi({}, {})
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestPathsAndOperations(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        base = _doc({"/pets": _pets(), "/owners": _pets()})
        candidate = _doc({"/pets": _pets()})
        report = compare_openapi(base, candidate)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(len(report.changes), 1)
        change = report.changes[0]
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.kind, "path_removed")
        self.assertEqual(change.path, "/owners")
        self.assertIsNone(change.method)
        self.assertEqual(change.location, "paths./owners")

    def test_removed_operation_is_breaking(self) -> None:
        base = _doc({"/pets": _pets()})
        candidate = _doc({"/pets": {"get": _pets()["get"]}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(BREAKING, "operation_removed")])
        change = report.changes[0]
        self.assertEqual(change.method, "post")
        self.assertEqual(change.path, "/pets")
        self.assertEqual(change.location, "paths./pets.post")

    def test_added_path_and_operation_are_non_breaking(self) -> None:
        base = _doc({"/pets": {"get": _pets()["get"]}})
        candidate = _doc({"/pets": _pets(), "/owners": _pets()})
        report = compare_openapi(base, candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(
            _kinds(report),
            [
                (NON_BREAKING, "path_added"),
                (NON_BREAKING, "operation_added"),
            ],
        )

    def test_removed_status_code_is_breaking(self) -> None:
        base = _doc({"/pets": _pets(responses={"200": {"description": "ok"},
                                               "404": {"description": "missing"}})})
        candidate = _doc({"/pets": _pets(responses={"200": {"description": "ok"}})})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(BREAKING, "response_status_removed")])
        self.assertEqual(report.changes[0].location, "paths./pets.get.responses.404")

    def test_added_status_code_is_non_breaking(self) -> None:
        base = _doc({"/pets": _pets()})
        candidate = _doc({"/pets": _pets(responses={"200": {"description": "ok"},
                                                    "404": {"description": "missing"}})})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(NON_BREAKING, "response_status_added")])
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        base = _doc({"/pets": _pets(get_params=[])})
        candidate = _doc({"/pets": _pets(get_params=[
            {"name": "limit", "in": "query", "required": True}])})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(BREAKING, "parameter_required_added")])
        change = report.changes[0]
        self.assertEqual(change.location, "paths./pets.get.parameters.limit")
        self.assertEqual(change.method, "get")

    def test_existing_optional_parameter_becoming_required_is_breaking(self) -> None:
        base = _doc({"/pets": _pets(get_params=[{"name": "limit", "in": "query"}])})
        candidate = _doc({"/pets": _pets(get_params=[
            {"name": "limit", "in": "query", "required": True}])})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(BREAKING, "parameter_required_added")])

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        base = _doc({"/pets": _pets(get_params=[])})
        candidate = _doc({"/pets": _pets(get_params=[{"name": "q", "in": "query"}])})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(NON_BREAKING, "parameter_added")])

    def test_removed_parameter_is_non_breaking(self) -> None:
        base = _doc({"/pets": _pets(get_params=[{"name": "q", "in": "query"}])})
        candidate = _doc({"/pets": _pets(get_params=[])})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(NON_BREAKING, "parameter_removed")])

    def test_path_level_parameter_is_inherited_by_operations(self) -> None:
        base = _doc({"/pets/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
        }})
        candidate = _doc({"/pets/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
        }})
        self.assertEqual(compare_openapi(base, candidate).changes, ())

    def test_parameter_ref_is_resolved(self) -> None:
        components = {"parameters": {"Limit": {"name": "limit", "in": "query"}}}
        base = _doc({"/pets": _pets(get_params=[{"$ref": "#/components/parameters/Limit"}])},
                    components)
        candidate_components = {"parameters": {
            "Limit": {"name": "limit", "in": "query", "required": True}}}
        candidate = _doc({"/pets": _pets(get_params=[{"$ref": "#/components/parameters/Limit"}])},
                         candidate_components)
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(BREAKING, "parameter_required_added")])


class TestRequestSchemas(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self) -> None:
        base = _doc({"/pets": _pets(post_schema={
            "type": "object", "properties": {"name": {"type": "string"}}})})
        candidate = _doc({"/pets": _pets(post_schema={
            "type": "object",
            "properties": {"name": {"type": "string"}, "tag": {"type": "string"}},
            "required": ["tag"]})})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(BREAKING, "request_field_required_added")])
        self.assertEqual(report.changes[0].location,
                         "paths./pets.post.requestBody.tag")

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        base = _doc({"/pets": _pets(post_schema={
            "type": "object", "properties": {"name": {"type": "string"}}})})
        candidate = _doc({"/pets": _pets(post_schema={
            "type": "object", "properties": {"name": {"type": "string"}},
            "required": ["name"]})})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(BREAKING, "request_field_required_added")])

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        base = _doc({"/pets": _pets(post_schema={
            "type": "object", "properties": {"name": {"type": "string"}}})})
        candidate = _doc({"/pets": _pets(post_schema={
            "type": "object",
            "properties": {"name": {"type": "string"}, "color": {"type": "string"}}})})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(NON_BREAKING, "field_added")])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_body_is_non_breaking_and_added_is_breaking(self) -> None:
        with_body = _doc({"/pets": _pets(post_schema={"type": "object"})})
        without_body = _doc({"/pets": _pets()})
        self.assertEqual(_kinds(compare_openapi(with_body, without_body)),
                         [(NON_BREAKING, "request_body_removed")])
        self.assertEqual(_kinds(compare_openapi(without_body, with_body)),
                         [(BREAKING, "request_body_added")])

    def test_request_ref_schema_is_resolved(self) -> None:
        components = {"schemas": {"Pet": {"type": "object",
                                          "properties": {"name": {"type": "string"}}}}}
        base = _doc({"/pets": _pets(post_schema={"$ref": "#/components/schemas/Pet"})},
                    components)
        new_components = {"schemas": {"Pet": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"]}}}
        candidate = _doc({"/pets": _pets(post_schema={"$ref": "#/components/schemas/Pet"})},
                         new_components)
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(BREAKING, "request_field_required_added")])


class TestResponseSchemas(unittest.TestCase):
    def test_removed_response_property_is_breaking(self) -> None:
        base = _doc({"/pets": _pets(responses={"200": _json_body({
            "type": "object",
            "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}})})})
        candidate = _doc({"/pets": _pets(responses={"200": _json_body({
            "type": "object", "properties": {"id": {"type": "integer"}}})})})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(BREAKING, "response_property_removed")])
        self.assertEqual(report.changes[0].location,
                         "paths./pets.get.responses.200.name")

    def test_added_response_property_is_non_breaking(self) -> None:
        base = _doc({"/pets": _pets(responses={"200": _json_body({
            "type": "object", "properties": {"id": {"type": "integer"}}})})})
        candidate = _doc({"/pets": _pets(responses={"200": _json_body({
            "type": "object",
            "properties": {"id": {"type": "integer"}, "age": {"type": "integer"}}})})})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(NON_BREAKING, "field_added")])


class TestNestedSchemas(unittest.TestCase):
    def test_nested_enum_narrowing_is_breaking(self) -> None:
        base = _doc({"/pets": _pets(post_schema={
            "type": "object",
            "properties": {"owner": {
                "type": "object",
                "properties": {"role": {"type": "string",
                                        "enum": ["admin", "member", "guest"]}}}}})})
        candidate = _doc({"/pets": _pets(post_schema={
            "type": "object",
            "properties": {"owner": {
                "type": "object",
                "properties": {"role": {"type": "string",
                                        "enum": ["admin", "member"]}}}}})})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(BREAKING, "enum_value_removed")])
        change = report.changes[0]
        self.assertEqual(change.location, "paths./pets.post.requestBody.owner.role")
        self.assertIn("'guest'", change.detail)

    def test_enum_widening_is_non_breaking(self) -> None:
        base = _doc({"/pets": _pets(post_schema={
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": ["dog"]}}})})
        candidate = _doc({"/pets": _pets(post_schema={
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": ["dog", "cat"]}}})})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(NON_BREAKING, "enum_value_added")])

    def test_nested_required_field_inside_object_is_breaking(self) -> None:
        base = _doc({"/pets": _pets(post_schema={
            "type": "object",
            "properties": {"owner": {
                "type": "object", "properties": {"name": {"type": "string"}}}}})})
        candidate = _doc({"/pets": _pets(post_schema={
            "type": "object",
            "properties": {"owner": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                "required": ["email"]}}})})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(BREAKING, "request_field_required_added")])
        self.assertEqual(report.changes[0].location,
                         "paths./pets.post.requestBody.owner.email")

    def test_array_items_are_compared(self) -> None:
        base = _doc({"/pets": _pets(post_schema={
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {
                "type": "object", "properties": {"label": {"type": "string"}}}}}})})
        candidate = _doc({"/pets": _pets(post_schema={
            "type": "object",
            "properties": {"tags": {"type": "array", "items": {
                "type": "object", "properties": {}}}}})})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [(NON_BREAKING, "request_field_removed")])
        self.assertEqual(report.changes[0].location,
                         "paths./pets.post.requestBody.tags[].label")


class TestOrderingAndValidation(unittest.TestCase):
    def test_breaking_changes_sort_first_and_output_is_deterministic(self) -> None:
        base = _doc({"/a": _pets(), "/b": _pets()})
        candidate = _doc({"/c": _pets()})
        report = compare_openapi(base, candidate)
        self.assertEqual(
            _kinds(report),
            [
                (BREAKING, "path_removed"),
                (BREAKING, "path_removed"),
                (NON_BREAKING, "path_added"),
            ],
        )
        self.assertEqual([c.path for c in report.changes], ["/a", "/b", "/c"])
        self.assertEqual(compare_openapi(base, candidate), report)

    def test_accepts_json_text(self) -> None:
        base = json.dumps(_doc({"/pets": _pets()}))
        candidate = json.dumps(_doc({"/pets": _pets()}))
        self.assertEqual(compare_openapi(base, candidate).changes, ())

    def test_to_dict_shape(self) -> None:
        report = compare_openapi(_doc({"/a": _pets()}), _doc({}))
        self.assertEqual(
            report.to_dict(),
            {
                "has_breaking_changes": True,
                "changes": [
                    {
                        "severity": BREAKING,
                        "kind": "path_removed",
                        "path": "/a",
                        "method": None,
                        "location": "paths./a",
                        "detail": "path /a was removed",
                    }
                ],
            },
        )

    def test_invalid_json_text_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi("{not json", {})

    def test_non_object_document_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], {})
        with self.assertRaises(TypeError):
            compare_openapi({}, 42)

    def test_non_object_paths_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, {})

    def test_external_ref_raises_value_error(self) -> None:
        base = _doc({"/pets": _pets(get_params=[{"$ref": "other.yaml#/x"}])})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)

    def test_unresolved_ref_raises_value_error(self) -> None:
        base = _doc({"/pets": _pets(get_params=[{"$ref": "#/components/parameters/Nope"}])})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)


if __name__ == "__main__":
    unittest.main()
