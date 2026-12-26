import copy
import unittest

from repo_ready.openapi_diff_d26o7b_026 import (
    CHANGE_KINDS,
    ChangeRecord,
    DiffReport,
    compare_openapi,
)


def _doc(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _response(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _post(schema=None, required=None, responses=None):
    op = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if schema is not None:
        op["requestBody"] = _body(schema, required)
    return op


def _diff(base, candidate):
    return compare_openapi(_doc(base), _doc(candidate))


def _only(report, kind):
    found = [change for change in report.changes if change.kind == kind]
    assert len(found) == 1, [change.kind for change in report.changes]
    return found[0]


class TestEndpoints(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        report = _diff({"/a": {"get": {}}, "/b": {"get": {}}}, {"/a": {"get": {}}})
        change = _only(report, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/b")
        self.assertIsNone(change.method)
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        report = _diff({"/a": {"get": {}, "delete": {}}}, {"/a": {"get": {}}})
        change = _only(report, "method_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method), ("/a", "delete"))

    def test_added_path_is_non_breaking(self) -> None:
        report = _diff({"/a": {"get": {}}}, {"/a": {"get": {}}, "/b": {"get": {}}})
        change = _only(report, "path_added")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self) -> None:
        report = _diff({"/a": {"get": {}}}, {"/a": {"get": {}, "put": {}}})
        change = _only(report, "method_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.method, "put")

    def test_identical_documents_have_no_changes(self) -> None:
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_non_mapping_document_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], _doc({}))


class TestParameters(unittest.TestCase):
    def _params(self, *params):
        return {"/u": {"get": {"parameters": list(params)}}}

    def test_newly_required_parameter_is_breaking(self) -> None:
        base = self._params()
        cand = self._params({"name": "id", "in": "query", "required": True})
        change = _only(_diff(base, cand), "parameter_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "parameter:query:id")

    def test_newly_added_optional_parameter_is_non_breaking(self) -> None:
        base = self._params()
        cand = self._params({"name": "limit", "in": "query"})
        change = _only(_diff(base, cand), "parameter_added")
        self.assertFalse(change.breaking)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        base = self._params({"name": "q", "in": "query"})
        cand = self._params({"name": "q", "in": "query", "required": True})
        change = _only(_diff(base, cand), "parameter_became_required")
        self.assertTrue(change.breaking)

    def test_parameter_becoming_optional_is_non_breaking(self) -> None:
        base = self._params({"name": "q", "in": "query", "required": True})
        cand = self._params({"name": "q", "in": "query"})
        change = _only(_diff(base, cand), "parameter_became_optional")
        self.assertFalse(change.breaking)

    def test_removed_parameter_is_non_breaking(self) -> None:
        base = self._params({"name": "q", "in": "query"})
        cand = self._params()
        change = _only(_diff(base, cand), "parameter_removed")
        self.assertFalse(change.breaking)

    def test_path_parameter_is_always_required(self) -> None:
        base = {"/u/{id}": {"get": {}}}
        cand = {"/u/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}]}}}
        change = _only(_diff(base, cand), "parameter_added")
        self.assertTrue(change.breaking)

    def test_path_level_parameter_is_inherited(self) -> None:
        base = {"/u": {"parameters": [{"name": "v", "in": "header"}], "get": {}}}
        cand = {"/u": {"parameters": [{"name": "v", "in": "header", "required": True}], "get": {}}}
        change = _only(_diff(base, cand), "parameter_became_required")
        self.assertEqual(change.location, "parameter:header:v")

    def test_parameter_enum_added_where_none_is_breaking(self) -> None:
        base = self._params({"name": "sort", "in": "query"})
        cand = self._params({"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}})
        change = _only(_diff(base, cand), "enum_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "parameter:query:sort")

    def test_parameter_type_change_is_breaking(self) -> None:
        base = self._params({"name": "n", "in": "query", "schema": {"type": "integer"}})
        cand = self._params({"name": "n", "in": "query", "schema": {"type": "string"}})
        change = _only(_diff(base, cand), "type_changed")
        self.assertTrue(change.breaking)


class TestRequestBody(unittest.TestCase):
    def test_request_body_becoming_required_is_breaking(self) -> None:
        schema = {"type": "object"}
        base = {"/u": {"post": _post(schema, required=False)}}
        cand = {"/u": {"post": _post(schema, required=True)}}
        change = _only(_diff(base, cand), "request_body_became_required")
        self.assertTrue(change.breaking)

    def test_request_body_becoming_optional_is_non_breaking(self) -> None:
        schema = {"type": "object"}
        base = {"/u": {"post": _post(schema, required=True)}}
        cand = {"/u": {"post": _post(schema, required=False)}}
        change = _only(_diff(base, cand), "request_body_became_optional")
        self.assertFalse(change.breaking)

    def test_added_optional_request_body_is_non_breaking(self) -> None:
        base = {"/u": {"post": _post()}}
        cand = {"/u": {"post": _post({"type": "object"}, required=False)}}
        change = _only(_diff(base, cand), "request_body_added")
        self.assertFalse(change.breaking)

    def test_added_required_request_body_is_breaking(self) -> None:
        base = {"/u": {"post": _post()}}
        cand = {"/u": {"post": _post({"type": "object"}, required=True)}}
        change = _only(_diff(base, cand), "request_body_added")
        self.assertTrue(change.breaking)

    def test_removed_request_body_is_non_breaking(self) -> None:
        base = {"/u": {"post": _post({"type": "object"})}}
        cand = {"/u": {"post": _post()}}
        change = _only(_diff(base, cand), "request_body_removed")
        self.assertFalse(change.breaking)

    def test_removed_media_type_is_breaking(self) -> None:
        base = {"/u": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {"type": "object"}},
            "application/xml": {"schema": {"type": "object"}},
        }}, "responses": {}}}}
        cand = {"/u": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {"type": "object"}},
        }}, "responses": {}}}}
        change = _only(_diff(base, cand), "media_type_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "requestBody[application/xml]")


class TestRequestSchema(unittest.TestCase):
    def _post_schema(self, schema):
        return {"/u": {"post": _post(schema)}}

    def test_newly_required_request_field_is_breaking(self) -> None:
        base = self._post_schema({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post_schema({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        change = _only(_diff(base, cand), "property_became_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "requestBody[application/json].name")

    def test_added_required_request_field_is_breaking(self) -> None:
        base = self._post_schema({"type": "object", "properties": {}})
        cand = self._post_schema({"type": "object", "properties": {"age": {"type": "integer"}}, "required": ["age"]})
        change = _only(_diff(base, cand), "property_added")
        self.assertTrue(change.breaking)

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        base = self._post_schema({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post_schema({
            "type": "object",
            "properties": {"name": {"type": "string"}, "nickname": {"type": "string"}},
        })
        report = _diff(base, cand)
        change = _only(report, "property_added")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_request_field_becoming_optional_is_non_breaking(self) -> None:
        base = self._post_schema({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        cand = self._post_schema({"type": "object", "properties": {"name": {"type": "string"}}})
        change = _only(_diff(base, cand), "property_became_optional")
        self.assertFalse(change.breaking)

    def test_removed_request_field_is_non_breaking(self) -> None:
        base = self._post_schema({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post_schema({"type": "object", "properties": {}})
        change = _only(_diff(base, cand), "property_removed")
        self.assertFalse(change.breaking)

    def test_request_field_type_change_is_breaking(self) -> None:
        base = self._post_schema({"type": "object", "properties": {"age": {"type": "integer"}}})
        cand = self._post_schema({"type": "object", "properties": {"age": {"type": "string"}}})
        change = _only(_diff(base, cand), "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "requestBody[application/json].age")

    def test_request_enum_value_removed_is_breaking(self) -> None:
        base = self._post_schema({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin", "user"]}}})
        cand = self._post_schema({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin"]}}})
        change = _only(_diff(base, cand), "enum_value_removed")
        self.assertTrue(change.breaking)

    def test_request_enum_value_added_is_non_breaking(self) -> None:
        base = self._post_schema({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin"]}}})
        cand = self._post_schema({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin", "user"]}}})
        change = _only(_diff(base, cand), "enum_value_added")
        self.assertFalse(change.breaking)

    def test_request_enum_added_to_field_without_one_is_breaking(self) -> None:
        base = self._post_schema({"type": "object", "properties": {"role": {"type": "string"}}})
        cand = self._post_schema({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin"]}}})
        change = _only(_diff(base, cand), "enum_added")
        self.assertTrue(change.breaking)

    def test_request_enum_removed_altogether_is_non_breaking(self) -> None:
        base = self._post_schema({"type": "object", "properties": {
            "role": {"type": "string", "enum": ["admin"]}}})
        cand = self._post_schema({"type": "object", "properties": {"role": {"type": "string"}}})
        change = _only(_diff(base, cand), "enum_removed")
        self.assertFalse(change.breaking)


class TestResponses(unittest.TestCase):
    def _get(self, responses):
        return {"/u": {"get": {"responses": responses}}}

    def test_removed_status_code_is_breaking(self) -> None:
        base = self._get({"200": {"description": "ok"}, "404": {"description": "missing"}})
        cand = self._get({"200": {"description": "ok"}})
        change = _only(_diff(base, cand), "status_code_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "response[404]")

    def test_added_status_code_is_non_breaking(self) -> None:
        base = self._get({"200": {"description": "ok"}})
        cand = self._get({"200": {"description": "ok"}, "404": {"description": "missing"}})
        change = _only(_diff(base, cand), "status_code_added")
        self.assertFalse(change.breaking)

    def test_removed_response_property_is_breaking(self) -> None:
        schema = {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}}
        smaller = {"type": "object", "properties": {"id": {"type": "string"}}}
        base = self._get({"200": _response(schema)})
        cand = self._get({"200": _response(smaller)})
        change = _only(_diff(base, cand), "property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "response[200][application/json].name")

    def test_added_response_property_is_non_breaking(self) -> None:
        base = self._get({"200": _response({"type": "object", "properties": {"id": {"type": "string"}}})})
        cand = self._get({"200": _response({"type": "object", "properties": {
            "id": {"type": "string"}, "extra": {"type": "string"}}})})
        change = _only(_diff(base, cand), "property_added")
        self.assertFalse(change.breaking)

    def test_response_property_becoming_optional_is_breaking(self) -> None:
        base = self._get({"200": _response({"type": "object", "properties": {"id": {"type": "string"}},
                                            "required": ["id"]})})
        cand = self._get({"200": _response({"type": "object", "properties": {"id": {"type": "string"}}})})
        change = _only(_diff(base, cand), "property_became_optional")
        self.assertTrue(change.breaking)

    def test_response_property_becoming_required_is_non_breaking(self) -> None:
        base = self._get({"200": _response({"type": "object", "properties": {"id": {"type": "string"}}})})
        cand = self._get({"200": _response({"type": "object", "properties": {"id": {"type": "string"}},
                                            "required": ["id"]})})
        change = _only(_diff(base, cand), "property_became_required")
        self.assertFalse(change.breaking)

    def test_response_type_change_is_breaking(self) -> None:
        base = self._get({"200": _response({"type": "object", "properties": {"n": {"type": "integer"}}})})
        cand = self._get({"200": _response({"type": "object", "properties": {"n": {"type": "string"}}})})
        change = _only(_diff(base, cand), "type_changed")
        self.assertTrue(change.breaking)

    def test_response_enum_value_removed_is_breaking(self) -> None:
        base = self._get({"200": _response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open", "closed"]}}})})
        cand = self._get({"200": _response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open"]}}})})
        change = _only(_diff(base, cand), "enum_value_removed")
        self.assertTrue(change.breaking)

    def test_response_enum_added_to_field_without_one_is_breaking(self) -> None:
        base = self._get({"200": _response({"type": "object", "properties": {"state": {"type": "string"}}})})
        cand = self._get({"200": _response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open"]}}})})
        change = _only(_diff(base, cand), "enum_added")
        self.assertTrue(change.breaking)

    def test_response_enum_value_added_is_non_breaking(self) -> None:
        base = self._get({"200": _response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open"]}}})})
        cand = self._get({"200": _response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open", "closed"]}}})})
        change = _only(_diff(base, cand), "enum_value_added")
        self.assertFalse(change.breaking)

    def test_response_enum_removed_altogether_is_non_breaking(self) -> None:
        base = self._get({"200": _response({"type": "object", "properties": {
            "state": {"type": "string", "enum": ["open"]}}})})
        cand = self._get({"200": _response({"type": "object", "properties": {"state": {"type": "string"}}})})
        change = _only(_diff(base, cand), "enum_removed")
        self.assertFalse(change.breaking)

    def test_added_media_type_is_non_breaking(self) -> None:
        base = self._get({"200": _response({"type": "object"})})
        cand = self._get({"200": {"description": "ok", "content": {
            "application/json": {"schema": {"type": "object"}},
            "text/plain": {"schema": {"type": "string"}},
        }}})
        change = _only(_diff(base, cand), "media_type_added")
        self.assertFalse(change.breaking)


class TestNestedSchemas(unittest.TestCase):
    def _nested(self, inner):
        return {"/u": {"post": _post({"type": "object", "properties": {"address": inner}})}}

    def test_nested_required_field_added_is_breaking(self) -> None:
        base = self._nested({"type": "object", "properties": {"zip": {"type": "string"}}})
        cand = self._nested({"type": "object", "properties": {
            "zip": {"type": "string"}, "country": {"type": "string"}}, "required": ["country"]})
        change = _only(_diff(base, cand), "property_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "requestBody[application/json].address.country")

    def test_nested_optional_field_added_is_non_breaking(self) -> None:
        base = self._nested({"type": "object", "properties": {"zip": {"type": "string"}}})
        cand = self._nested({"type": "object", "properties": {
            "zip": {"type": "string"}, "country": {"type": "string"}}})
        report = _diff(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_only(report, "property_added").location,
                         "requestBody[application/json].address.country")

    def test_nested_type_change_is_breaking(self) -> None:
        base = self._nested({"type": "object", "properties": {"zip": {"type": "string"}}})
        cand = self._nested({"type": "object", "properties": {"zip": {"type": "integer"}}})
        change = _only(_diff(base, cand), "type_changed")
        self.assertEqual(change.location, "requestBody[application/json].address.zip")

    def test_array_items_are_compared(self) -> None:
        base = {"/u": {"get": {"responses": {"200": _response({
            "type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}}}})}}}}
        cand = {"/u": {"get": {"responses": {"200": _response({
            "type": "array", "items": {"type": "object", "properties": {}}})}}}}
        change = _only(_diff(base, cand), "property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "response[200][application/json].items.id")

    def test_reference_is_resolved(self) -> None:
        def document(zip_type):
            return {
                "openapi": "3.0.3",
                "paths": {"/u": {"post": _post({"$ref": "#/components/schemas/Address"})}},
                "components": {"schemas": {"Address": {"type": "object", "properties": {
                    "zip": {"type": zip_type}}}}},
            }

        report = compare_openapi(document("string"), document("integer"))
        change = _only(report, "type_changed")
        self.assertEqual(change.location, "requestBody[application/json].zip")

    def test_recursive_reference_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = {"openapi": "3.0.3", "paths": {"/n": {"post": _post({"$ref": "#/components/schemas/Node"})}},
                "components": {"schemas": {"Node": node}}}
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = compare_openapi(base, cand)
        self.assertEqual(_only(report, "property_added").location,
                         "requestBody[application/json].label")

    def test_unresolvable_reference_is_rejected(self) -> None:
        base = _doc({"/u": {"post": _post({"$ref": "#/components/schemas/Missing"})}})
        with self.assertRaises(ValueError):
            compare_openapi(base, copy.deepcopy(base))


class TestReportContract(unittest.TestCase):
    def _mixed(self):
        base = _doc({
            "/b": {"get": {"responses": {"200": {"description": "ok"}}}},
            "/a": {"get": {"responses": {"200": _response({"type": "object", "properties": {
                "x": {"type": "string"}, "y": {"type": "string"}}})}}, "delete": {}},
        })
        cand = _doc({
            "/c": {"get": {}},
            "/a": {"get": {"responses": {"200": _response({"type": "object", "properties": {
                "x": {"type": "integer"}}})}}},
        })
        return base, cand

    def test_changes_are_sorted_and_deterministic(self) -> None:
        base, cand = self._mixed()
        first = compare_openapi(base, cand)
        second = compare_openapi(copy.deepcopy(base), copy.deepcopy(cand))
        self.assertEqual(first, second)
        keys = [(c.path, c.method or "", c.location or "", c.kind, c.message) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(all(isinstance(change, ChangeRecord) for change in first.changes))
        self.assertTrue(all(change.kind in CHANGE_KINDS for change in first.changes))

    def test_has_breaking_changes_is_a_boolean_gate(self) -> None:
        base, cand = self._mixed()
        report = compare_openapi(base, cand)
        self.assertIsInstance(report, DiffReport)
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual(
            {change.breaking for change in report.breaking_changes}, {True})
        self.assertEqual(
            {change.breaking for change in report.non_breaking_changes}, {False})

    def test_additive_only_change_passes_the_gate(self) -> None:
        base = _doc({"/a": {"get": {}}})
        cand = _doc({"/a": {"get": {}, "post": {}}, "/b": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertIs(report.has_breaking_changes, False)
        self.assertEqual(len(report.changes), 2)

    def test_to_dict_reports_verdict_and_changes(self) -> None:
        report = _diff({"/a": {"get": {}}}, {})
        data = report.to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "path_removed")


if __name__ == "__main__":
    unittest.main()
