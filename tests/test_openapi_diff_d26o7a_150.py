import copy
import json
import random
import unittest

from repo_ready.openapi_diff_d26o7a_150 import ApiChange, DiffReport, compare_openapi


def _spec(paths, components=None):
    spec = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components is not None:
        spec["components"] = components
    return spec


def _body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _post(schema, required=None, status="200", response_schema=None):
    """A path item with one ``post`` operation: a request body and one response."""
    response = {"description": "ok"}
    if response_schema is not None:
        response["content"] = {"application/json": {"schema": response_schema}}
    return {"post": {"requestBody": _body(schema, required), "responses": {status: response}}}


def _report(base, candidate) -> DiffReport:
    return compare_openapi(base, candidate)


def _kinds(report: DiffReport):
    return [(c.kind, c.breaking) for c in report.changes]


def _only(report: DiffReport) -> ApiChange:
    assert len(report.changes) == 1, report.changes
    return report.changes[0]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        base = _spec({"/items": _post({"type": "object", "properties": {"a": {"type": "string"}}})})
        report = _report(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_empty_documents_have_no_changes(self) -> None:
        self.assertEqual(_report({}, {}).changes, ())

    def test_json_text_is_accepted(self) -> None:
        base = _spec({"/a": {"get": {}}})
        report = _report(json.dumps(base), json.dumps(_spec({})))
        self.assertTrue(report.has_breaking_changes)


class TestEndpoints(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        change = _only(_report(_spec({"/a": {"get": {}}}), _spec({})))
        self.assertEqual((change.kind, change.breaking, change.path), ("path_removed", True, "/a"))

    def test_removed_operation_is_breaking(self) -> None:
        change = _only(_report(_spec({"/a": {"get": {}, "delete": {}}}), _spec({"/a": {"get": {}}})))
        self.assertEqual((change.kind, change.breaking, change.method), ("operation_removed", True, "delete"))

    def test_removed_response_status_is_breaking(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "x"}}}}})
        candidate = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.status), ("response_status_removed", True, "404"))

    def test_added_path_is_non_breaking(self) -> None:
        change = _only(_report(_spec({}), _spec({"/new": {"get": {}}})))
        self.assertEqual((change.kind, change.breaking), ("path_added", False))

    def test_added_method_is_non_breaking(self) -> None:
        change = _only(_report(_spec({"/a": {"get": {}}}), _spec({"/a": {"get": {}, "head": {}}})))
        self.assertEqual((change.kind, change.breaking, change.method), ("operation_added", False, "head"))

    def test_added_status_code_is_non_breaking(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        candidate = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}, "202": {"description": "y"}}}}})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.status), ("response_status_added", False, "202"))

    def test_added_response_property_is_non_breaking(self) -> None:
        base = _spec({"/items": _post({}, response_schema={"type": "object", "properties": {"id": {"type": "string"}}})})
        candidate = _spec({"/items": _post({}, response_schema={"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("response_property_added", False, "name"))

    def test_removed_response_property_is_breaking(self) -> None:
        base = _spec({"/items": _post({}, response_schema={"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}}})})
        candidate = _spec({"/items": _post({}, response_schema={"type": "object", "properties": {
            "id": {"type": "string"}}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("response_property_removed", True, "name"))

    def test_removed_media_type_is_breaking(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": {"content": {
            "application/json": {}, "application/xml": {}}}}}})
        candidate = _spec({"/a": {"post": {"requestBody": {"content": {"application/json": {}}}}}})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.media_type),
                         ("media_type_removed", True, "application/xml"))


class TestParameters(unittest.TestCase):
    @staticmethod
    def _get(*parameters):
        return _spec({"/a": {"get": {"parameters": list(parameters)}}})

    def test_new_required_parameter_is_breaking(self) -> None:
        change = _only(_report(self._get(), self._get({"name": "k", "in": "query", "required": True})))
        self.assertEqual((change.kind, change.breaking, change.field), ("required_parameter_added", True, "k"))

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        change = _only(_report(self._get(), self._get({"name": "k", "in": "query"})))
        self.assertEqual((change.kind, change.breaking), ("optional_parameter_added", False))

    def test_parameter_becoming_required_is_breaking(self) -> None:
        change = _only(_report(self._get({"name": "k", "in": "query"}),
                               self._get({"name": "k", "in": "query", "required": True})))
        self.assertEqual((change.kind, change.breaking), ("parameter_required", True))

    def test_parameter_becoming_optional_is_non_breaking(self) -> None:
        change = _only(_report(self._get({"name": "k", "in": "query", "required": True}),
                               self._get({"name": "k", "in": "query"})))
        self.assertEqual((change.kind, change.breaking), ("parameter_optional", False))

    def test_removed_parameter_is_non_breaking(self) -> None:
        change = _only(_report(self._get({"name": "k", "in": "query"}), self._get()))
        self.assertEqual((change.kind, change.breaking), ("parameter_removed", False))

    def test_enum_added_to_parameter_without_enum_is_breaking(self) -> None:
        base = self._get({"name": "k", "in": "query", "schema": {"type": "string"}})
        candidate = self._get({"name": "k", "in": "query", "schema": {"type": "string", "enum": ["a"]}})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.location), ("enum_narrowed", True, "query"))

    def test_parameter_type_changed_is_breaking(self) -> None:
        base = self._get({"name": "k", "in": "query", "schema": {"type": "integer"}})
        candidate = self._get({"name": "k", "in": "query", "schema": {"type": "string"}})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("type_changed", True))

    def test_path_level_parameter_is_inherited_by_operations(self) -> None:
        base = _spec({"/a/{id}": {"parameters": [{"name": "id", "in": "path", "required": True}],
                                  "get": {}}})
        candidate = _spec({"/a/{id}": {"parameters": [{"name": "id", "in": "path", "required": True}],
                                       "get": {"parameters": [{"name": "x", "in": "query", "required": True}]}}})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.field), ("required_parameter_added", "x"))

    def test_parameter_ref_is_resolved(self) -> None:
        components = {"parameters": {"Limit": {"name": "limit", "in": "query"}}}
        base = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}]}}}, components)
        candidate = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}]}}},
                          copy.deepcopy(components))
        candidate["components"]["parameters"]["Limit"] = {"name": "limit", "in": "query", "required": True}
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.field), ("parameter_required", "limit"))


class TestRequestBody(unittest.TestCase):
    def test_request_body_became_required_is_breaking(self) -> None:
        base = _spec({"/items": _post({"type": "object"}, required=False)})
        candidate = _spec({"/items": _post({"type": "object"}, required=True)})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_required", True))

    def test_request_body_became_optional_is_non_breaking(self) -> None:
        base = _spec({"/items": _post({"type": "object"}, required=True)})
        candidate = _spec({"/items": _post({"type": "object"}, required=False)})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_optional", False))

    def test_new_required_request_body_is_breaking(self) -> None:
        base = _spec({"/items": {"post": {"responses": {}}}})
        candidate = _spec({"/items": {"post": {"requestBody": _body({}, required=True), "responses": {}}}})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_body_required", True))

    def test_optional_request_field_added_is_non_breaking(self) -> None:
        base = _spec({"/items": _post({"type": "object", "properties": {"a": {"type": "string"}}})})
        candidate = _spec({"/items": _post({"type": "object", "properties": {
            "a": {"type": "string"}, "b": {"type": "integer"}}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("request_field_added", False, "b"))

    def test_new_required_request_field_is_breaking(self) -> None:
        base = _spec({"/items": _post({"type": "object", "properties": {"a": {"type": "string"}}})})
        candidate = _spec({"/items": _post({"type": "object", "properties": {
            "a": {"type": "string"}, "b": {"type": "integer"}}, "required": ["b"]})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("request_field_required", True, "b"))

    def test_existing_request_field_made_required_is_breaking(self) -> None:
        base = _spec({"/items": _post({"type": "object", "properties": {"a": {"type": "string"}}})})
        candidate = _spec({"/items": _post({"type": "object", "properties": {"a": {"type": "string"}},
                                            "required": ["a"]})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("request_field_required", True, "a"))

    def test_request_field_became_optional_is_non_breaking(self) -> None:
        base = _spec({"/items": _post({"type": "object", "properties": {"a": {"type": "string"}},
                                       "required": ["a"]})})
        candidate = _spec({"/items": _post({"type": "object", "properties": {"a": {"type": "string"}}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("request_field_optional", False, "a"))

    def test_removed_request_field_is_non_breaking(self) -> None:
        base = _spec({"/items": _post({"type": "object", "properties": {"a": {"type": "string"}}})})
        candidate = _spec({"/items": _post({"type": "object", "properties": {}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("request_field_removed", False))

    def test_request_field_type_changed_is_breaking(self) -> None:
        base = _spec({"/items": _post({"type": "object", "properties": {"a": {"type": "string"}}})})
        candidate = _spec({"/items": _post({"type": "object", "properties": {"a": {"type": "integer"}}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("type_changed", True, "a"))

    def test_request_enum_gained_value_is_non_breaking(self) -> None:
        base = _spec({"/items": _post({"type": "object", "properties": {"c": {"enum": ["a"]}}})})
        candidate = _spec({"/items": _post({"type": "object", "properties": {"c": {"enum": ["a", "b"]}}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("enum_widened", False, "c"))

    def test_request_enum_removed_altogether_is_non_breaking(self) -> None:
        base = _spec({"/items": _post({"type": "object", "properties": {"c": {"enum": ["a"]}}})})
        candidate = _spec({"/items": _post({"type": "object", "properties": {"c": {"type": "string"}}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("enum_widened", False, "c"))

    def test_request_enum_value_removed_is_breaking(self) -> None:
        base = _spec({"/items": _post({"type": "object", "properties": {"c": {"enum": ["a", "b"]}}})})
        candidate = _spec({"/items": _post({"type": "object", "properties": {"c": {"enum": ["a"]}}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("enum_narrowed", True, "c"))

    def test_enum_added_to_request_field_without_enum_is_breaking(self) -> None:
        base = _spec({"/items": _post({"type": "object", "properties": {"c": {"type": "string"}}})})
        candidate = _spec({"/items": _post({"type": "object", "properties": {"c": {"type": "string", "enum": ["a"]}}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("enum_narrowed", True, "c"))


class TestResponses(unittest.TestCase):
    def test_response_enum_narrowed_is_breaking(self) -> None:
        base = _spec({"/items": _post({}, response_schema={"properties": {"s": {"enum": ["a", "b"]}}})})
        candidate = _spec({"/items": _post({}, response_schema={"properties": {"s": {"enum": ["a"]}}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("enum_narrowed", True, "s"))

    def test_response_enum_widened_is_non_breaking(self) -> None:
        base = _spec({"/items": _post({}, response_schema={"properties": {"s": {"enum": ["a"]}}})})
        candidate = _spec({"/items": _post({}, response_schema={"properties": {"s": {"enum": ["a", "b"]}}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking), ("enum_widened", False))

    def test_response_type_changed_is_breaking(self) -> None:
        base = _spec({"/items": _post({}, response_schema={"properties": {"n": {"type": "integer"}}})})
        candidate = _spec({"/items": _post({}, response_schema={"properties": {"n": {"type": "string"}}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("type_changed", True, "n"))


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_required_is_breaking(self) -> None:
        def schema(required):
            user = {"type": "object", "properties": {"email": {"type": "string"}}}
            if required:
                user["required"] = ["email"]
            return {"type": "object", "properties": {"user": user}}

        base = _spec({"/items": _post(schema(False))})
        candidate = _spec({"/items": _post(schema(True))})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("request_field_required", True, "user.email"))

    def test_nested_array_item_field_removed_from_response_is_breaking(self) -> None:
        def schema(item_props):
            return {"type": "array", "items": {"type": "object", "properties": item_props}}

        base = _spec({"/items": _post({}, response_schema=schema({"id": {"type": "string"}, "tag": {"type": "string"}}))})
        candidate = _spec({"/items": _post({}, response_schema=schema({"id": {"type": "string"}}))})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("response_property_removed", True, "[].tag"))

    def test_nested_optional_addition_is_non_breaking(self) -> None:
        base = _spec({"/items": _post({"type": "object", "properties": {"user": {"type": "object", "properties": {}}}})})
        candidate = _spec({"/items": _post({"type": "object", "properties": {"user": {"type": "object", "properties": {
            "nick": {"type": "string"}}}}})})
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.breaking, change.field), ("request_field_added", False, "user.nick"))

    def test_recursive_schema_terminates(self) -> None:
        components = {"schemas": {"Node": {"type": "object", "properties": {
            "child": {"$ref": "#/components/schemas/Node"}, "v": {"type": "string"}}}}}
        base = _spec({"/n": _post({"$ref": "#/components/schemas/Node"})}, components)
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["v"] = {"type": "integer"}
        change = _only(_report(base, candidate))
        self.assertEqual((change.kind, change.field), ("type_changed", "v"))


class TestReport(unittest.TestCase):
    def test_additive_changes_are_not_a_breaking_gate(self) -> None:
        base = _spec({"/a": {"get": {}}})
        candidate = _spec({"/a": {"get": {}, "post": {}}, "/b": {"get": {}}})
        report = _report(base, candidate)
        self.assertEqual(len(report.changes), 2)
        self.assertFalse(report.has_breaking_changes)

    def test_breaking_change_sets_gate(self) -> None:
        report = _report(_spec({"/a": {"get": {}}}), _spec({}))
        self.assertIs(report.has_breaking_changes, True)

    def test_changes_are_sorted_and_independent_of_input_order(self) -> None:
        paths = {f"/p{i}": {"get": {}, "delete": {}, "put": {}} for i in range(5)}
        base = _spec(paths)
        candidate = _spec({})
        items = list(base["paths"].items())
        shuffled = dict(random.Random(7).sample(items, len(items)))
        first = _report(base, candidate)
        second = _report(_spec(shuffled), candidate)
        self.assertEqual(first.changes, second.changes)
        keys = [(c.path, c.method) for c in first.changes]
        self.assertEqual(keys, sorted(keys))

    def test_malformed_documents_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], {})
        with self.assertRaises(ValueError):
            compare_openapi("{not json", {})
        with self.assertRaises(ValueError):
            compare_openapi(_spec({"/a": {"get": {"parameters": "x"}}}), _spec({"/a": {"get": {}}}))
        with self.assertRaises(ValueError):
            compare_openapi(_spec({"/a": {"get": {"parameters": [{"$ref": "http://x/y"}]}}}),
                            _spec({"/a": {"get": {}}}))
