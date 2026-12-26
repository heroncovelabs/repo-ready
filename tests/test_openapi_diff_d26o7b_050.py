import copy
import unittest

from repo_ready.openapi_diff_d26o7b_050 import (
    BREAKING,
    NON_BREAKING,
    compare_openapi,
)


def _doc(paths, **components):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components:
        doc["components"] = components
    return doc


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _ok(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


def _kinds(report, severity=None):
    return sorted(
        c.kind for c in report.changes if severity is None or c.severity == severity
    )


def _one(report):
    assert len(report.changes) == 1, report.changes
    return report.changes[0]


def _base_with_post(schema):
    return _doc({"/items": {"post": {
        "requestBody": _json_body(schema),
        "responses": _ok({"type": "object"}),
    }}})


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/a": {"get": {}}, "/b": {"get": {}}})
        cand = _doc({"/a": {"get": {}}})
        report = compare_openapi(base, cand)
        change = _one(report)
        self.assertEqual((change.path, change.kind, change.severity), ("/b", "path_removed", BREAKING))
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = _doc({"/a": {"get": {}, "delete": {}}})
        cand = _doc({"/a": {"get": {}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.method, change.kind, change.severity), ("delete", "operation_removed", BREAKING))

    def test_removed_status_code_is_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "nf"}}}}})
        cand = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("response_removed", BREAKING))

    def test_removed_response_media_type_is_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {}}, "application/xml": {"schema": {}}}}}}}})
        cand = _doc({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {}}}}}}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("media_type_removed", BREAKING))

    def test_removed_response_property_is_breaking(self):
        base = _base_with_post({"type": "object"})
        base["paths"]["/items"]["post"]["responses"] = _ok(
            {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})
        cand = copy.deepcopy(base)
        cand["paths"]["/items"]["post"]["responses"] = _ok(
            {"type": "object", "properties": {"id": {"type": "string"}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.location),
                         ("property_removed", BREAKING, "responses[200][application/json].name"))

    def test_removed_request_media_type_is_breaking(self):
        base = _doc({"/a": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {}}, "text/plain": {"schema": {"type": "string"}}}}}}})
        cand = _doc({"/a": {"post": {"requestBody": {"content": {
            "application/json": {"schema": {}}}}}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("media_type_removed", BREAKING))


class TestNewlyRequired(unittest.TestCase):
    def _params(self, *params):
        return _doc({"/users": {"get": {"parameters": list(params)}}})

    def test_new_required_query_parameter_is_breaking(self):
        base = self._params()
        cand = self._params({"name": "tenant", "in": "query", "required": True})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.location),
                         ("parameter_added", BREAKING, "parameter query:tenant"))

    def test_optional_parameter_turned_required_is_breaking(self):
        base = self._params({"name": "limit", "in": "query"})
        cand = self._params({"name": "limit", "in": "query", "required": True})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_became_required", BREAKING))

    def test_new_optional_parameter_is_non_breaking(self):
        base = self._params()
        cand = self._params({"name": "limit", "in": "query"})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), ["parameter_added"])
        self.assertFalse(report.has_breaking_changes)

    def test_required_parameter_turned_optional_is_non_breaking(self):
        base = self._params({"name": "limit", "in": "query", "required": True})
        cand = self._params({"name": "limit", "in": "query"})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_became_optional", NON_BREAKING))

    def test_removed_parameter_is_non_breaking(self):
        base = self._params({"name": "limit", "in": "query"})
        cand = self._params()
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_removed", NON_BREAKING))

    def test_path_level_parameter_is_always_required(self):
        base = _doc({"/u/{id}": {"get": {}}})
        cand = _doc({"/u/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": {}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("parameter_added", BREAKING))

    def test_operation_parameter_overrides_path_level(self):
        base = _doc({"/u": {"parameters": [{"name": "q", "in": "query"}],
                            "get": {"parameters": [{"name": "q", "in": "query", "required": True}]}}})
        cand = _doc({"/u": {"parameters": [{"name": "q", "in": "query", "required": True}],
                            "get": {"parameters": [{"name": "q", "in": "query", "required": True}]}}})
        # Only the path-level declaration changed, and the operation still overrides it.
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_request_body_added_required_is_breaking(self):
        base = _doc({"/a": {"put": {}}})
        cand = _doc({"/a": {"put": {"requestBody": _json_body({"type": "object"}, required=True)}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("request_body_added", BREAKING))

    def test_request_body_became_required_is_breaking(self):
        base = _doc({"/a": {"put": {"requestBody": _json_body({"type": "object"})}}})
        cand = _doc({"/a": {"put": {"requestBody": _json_body({"type": "object"}, required=True)}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("request_body_became_required", BREAKING))

    def test_request_body_became_optional_is_non_breaking(self):
        base = _doc({"/a": {"put": {"requestBody": _json_body({"type": "object"}, required=True)}}})
        cand = _doc({"/a": {"put": {"requestBody": _json_body({"type": "object"})}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("request_body_became_optional", NON_BREAKING))

    def test_request_body_removed_is_non_breaking(self):
        base = _doc({"/a": {"put": {"requestBody": _json_body({"type": "object"})}}})
        cand = _doc({"/a": {"put": {}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("request_body_removed", NON_BREAKING))

    def test_optional_request_body_added_is_non_breaking(self):
        base = _doc({"/a": {"put": {}}})
        cand = _doc({"/a": {"put": {"requestBody": _json_body({"type": "object"})}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("request_body_added", NON_BREAKING))


class TestRequestSchemaFields(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self):
        base = _base_with_post({"type": "object", "properties": {"a": {"type": "string"}}})
        cand = _base_with_post({"type": "object", "properties": {
            "a": {"type": "string"}, "b": {"type": "string"}}, "required": ["b"]})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.location),
                         ("property_added", BREAKING, "requestBody[application/json].b"))

    def test_optional_request_field_added_is_non_breaking(self):
        base = _base_with_post({"type": "object", "properties": {"a": {"type": "string"}}})
        cand = _base_with_post({"type": "object", "properties": {
            "a": {"type": "string"}, "b": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), ["property_added"])
        self.assertFalse(report.has_breaking_changes)

    def test_request_field_became_required_is_breaking(self):
        base = _base_with_post({"type": "object", "properties": {"a": {"type": "string"}}})
        cand = _base_with_post({"type": "object", "properties": {"a": {"type": "string"}},
                                "required": ["a"]})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_became_required", BREAKING))

    def test_request_field_became_optional_is_non_breaking(self):
        base = _base_with_post({"type": "object", "properties": {"a": {"type": "string"}},
                                "required": ["a"]})
        cand = _base_with_post({"type": "object", "properties": {"a": {"type": "string"}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_became_optional", NON_BREAKING))

    def test_removed_request_field_is_non_breaking(self):
        base = _base_with_post({"type": "object", "properties": {
            "a": {"type": "string"}, "b": {"type": "string"}}})
        cand = _base_with_post({"type": "object", "properties": {"a": {"type": "string"}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_removed", NON_BREAKING))

    def test_request_field_type_change_is_breaking(self):
        base = _base_with_post({"type": "object", "properties": {"n": {"type": "integer"}}})
        cand = _base_with_post({"type": "object", "properties": {"n": {"type": "string"}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("type_changed", BREAKING))


class TestEnums(unittest.TestCase):
    def _query_enum(self, enum):
        param = {"name": "sort", "in": "query"}
        if enum is not None:
            param["schema"] = {"type": "string", "enum": enum}
        else:
            param["schema"] = {"type": "string"}
        return _doc({"/x": {"get": {"parameters": [param]}}})

    def test_request_enum_narrowed_is_breaking(self):
        change = _one(compare_openapi(self._query_enum(["asc", "desc"]), self._query_enum(["asc"])))
        self.assertEqual((change.kind, change.severity), ("enum_narrowed", BREAKING))

    def test_request_enum_gained_value_is_non_breaking(self):
        change = _one(compare_openapi(self._query_enum(["asc"]), self._query_enum(["asc", "desc"])))
        self.assertEqual((change.kind, change.severity), ("enum_widened", NON_BREAKING))

    def test_request_enum_removed_altogether_is_non_breaking(self):
        change = _one(compare_openapi(self._query_enum(["asc"]), self._query_enum(None)))
        self.assertEqual((change.kind, change.severity), ("enum_widened", NON_BREAKING))

    def test_enum_added_to_parameter_without_enum_is_breaking(self):
        change = _one(compare_openapi(self._query_enum(None), self._query_enum(["asc"])))
        self.assertEqual((change.kind, change.severity), ("enum_narrowed", BREAKING))

    def test_enum_added_to_request_field_without_enum_is_breaking(self):
        base = _base_with_post({"type": "object", "properties": {"s": {"type": "string"}}})
        cand = _base_with_post({"type": "object", "properties": {
            "s": {"type": "string", "enum": ["a"]}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.location),
                         ("enum_narrowed", BREAKING, "requestBody[application/json].s"))

    def test_response_enum_narrowed_is_breaking(self):
        base = _doc({"/x": {"get": {"responses": _ok({"type": "string", "enum": ["a", "b"]})}}})
        cand = _doc({"/x": {"get": {"responses": _ok({"type": "string", "enum": ["a"]})}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("enum_narrowed", BREAKING))

    def test_response_enum_added_where_none_is_breaking(self):
        base = _doc({"/x": {"get": {"responses": _ok({"type": "string"})}}})
        cand = _doc({"/x": {"get": {"responses": _ok({"type": "string", "enum": ["a"]})}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("enum_narrowed", BREAKING))

    def test_response_enum_widened_is_non_breaking(self):
        base = _doc({"/x": {"get": {"responses": _ok({"type": "string", "enum": ["a"]})}}})
        cand = _doc({"/x": {"get": {"responses": _ok({"type": "string", "enum": ["a", "b"]})}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("enum_widened", NON_BREAKING))

    def test_response_enum_removed_is_non_breaking(self):
        base = _doc({"/x": {"get": {"responses": _ok({"type": "string", "enum": ["a"]})}}})
        cand = _doc({"/x": {"get": {"responses": _ok({"type": "string"})}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("enum_widened", NON_BREAKING))


class TestResponses(unittest.TestCase):
    def test_added_path_is_non_breaking(self):
        base = _doc({"/a": {"get": {}}})
        cand = _doc({"/a": {"get": {}}, "/b": {"get": {}}})
        report = compare_openapi(base, cand)
        change = _one(report)
        self.assertEqual((change.path, change.kind, change.severity), ("/b", "path_added", NON_BREAKING))
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        base = _doc({"/a": {"get": {}}})
        cand = _doc({"/a": {"get": {}, "post": {}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.method, change.kind, change.severity),
                         ("post", "operation_added", NON_BREAKING))

    def test_added_status_code_is_non_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"},
                                                  "404": {"description": "nf"}}}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("response_added", NON_BREAKING))

    def test_added_response_property_is_non_breaking(self):
        base = _doc({"/a": {"get": {"responses": _ok({"type": "object", "properties": {
            "id": {"type": "string"}}})}}})
        cand = _doc({"/a": {"get": {"responses": _ok({"type": "object", "properties": {
            "id": {"type": "string"}, "extra": {"type": "string"}}})}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_added", NON_BREAKING))

    def test_response_property_became_optional_is_breaking(self):
        base = _doc({"/a": {"get": {"responses": _ok({"type": "object", "properties": {
            "id": {"type": "string"}}, "required": ["id"]})}}})
        cand = _doc({"/a": {"get": {"responses": _ok({"type": "object", "properties": {
            "id": {"type": "string"}}})}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_became_optional", BREAKING))

    def test_response_property_became_required_is_non_breaking(self):
        base = _doc({"/a": {"get": {"responses": _ok({"type": "object", "properties": {
            "id": {"type": "string"}}})}}})
        cand = _doc({"/a": {"get": {"responses": _ok({"type": "object", "properties": {
            "id": {"type": "string"}}, "required": ["id"]})}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("property_became_required", NON_BREAKING))

    def test_added_response_media_type_is_non_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        cand = _doc({"/a": {"get": {"responses": {"200": {"description": "ok", "content": {
            "application/json": {"schema": {}}}}}}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity), ("media_type_added", NON_BREAKING))


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_removed_from_response_is_breaking(self):
        def schema(inner):
            return {"type": "object", "properties": {"user": {"type": "object", "properties": inner}}}
        base = _doc({"/a": {"get": {"responses": _ok(schema({"id": {"type": "string"},
                                                              "email": {"type": "string"}}))}}})
        cand = _doc({"/a": {"get": {"responses": _ok(schema({"id": {"type": "string"}}))}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.location),
                         ("property_removed", BREAKING, "responses[200][application/json].user.email"))

    def test_nested_request_field_type_change_is_breaking(self):
        base = _base_with_post({"type": "object", "properties": {"addr": {
            "type": "object", "properties": {"zip": {"type": "string"}}}}})
        cand = _base_with_post({"type": "object", "properties": {"addr": {
            "type": "object", "properties": {"zip": {"type": "integer"}}}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.location),
                         ("type_changed", BREAKING, "requestBody[application/json].addr.zip"))

    def test_nested_required_field_added_is_breaking(self):
        base = _base_with_post({"type": "object", "properties": {"addr": {
            "type": "object", "properties": {"zip": {"type": "string"}}}}})
        cand = _base_with_post({"type": "object", "properties": {"addr": {
            "type": "object", "properties": {"zip": {"type": "string"}, "city": {"type": "string"}},
            "required": ["city"]}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.location),
                         ("property_added", BREAKING, "requestBody[application/json].addr.city"))

    def test_array_items_are_compared(self):
        base = _base_with_post({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["a", "b"]}}}})
        cand = _base_with_post({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["a"]}}}})
        change = _one(compare_openapi(base, cand))
        self.assertEqual((change.kind, change.severity, change.location),
                         ("enum_narrowed", BREAKING, "requestBody[application/json].tags[]"))

    def test_refs_are_resolved_in_nested_schemas(self):
        def doc(required):
            node = {"type": "object", "properties": {"id": {"type": "string"}}}
            if required:
                node["required"] = ["id"]
            return _doc({"/a": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Item"})}}},
                        schemas={"Item": node})
        change = _one(compare_openapi(doc(False), doc(True)))
        self.assertEqual((change.kind, change.severity, change.location),
                         ("property_became_required", BREAKING, "requestBody[application/json].id"))

    def test_recursive_schema_terminates(self):
        def doc(extra):
            node = {"type": "object", "properties": {"name": {"type": "string"},
                                                     "children": {"type": "array",
                                                                  "items": {"$ref": "#/components/schemas/Node"}}}}
            if extra:
                node["properties"]["name"]["enum"] = ["a"]
            return _doc({"/t": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Node"}),
                                         "responses": _ok({"type": "object"})}}},
                        schemas={"Node": node})
        change = _one(compare_openapi(doc(False), doc(True)))
        self.assertEqual((change.kind, change.severity), ("enum_narrowed", BREAKING))

    def test_unresolvable_ref_raises(self):
        base = _doc({"/a": {"get": {"responses": _ok({"$ref": "#/components/schemas/Missing"})}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)


class TestReportContract(unittest.TestCase):
    def setUp(self):
        self.base = _doc({
            "/users": {"get": {"parameters": [{"name": "limit", "in": "query"}],
                               "responses": _ok({"type": "array"})},
                       "delete": {}},
            "/old": {"get": {}},
        })
        self.cand = _doc({
            "/users": {"get": {"parameters": [{"name": "limit", "in": "query", "required": True},
                                              {"name": "sort", "in": "query"}],
                               "responses": _ok({"type": "array"})},
                       "post": {}},
            "/new": {"get": {}},
        })

    def test_changes_are_sorted_and_deterministic(self):
        first = compare_openapi(self.base, self.cand)
        second = compare_openapi(copy.deepcopy(self.base), copy.deepcopy(self.cand))
        self.assertEqual(first.changes, second.changes)
        keys = [c.sort_key() for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual([c.path for c in first.changes], ["/new", "/old", "/users", "/users", "/users", "/users"])

    def test_key_order_does_not_change_result(self):
        reordered = dict(reversed(list(self.cand["paths"].items())))
        cand = dict(self.cand, paths=reordered)
        self.assertEqual(compare_openapi(self.base, self.cand).changes,
                         compare_openapi(self.base, cand).changes)

    def test_gate_is_true_when_any_breaking_change(self):
        report = compare_openapi(self.base, self.cand)
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual({c.kind for c in report.breaking_changes},
                         {"path_removed", "parameter_became_required", "operation_removed"})

    def test_gate_is_false_for_additive_changes_only(self):
        report = compare_openapi(self.base, copy.deepcopy(self.base) | {"paths": {
            **self.base["paths"], "/extra": {"get": {}}}})
        self.assertIs(report.has_breaking_changes, False)
        self.assertEqual(_kinds(report), ["path_added"])

    def test_identical_documents_have_no_changes(self):
        report = compare_openapi(self.base, copy.deepcopy(self.base))
        self.assertEqual(report.changes, ())
        self.assertIs(report.has_breaking_changes, False)

    def test_non_mapping_document_is_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi([], self.base)
        with self.assertRaises(TypeError):
            compare_openapi(self.base, "spec")


if __name__ == "__main__":
    unittest.main()
