import unittest

from repo_ready.openapi_diff_d26o7a_002 import Change, DiffReport, compare_specs


def spec(paths: dict) -> dict:
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}


def body(schema: dict, required: bool = False) -> dict:
    return {"required": required, "content": {"application/json": {"schema": schema}}}


def reply(schema: dict) -> dict:
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def kinds(report: DiffReport) -> list[tuple[str, str, bool]]:
    return [(c.kind, c.subject, c.breaking) for c in report.changes]


PETS_GET = {"get": {"responses": {"200": reply({"type": "object"})}}}


class TestPathsAndOperations(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        doc = spec({"/pets": PETS_GET})
        report = compare_specs(doc, doc)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_endpoint_is_breaking(self) -> None:
        base = spec({"/pets": PETS_GET, "/owners": PETS_GET})
        cand = spec({"/pets": PETS_GET})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("path_removed", "path", True)])
        self.assertEqual(report.changes[0].path, "/owners")
        self.assertTrue(report.has_breaking_changes)

    def test_added_endpoint_is_non_breaking(self) -> None:
        base = spec({"/pets": PETS_GET})
        cand = spec({"/pets": PETS_GET, "/owners": PETS_GET})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("path_added", "path", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self) -> None:
        base = spec({"/pets": {**PETS_GET, "delete": {"responses": {"204": {"description": "x"}}}}})
        cand = spec({"/pets": PETS_GET})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("operation_removed", "operation", True)])
        self.assertEqual(report.changes[0].method, "delete")

    def test_added_operation_is_non_breaking(self) -> None:
        base = spec({"/pets": PETS_GET})
        cand = spec({"/pets": {**PETS_GET, "post": {"responses": {"201": {"description": "x"}}}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("operation_added", "operation", False)])
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def with_params(self, params: list) -> dict:
        return spec({"/pets": {"get": {"parameters": params,
                                       "responses": {"200": reply({"type": "object"})}}}})

    def test_new_required_parameter_is_breaking(self) -> None:
        base = self.with_params([])
        cand = self.with_params([{"name": "tenant", "in": "query", "required": True}])
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("parameter_added", "parameter query:tenant", True)])

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        base = self.with_params([])
        cand = self.with_params([{"name": "limit", "in": "query"}])
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("parameter_added", "parameter query:limit", False)])

    def test_parameter_becoming_required_is_breaking(self) -> None:
        base = self.with_params([{"name": "id", "in": "path", "required": False}])
        cand = self.with_params([{"name": "id", "in": "path", "required": True}])
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("parameter_required", "parameter path:id", True)])

    def test_parameter_becoming_optional_is_non_breaking(self) -> None:
        base = self.with_params([{"name": "q", "in": "query", "required": True}])
        cand = self.with_params([{"name": "q", "in": "query", "required": False}])
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("parameter_optional", "parameter query:q", False)])

    def test_removed_required_parameter_is_breaking(self) -> None:
        base = self.with_params([{"name": "q", "in": "query", "required": True}])
        cand = self.with_params([])
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("parameter_removed", "parameter query:q", True)])

    def test_removed_optional_parameter_is_non_breaking(self) -> None:
        base = self.with_params([{"name": "q", "in": "query"}])
        cand = self.with_params([])
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("parameter_removed", "parameter query:q", False)])

    def test_same_name_in_different_location_is_a_different_parameter(self) -> None:
        base = self.with_params([{"name": "id", "in": "query"}])
        cand = self.with_params([{"name": "id", "in": "header"}])
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [
            ("parameter_added", "parameter header:id", False),
            ("parameter_removed", "parameter query:id", False),
        ])


class TestResponses(unittest.TestCase):
    def with_responses(self, responses: dict) -> dict:
        return spec({"/pets": {"get": {"responses": responses}}})

    def test_removed_status_is_breaking(self) -> None:
        base = self.with_responses({"200": reply({"type": "object"}), "404": {"description": "nf"}})
        cand = self.with_responses({"200": reply({"type": "object"})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("response_removed", "response 404", True)])

    def test_added_status_is_non_breaking(self) -> None:
        base = self.with_responses({"200": reply({"type": "object"})})
        cand = self.with_responses({"200": reply({"type": "object"}), "404": {"description": "nf"}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("response_added", "response 404", False)])

    def test_removed_response_property_is_breaking(self) -> None:
        base = self.with_responses({"200": reply({"type": "object", "properties": {
            "id": {"type": "integer"}, "name": {"type": "string"}}})})
        cand = self.with_responses({"200": reply({"type": "object", "properties": {
            "id": {"type": "integer"}}})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("response_property_removed", "response 200.name", True)])

    def test_added_response_property_is_non_breaking(self) -> None:
        base = self.with_responses({"200": reply({"type": "object", "properties": {
            "id": {"type": "integer"}}})})
        cand = self.with_responses({"200": reply({"type": "object", "properties": {
            "id": {"type": "integer"}, "tag": {"type": "string"}}})})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("response_property_added", "response 200.tag", False)])


class TestRequestBodies(unittest.TestCase):
    def with_body(self, schema: dict, required: bool = False) -> dict:
        return spec({"/pets": {"post": {"requestBody": body(schema, required),
                                        "responses": {"201": {"description": "ok"}}}}})

    def test_new_required_field_is_breaking(self) -> None:
        base = self.with_body({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self.with_body({"type": "object",
                               "properties": {"name": {"type": "string"},
                                              "age": {"type": "integer"}},
                               "required": ["age"]})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [
            ("request_field_required_added", "request.age", True),
        ])

    def test_additive_optional_field_is_non_breaking(self) -> None:
        base = self.with_body({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self.with_body({"type": "object",
                               "properties": {"name": {"type": "string"},
                                              "nick": {"type": "string"}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("request_field_added", "request.nick", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        base = self.with_body({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self.with_body({"type": "object", "properties": {"name": {"type": "string"}},
                               "required": ["name"]})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("request_field_required", "request.name", True)])

    def test_removed_request_field_is_non_breaking(self) -> None:
        base = self.with_body({"type": "object", "properties": {
            "name": {"type": "string"}, "nick": {"type": "string"}}})
        cand = self.with_body({"type": "object", "properties": {"name": {"type": "string"}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("request_field_removed", "request.nick", False)])

    def test_new_required_body_is_breaking(self) -> None:
        base = spec({"/pets": {"post": {"responses": {"201": {"description": "ok"}}}}})
        cand = self.with_body({"type": "object"}, required=True)
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("request_body_added", "requestBody", True)])

    def test_removed_body_is_non_breaking(self) -> None:
        base = self.with_body({"type": "object"})
        cand = spec({"/pets": {"post": {"responses": {"201": {"description": "ok"}}}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("request_body_removed", "requestBody", False)])


class TestNestedAndEnums(unittest.TestCase):
    def with_schema(self, schema: dict) -> dict:
        return spec({"/pets": {"post": {"requestBody": body(schema),
                                        "responses": {"201": {"description": "ok"}}}}})

    def test_nested_required_field_is_breaking_with_dotted_subject(self) -> None:
        base = self.with_schema({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"zip": {"type": "string"}}}}})
        cand = self.with_schema({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"zip": {"type": "string"}},
            "required": ["zip"]}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("request_field_required", "request.address.zip", True)])

    def test_nested_added_optional_field_is_non_breaking(self) -> None:
        base = self.with_schema({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"zip": {"type": "string"}}}}})
        cand = self.with_schema({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"zip": {"type": "string"},
                                             "city": {"type": "string"}}}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("request_field_added", "request.address.city", False)])

    def test_array_item_fields_are_compared(self) -> None:
        base = self.with_schema({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "object", "properties": {
                "a": {"type": "string"}}}}}})
        cand = self.with_schema({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "object", "properties": {
                "a": {"type": "string"}}, "required": ["a"]}}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("request_field_required", "request.tags[].a", True)])

    def test_narrowed_enum_is_breaking(self) -> None:
        base = self.with_schema({"type": "object", "properties": {"status": {
            "type": "string", "enum": ["open", "closed", "archived"]}}})
        cand = self.with_schema({"type": "object", "properties": {"status": {
            "type": "string", "enum": ["open", "closed"]}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("enum_narrowed", "request.status", True)])
        self.assertEqual(report.changes[0].detail, "enum values removed: 'archived'")

    def test_widened_enum_is_non_breaking(self) -> None:
        base = self.with_schema({"type": "object", "properties": {"status": {
            "type": "string", "enum": ["open"]}}})
        cand = self.with_schema({"type": "object", "properties": {"status": {
            "type": "string", "enum": ["open", "closed"]}}})
        report = compare_specs(base, cand)
        self.assertEqual(kinds(report), [("enum_widened", "request.status", False)])


class TestReportShape(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        base = spec({"/b": PETS_GET, "/a": PETS_GET})
        cand = spec({"/c": PETS_GET})
        first = compare_specs(base, cand)
        second = compare_specs(base, cand)
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first.changes], ["/a", "/b", "/c"])
        self.assertIsInstance(first.changes, tuple)
        self.assertIsInstance(first.changes[0], Change)

    def test_breaking_changes_property_filters_breaking_only(self) -> None:
        base = spec({"/a": PETS_GET})
        cand = spec({"/b": PETS_GET})
        report = compare_specs(base, cand)
        self.assertEqual([c.kind for c in report.breaking_changes], ["path_removed"])

    def test_non_dict_documents_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_specs(None, spec({}))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compare_specs(spec({}), [])  # type: ignore[arg-type]

    def test_non_openapi3_document_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_specs({"swagger": "2.0", "paths": {}}, spec({}))
        with self.assertRaises(ValueError):
            compare_specs(spec({}), {"openapi": 3, "paths": {}})

    def test_malformed_paths_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_specs(spec([]), spec({}))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compare_specs(spec({"/x": {"get": "bad"}}), spec({"/x": {}}))

    def test_missing_paths_are_treated_as_empty(self) -> None:
        report = compare_specs({"openapi": "3.1.0"}, {"openapi": "3.1.0", "paths": {}})
        self.assertEqual(report.changes, ())


if __name__ == "__main__":
    unittest.main()
