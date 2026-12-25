"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the base and
candidate documents and returns a :class:`DiffResult` holding one
:class:`Change` per difference:

* paths and HTTP methods: removed is breaking, added is non-breaking;
* parameters (keyed by ``in`` and ``name``, path-level merged with
  operation-level): a new required parameter or one that became required is
  breaking, a new optional parameter is non-breaking;
* request schemas (JSON request bodies and parameter schemas, recursing into
  ``properties`` and ``items``): a new required property or one that became
  required is breaking, a new optional property is non-breaking, removed
  ``enum`` values are breaking and added ones non-breaking;
* response status codes: removed is breaking, added is non-breaking;
* response schemas (recursing the same way): a removed property is breaking,
  an added one non-breaking.

Local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved
against the document they appear in; recursive schemas are walked once.

Changes are sorted by path, method, location, then kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["BREAKING", "NON_BREAKING", "Change", "DiffResult", "diff_openapi"]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

_HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the changed element inside the operation,
    for example ``requestBody.application/json.address.zip`` (``[]`` marks
    array items) or ``parameters.query.limit``; it is ``""`` for path and
    operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str


@dataclass(frozen=True)
class DiffResult:
    """Sorted changes plus the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.severity == BREAKING for change in self.changes)


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare ``base`` with ``candidate`` and return the classified changes."""
    differ = _Differ(base, candidate)
    differ.compare()
    return DiffResult(tuple(sorted(differ.changes)))


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _list(value: object) -> list:
    return value if isinstance(value, list) else []


def _ref(node: object) -> str | None:
    if isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        return node["$ref"]
    return None


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers until a non-reference node is reached."""
    seen: set[str] = set()
    while (ref := _ref(node)) is not None and ref.startswith("#/") and ref not in seen:
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
    return node


def _parameter_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def _add(
        self, path: str, method: str, location: str, kind: str, severity: str, message: str
    ) -> None:
        self.changes.append(Change(path, method, location, kind, severity, message))

    def compare(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in base_paths.keys() - candidate_paths.keys():
            self._add(path, "", "", "path_removed", BREAKING, f"path {path} was removed")
        for path in candidate_paths.keys() - base_paths.keys():
            self._add(path, "", "", "path_added", NON_BREAKING, f"path {path} was added")
        for path in base_paths.keys() & candidate_paths.keys():
            self._compare_path(
                path,
                _mapping(_resolve(self.base, base_paths[path])),
                _mapping(_resolve(self.candidate, candidate_paths[path])),
            )

    def _compare_path(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in _HTTP_METHODS:
            in_base = isinstance(base_item.get(method), Mapping)
            in_candidate = isinstance(candidate_item.get(method), Mapping)
            label = f"{method.upper()} {path}"
            if in_base and not in_candidate:
                self._add(path, method, "", "operation_removed", BREAKING, f"{label} was removed")
            elif in_candidate and not in_base:
                self._add(path, method, "", "operation_added", NON_BREAKING, f"{label} was added")
            elif in_base and in_candidate:
                self._compare_parameters(path, method, base_item, candidate_item)
                self._compare_request_body(
                    path, method, base_item[method], candidate_item[method]
                )
                self._compare_responses(path, method, base_item[method], candidate_item[method])

    def _parameters(self, document: Mapping, item: Mapping, method: str) -> dict:
        parameters = {}
        raw = [*_list(item.get("parameters")), *_list(item[method].get("parameters"))]
        for node in raw:
            parameter = _resolve(document, node)
            if isinstance(parameter, Mapping) and "name" in parameter and "in" in parameter:
                parameters[(str(parameter["in"]), str(parameter["name"]))] = parameter
        return parameters

    def _compare_parameters(
        self, path: str, method: str, base_item: Mapping, candidate_item: Mapping
    ) -> None:
        base_params = self._parameters(self.base, base_item, method)
        candidate_params = self._parameters(self.candidate, candidate_item, method)
        for key, parameter in candidate_params.items():
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            required = _parameter_required(parameter)
            if key not in base_params:
                if required:
                    self._add(
                        path, method, location, "required_parameter_added", BREAKING,
                        f"required {label} was added",
                    )
                else:
                    self._add(
                        path, method, location, "optional_parameter_added", NON_BREAKING,
                        f"optional {label} was added",
                    )
                continue
            if required and not _parameter_required(base_params[key]):
                self._add(
                    path, method, location, "parameter_became_required", BREAKING,
                    f"{label} became required",
                )
            self._compare_schema(
                path, method, location,
                base_params[key].get("schema"), parameter.get("schema"),
                request=True, seen=frozenset(),
            )

    def _compare_content(
        self, path: str, method: str, prefix: str, base: object, candidate: object,
        request: bool,
    ) -> None:
        base_content = _mapping(_mapping(base).get("content"))
        candidate_content = _mapping(_mapping(candidate).get("content"))
        for media in sorted(base_content.keys() & candidate_content.keys()):
            self._compare_schema(
                path, method, f"{prefix}.{media}",
                _mapping(base_content[media]).get("schema"),
                _mapping(candidate_content[media]).get("schema"),
                request=request, seen=frozenset(),
            )

    def _compare_request_body(
        self, path: str, method: str, base_op: Mapping, candidate_op: Mapping
    ) -> None:
        self._compare_content(
            path, method, "requestBody",
            _resolve(self.base, base_op.get("requestBody")),
            _resolve(self.candidate, candidate_op.get("requestBody")),
            request=True,
        )

    def _compare_responses(
        self, path: str, method: str, base_op: Mapping, candidate_op: Mapping
    ) -> None:
        base_responses = {str(k): v for k, v in _mapping(base_op.get("responses")).items()}
        candidate_responses = {
            str(k): v for k, v in _mapping(candidate_op.get("responses")).items()
        }
        for code in base_responses.keys() - candidate_responses.keys():
            self._add(
                path, method, f"responses.{code}", "response_removed", BREAKING,
                f"response {code} was removed",
            )
        for code in candidate_responses.keys() - base_responses.keys():
            self._add(
                path, method, f"responses.{code}", "response_added", NON_BREAKING,
                f"response {code} was added",
            )
        for code in base_responses.keys() & candidate_responses.keys():
            self._compare_content(
                path, method, f"responses.{code}",
                _resolve(self.base, base_responses[code]),
                _resolve(self.candidate, candidate_responses[code]),
                request=False,
            )

    def _compare_schema(
        self, path: str, method: str, location: str, base_node: object,
        candidate_node: object, request: bool, seen: frozenset,
    ) -> None:
        refs = (_ref(base_node), _ref(candidate_node))
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        base = _resolve(self.base, base_node)
        candidate = _resolve(self.candidate, candidate_node)
        if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
            return

        if request:
            self._compare_enum(path, method, location, base, candidate)

        base_props = _mapping(base.get("properties"))
        candidate_props = _mapping(candidate.get("properties"))
        base_required = set(_list(base.get("required")))
        candidate_required = set(_list(candidate.get("required")))
        side = "request" if request else "response"
        for name in base_props.keys() | candidate_props.keys():
            field = f"{location}.{name}"
            if name not in candidate_props:
                if not request:
                    self._add(
                        path, method, field, "response_property_removed", BREAKING,
                        f"response property {field} was removed",
                    )
            elif name not in base_props:
                if request and name in candidate_required:
                    self._add(
                        path, method, field, "request_required_property_added", BREAKING,
                        f"required request property {field} was added",
                    )
                else:
                    self._add(
                        path, method, field, f"{side}_property_added", NON_BREAKING,
                        f"{side} property {field} was added",
                    )
            else:
                if request and name in candidate_required and name not in base_required:
                    self._add(
                        path, method, field, "request_property_became_required", BREAKING,
                        f"request property {field} became required",
                    )
                self._compare_schema(
                    path, method, field, base_props[name], candidate_props[name],
                    request=request, seen=seen,
                )

        if "items" in base and "items" in candidate:
            self._compare_schema(
                path, method, f"{location}[]", base["items"], candidate["items"],
                request=request, seen=seen,
            )

    def _compare_enum(
        self, path: str, method: str, location: str, base: Mapping, candidate: Mapping
    ) -> None:
        base_enum = base.get("enum")
        candidate_enum = candidate.get("enum")
        if not isinstance(base_enum, list) or not isinstance(candidate_enum, list):
            return
        removed = [value for value in base_enum if value not in candidate_enum]
        added = [value for value in candidate_enum if value not in base_enum]
        if removed:
            self._add(
                path, method, location, "enum_narrowed", BREAKING,
                f"enum at {location} no longer accepts {removed!r}",
            )
        if added:
            self._add(
                path, method, location, "enum_widened", NON_BREAKING,
                f"enum at {location} now also accepts {added!r}",
            )
