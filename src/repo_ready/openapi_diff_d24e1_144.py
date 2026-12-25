"""Compare two OpenAPI 3.x documents and classify changes as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
document (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`ChangeRecord` per change plus a ``has_breaking_changes``
verdict suitable for a CI gate.

The supported subset covers:

* ``paths`` and their HTTP operations (``get``, ``post``, ...);
* operation and path-level ``parameters``, keyed by ``in`` and ``name``;
* ``requestBody`` content schemas;
* ``responses`` status codes and their content schemas.

Schemas are compared recursively through ``properties`` and ``items``, and
local ``$ref`` pointers (``#/components/...``) are followed.  A change is
*breaking* when a client written against the base document may stop working
against the candidate:

* removed paths, operations, parameters, media types and response codes;
* newly required parameters, request bodies and request fields;
* narrowed enums and changed schema types;
* removed response properties, or response properties that became optional.

Additions of optional parameters, optional request fields, response
properties, operations, paths and status codes are non-breaking.

Records are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item, in reporting order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_Operation = tuple[str, str]


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One change between the base and candidate documents.

    ``method`` is the upper-case HTTP method, empty for path-level changes.
    ``location`` names the part of the operation that changed, such as
    ``parameter query:limit`` or ``requestBody[application/json].address.zip``;
    it is empty for whole-path and whole-operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted changes found by :func:`diff_openapi` and the gate verdict."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _ref(node: object) -> str | None:
    if isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        return node["$ref"]
    return None


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers; return ``{}`` for a missing node."""
    seen: set[str] = set()
    while (ref := _ref(node)) is not None:
        if not ref.startswith("#/") or ref in seen:
            raise ValueError(f"unresolvable $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolvable $ref {ref!r}")
            node = node[token]
    return node if isinstance(node, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(self, op: _Operation, location: str, kind: str, breaking: bool, message: str) -> None:
        path, method = op
        self.changes.append(ChangeRecord(path, method, location, kind, breaking, message))

    def compare_paths(self) -> None:
        base_paths = self.base.get("paths") or {}
        candidate_paths = self.candidate.get("paths") or {}
        for path in sorted(set(base_paths) | set(candidate_paths)):
            op = (path, "")
            if path not in candidate_paths:
                self.add(op, "", "path_removed", True, f"path {path} was removed")
            elif path not in base_paths:
                self.add(op, "", "path_added", False, f"path {path} was added")
            else:
                self.compare_path_item(
                    path,
                    _resolve(self.base, base_paths[path]),
                    _resolve(self.candidate, candidate_paths[path]),
                )

    def compare_path_item(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            base_op, candidate_op = base_item.get(method), candidate_item.get(method)
            if base_op is None and candidate_op is None:
                continue
            op = (path, method.upper())
            label = f"{method.upper()} {path}"
            if candidate_op is None:
                self.add(op, "", "operation_removed", True, f"{label} was removed")
            elif base_op is None:
                self.add(op, "", "operation_added", False, f"{label} was added")
            else:
                self.compare_parameters(
                    op,
                    self.parameters(self.base, base_item, base_op),
                    self.parameters(self.candidate, candidate_item, candidate_op),
                )
                self.compare_request_body(op, base_op, candidate_op)
                self.compare_responses(op, base_op, candidate_op)

    @staticmethod
    def parameters(document: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Merge path-level and operation-level parameters, the latter winning."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in (*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())):
            parameter = _resolve(document, raw)
            merged[(str(parameter.get("in", "")), str(parameter.get("name", "")))] = parameter
        return merged

    def compare_parameters(
        self,
        op: _Operation,
        base_params: dict[tuple[str, str], Mapping],
        candidate_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(base_params) | set(candidate_params)):
            location = f"parameter {key[0]}:{key[1]}"
            base_param, candidate_param = base_params.get(key), candidate_params.get(key)
            if candidate_param is None:
                self.add(op, location, "parameter_removed", True, f"{location} was removed")
            elif base_param is None:
                if candidate_param.get("required"):
                    self.add(op, location, "required_parameter_added", True, f"required {location} was added")
                else:
                    self.add(op, location, "optional_parameter_added", False, f"optional {location} was added")
            else:
                was_required, is_required = bool(base_param.get("required")), bool(candidate_param.get("required"))
                if is_required and not was_required:
                    self.add(op, location, "parameter_became_required", True, f"{location} is now required")
                elif was_required and not is_required:
                    self.add(op, location, "parameter_became_optional", False, f"{location} is no longer required")
                self.compare_schema(op, base_param.get("schema"), candidate_param.get("schema"), location, "request")

    def compare_request_body(self, op: _Operation, base_op: Mapping, candidate_op: Mapping) -> None:
        base_body = _resolve(self.base, base_op.get("requestBody"))
        candidate_body = _resolve(self.candidate, candidate_op.get("requestBody"))
        was_required, is_required = bool(base_body.get("required")), bool(candidate_body.get("required"))
        if is_required and not was_required:
            self.add(op, "requestBody", "request_body_became_required", True, "request body is now required")
        elif was_required and not is_required:
            self.add(op, "requestBody", "request_body_became_optional", False, "request body is no longer required")
        self.compare_content(
            op, base_body.get("content") or {}, candidate_body.get("content") or {}, "requestBody", "request"
        )

    def compare_responses(self, op: _Operation, base_op: Mapping, candidate_op: Mapping) -> None:
        # YAML loaders may produce integer status codes; normalise to strings.
        base_responses = {str(code): value for code, value in (base_op.get("responses") or {}).items()}
        candidate_responses = {str(code): value for code, value in (candidate_op.get("responses") or {}).items()}
        for status in sorted(set(base_responses) | set(candidate_responses)):
            location = f"responses.{status}"
            if status not in candidate_responses:
                self.add(op, location, "response_removed", True, f"response {status} was removed")
            elif status not in base_responses:
                self.add(op, location, "response_added", False, f"response {status} was added")
            else:
                self.compare_content(
                    op,
                    _resolve(self.base, base_responses[status]).get("content") or {},
                    _resolve(self.candidate, candidate_responses[status]).get("content") or {},
                    location,
                    "response",
                )

    def compare_content(
        self, op: _Operation, base_content: Mapping, candidate_content: Mapping, prefix: str, direction: str
    ) -> None:
        for media_type in sorted(set(base_content) | set(candidate_content)):
            location = f"{prefix}[{media_type}]"
            if media_type not in candidate_content:
                self.add(op, location, f"{direction}_media_type_removed", True, f"{location} was removed")
            elif media_type not in base_content:
                self.add(op, location, f"{direction}_media_type_added", False, f"{location} was added")
            else:
                self.compare_schema(
                    op,
                    (base_content[media_type] or {}).get("schema"),
                    (candidate_content[media_type] or {}).get("schema"),
                    location,
                    direction,
                )

    def compare_schema(
        self,
        op: _Operation,
        base_node: object,
        candidate_node: object,
        location: str,
        direction: str,
        active: frozenset[tuple[str | None, str | None]] = frozenset(),
    ) -> None:
        """Compare two schemas; ``direction`` is ``"request"`` or ``"response"``."""
        refs = (_ref(base_node), _ref(candidate_node))
        if refs in active:
            return  # Recursive schema already being compared further up.
        if refs != (None, None):
            active = active | {refs}
        base = _resolve(self.base, base_node)
        candidate = _resolve(self.candidate, candidate_node)
        request = direction == "request"

        base_type, candidate_type = base.get("type"), candidate.get("type")
        if base_type is not None and candidate_type is not None and base_type != candidate_type:
            self.add(
                op, location, f"{direction}_type_changed", True,
                f"{location} type changed from {base_type!r} to {candidate_type!r}",
            )

        self.compare_enum(op, base.get("enum"), candidate.get("enum"), location, direction)

        base_props = base.get("properties") or {}
        candidate_props = candidate.get("properties") or {}
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in sorted(set(base_props) | set(candidate_props)):
            field = f"{location}.{name}"
            if name not in candidate_props:
                self.add(op, field, f"{direction}_property_removed", True, f"{direction} field {field} was removed")
            elif name not in base_props:
                if name in candidate_required:
                    self.add(
                        op, field, f"{direction}_required_property_added", request,
                        f"required {direction} field {field} was added",
                    )
                else:
                    self.add(
                        op, field, f"{direction}_optional_property_added", False,
                        f"optional {direction} field {field} was added",
                    )
            else:
                if name in candidate_required and name not in base_required:
                    self.add(
                        op, field, f"{direction}_property_became_required", request,
                        f"{direction} field {field} is now required",
                    )
                elif name in base_required and name not in candidate_required:
                    self.add(
                        op, field, f"{direction}_property_became_optional", not request,
                        f"{direction} field {field} is no longer required",
                    )
                self.compare_schema(op, base_props[name], candidate_props[name], field, direction, active)

        if "items" in base and "items" in candidate:
            self.compare_schema(op, base["items"], candidate["items"], f"{location}[]", direction, active)

    def compare_enum(
        self, op: _Operation, base_enum: object, candidate_enum: object, location: str, direction: str
    ) -> None:
        if base_enum is None and candidate_enum is None:
            return
        if candidate_enum is None:
            self.add(op, location, f"{direction}_enum_widened", False, f"{location} is no longer restricted to an enum")
            return
        if base_enum is None:
            self.add(op, location, f"{direction}_enum_narrowed", True, f"{location} is now restricted to an enum")
            return
        removed = [value for value in base_enum if value not in candidate_enum]
        added = [value for value in candidate_enum if value not in base_enum]
        if removed:
            self.add(op, location, f"{direction}_enum_narrowed", True, f"{location} enum dropped {removed!r}")
        if added:
            self.add(op, location, f"{direction}_enum_widened", False, f"{location} enum added {added!r}")


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed document, in the same form.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        is breaking.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` cannot be resolved within its document.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    changes = tuple(sorted(differ.changes))
    return OpenApiDiffReport(changes, any(change.breaking for change in changes))
