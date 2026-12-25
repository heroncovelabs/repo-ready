"""Compare two OpenAPI 3.x documents and classify their differences.

Pure standard library.  :func:`diff_openapi` walks a subset of the base and
candidate documents -- paths, HTTP methods, parameters, JSON request bodies
and response status codes with their schemas -- and returns a
:class:`DiffResult` holding one :class:`Change` per difference.

Breaking changes:

* a removed path, operation, parameter or response status code;
* a new required parameter, or an optional parameter that became required;
* a request body that became required;
* a new required request field, or an optional one that became required;
* a removed response property;
* a changed schema ``type``;
* a narrowed ``enum`` (a value the base allowed is gone).

Non-breaking changes are the additive counterparts: new paths, operations,
optional parameters, optional request fields, response properties, status
codes and enum values, plus requirements that were relaxed.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers are resolved; recursive schemas are visited once.
Change records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "Change", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is ``None`` for path-level changes.  ``location`` names the
    affected element inside the operation, such as ``query.limit``,
    ``request.address.zip`` or ``response.200.items[].id``; it is empty for
    path and operation changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffResult:
    """All changes between two documents, sorted deterministically."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if not change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when the candidate breaks existing clients."""
        return any(change.breaking for change in self.changes)


def _sort_key(change: Change) -> tuple:
    method_rank = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (change.path, method_rank, change.location, change.kind)


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
            raise TypeError("base and candidate must be OpenAPI documents (mappings)")
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        self.path = ""
        self.method: str | None = None

    def add(self, kind: str, breaking: bool, location: str, message: str) -> None:
        self.changes.append(Change(kind, breaking, self.path, self.method, location, message))

    def run(self) -> DiffResult:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self.path, self.method = path, None
            if path not in new_paths:
                self.add("path_removed", True, "", f"path {path} was removed")
            elif path not in old_paths:
                self.add("path_added", False, "", f"path {path} was added")
            else:
                self.diff_path_item(_mapping(old_paths[path]), _mapping(new_paths[path]))
        return DiffResult(tuple(sorted(self.changes, key=_sort_key)))

    def diff_path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            if method not in old_item and method not in new_item:
                continue
            self.method = method
            route = f"{method.upper()} {self.path}"
            if method not in new_item:
                self.add("operation_removed", True, "", f"operation {route} was removed")
            elif method not in old_item:
                self.add("operation_added", False, "", f"operation {route} was added")
            else:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self.diff_parameters(
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.diff_request_body(
                    _mapping(_resolve(self.base, old_op.get("requestBody"))),
                    _mapping(_resolve(self.candidate, new_op.get("requestBody"))),
                )
                self.diff_responses(
                    _mapping(old_op.get("responses")), _mapping(new_op.get("responses"))
                )

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to the effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else ():
                parameter = _mapping(_resolve(document, entry))
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    result[(location, name)] = parameter
        return result

    def diff_parameters(
        self, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            location, name = key
            where = f"{location}.{name}"
            label = f"{location} parameter {name!r}"
            if key not in new:
                self.add("parameter_removed", True, where, f"{label} was removed")
                continue
            new_required = _parameter_required(new[key])
            if key not in old:
                if new_required:
                    self.add("required_parameter_added", True, where, f"required {label} was added")
                else:
                    self.add("optional_parameter_added", False, where, f"optional {label} was added")
                continue
            old_required = _parameter_required(old[key])
            if new_required and not old_required:
                self.add("parameter_became_required", True, where, f"{label} became required")
            elif old_required and not new_required:
                self.add("parameter_became_optional", False, where, f"{label} became optional")
            self.diff_schema(old[key].get("schema"), new[key].get("schema"), where, "parameter")

    def diff_request_body(self, old_body: Mapping, new_body: Mapping) -> None:
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add("request_body_became_required", True, "request", "request body became required")
        old_content = _mapping(old_body.get("content"))
        new_content = _mapping(new_body.get("content"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self.diff_schema(
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
                "request",
                "request",
            )

    def diff_responses(self, old: Mapping, new: Mapping) -> None:
        for status in sorted({str(code) for code in old.keys() | new.keys()}):
            where = f"response.{status}"
            old_response = _resolve(self.base, _lookup(old, status))
            new_response = _resolve(self.candidate, _lookup(new, status))
            if new_response is None:
                self.add("response_status_removed", True, where, f"response {status} was removed")
            elif old_response is None:
                self.add("response_status_added", False, where, f"response {status} was added")
            else:
                old_content = _mapping(_mapping(old_response).get("content"))
                new_content = _mapping(_mapping(new_response).get("content"))
                for media_type in sorted(old_content.keys() & new_content.keys()):
                    self.diff_schema(
                        _mapping(old_content[media_type]).get("schema"),
                        _mapping(new_content[media_type]).get("schema"),
                        where,
                        "response",
                    )

    def diff_schema(
        self,
        old_node: object,
        new_node: object,
        where: str,
        direction: str,
        seen: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        """Compare two schemas; ``direction`` is request, response or parameter."""
        old = _mapping(_resolve(self.base, old_node))
        new = _mapping(_resolve(self.candidate, new_node))
        pair = (id(old), id(new))
        if pair in seen:
            return
        seen = seen | {pair}

        if "type" in old and "type" in new and old["type"] != new["type"]:
            self.add(
                "type_changed", True, where,
                f"{where} type changed from {old['type']!r} to {new['type']!r}",
            )
        self.diff_enum(old.get("enum"), new.get("enum"), where)

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = _required(old), _required(new)
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{where}.{name}"
            if name not in new_props:
                breaking = direction == "response"
                self.add(f"{direction}_property_removed", breaking, field, f"{field} was removed")
            elif name not in old_props:
                if direction == "request" and name in new_required:
                    self.add("required_request_field_added", True, field, f"required {field} was added")
                else:
                    self.add(f"{direction}_property_added", False, field, f"{field} was added")
            else:
                if direction == "request" and name in new_required and name not in old_required:
                    self.add("request_field_became_required", True, field, f"{field} became required")
                self.diff_schema(old_props[name], new_props[name], field, direction, seen)

        if "items" in old and "items" in new:
            self.diff_schema(old["items"], new["items"], f"{where}[]", direction, seen)

    def diff_enum(self, old_enum: object, new_enum: object, where: str) -> None:
        if not isinstance(old_enum, list):
            return
        if not isinstance(new_enum, list):
            self.add("enum_widened", False, where, f"{where} no longer restricts values to an enum")
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            self.add("enum_narrowed", True, where, f"{where} enum no longer allows {_listing(removed)}")
        if added:
            self.add("enum_widened", False, where, f"{where} enum now allows {_listing(added)}")


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node


def _lookup(responses: Mapping, status: str) -> object:
    """Find a response by status code, whether keyed as ``"200"`` or ``200``."""
    if status in responses:
        return responses[status]
    return responses.get(int(status)) if status.isdigit() else None


def _parameter_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _required(schema: Mapping) -> set[str]:
    required = schema.get("required")
    return {name for name in required if isinstance(name, str)} if isinstance(required, list) else set()


def _listing(values: list[object]) -> str:
    return ", ".join(sorted(repr(value) for value in values))


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate
        verdict.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    return _Differ(base, candidate).run()
