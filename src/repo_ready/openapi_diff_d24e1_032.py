"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, request body schemas and responses -- of a
``base`` and a ``candidate`` document and returns a :class:`DiffResult` with
one :class:`ApiChange` per difference.

Breaking changes:

* an endpoint (path or method) removed;
* a parameter newly required (added as required, or optional -> required);
* a request body that became required;
* a request schema property newly required (added as required, or
  optional -> required);
* an enum narrowed (values removed, or an enum added to a free value);
* a schema ``type`` changed;
* a response status code or media type removed;
* a response schema property removed or no longer required.

Everything else that is reported is non-breaking: added endpoints, optional
parameters, optional request properties, response codes, media types and
response properties, widened enums and removed request properties or
parameters (servers ignore what they no longer read).

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers (``#/components/...``) are resolved; recursive
schemas are visited once per pair of nodes.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location,
kind and message, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_EMPTY: Mapping = {}


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``location`` names the changed element within the operation, for example
    ``parameter query:limit``, ``request[application/json].address.zip`` or
    ``response[200][application/json].items[].id``; it is empty for
    endpoint-level changes.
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
class DiffResult:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else _EMPTY


def _resolve(document: Mapping, node: object) -> Mapping:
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
    return _mapping(node)


def _missing(values: list, others: list) -> list:
    return sorted((value for value in values if value not in others), key=repr)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(ApiChange(path, method, location, kind, breaking, message))

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) | set(new_paths)):
            old_item = _resolve(self.base, old_paths.get(path))
            new_item = _resolve(self.candidate, new_paths.get(path))
            for method in HTTP_METHODS:
                old_op, new_op = old_item.get(method), new_item.get(method)
                route = f"{method.upper()} {path}"
                if old_op is not None and new_op is None:
                    self.add(path, method, "", "endpoint_removed", True, f"{route} was removed")
                elif old_op is None and new_op is not None:
                    self.add(path, method, "", "endpoint_added", False, f"{route} was added")
                elif old_op is not None:
                    self.compare_operation(
                        path, method, old_item, new_item, _mapping(old_op), _mapping(new_op)
                    )

    def compare_operation(
        self,
        path: str,
        method: str,
        old_item: Mapping,
        new_item: Mapping,
        old_op: Mapping,
        new_op: Mapping,
    ) -> None:
        self.compare_parameters(
            path,
            method,
            self.parameters(self.base, old_item, old_op),
            self.parameters(self.candidate, new_item, new_op),
        )
        self.compare_request_body(
            path,
            method,
            _resolve(self.base, old_op.get("requestBody")),
            _resolve(self.candidate, new_op.get("requestBody")),
        )
        self.compare_responses(
            path, method, _mapping(old_op.get("responses")), _mapping(new_op.get("responses"))
        )

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to the effective parameters of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else ():
                parameter = _resolve(document, entry)
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def compare_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(old) | set(new)):
            location = f"parameter {key[0]}:{key[1]}"
            old_param, new_param = old.get(key), new.get(key)
            if new_param is None:
                self.add(path, method, location, "parameter_removed", False,
                         f"{location} was removed")
                continue
            required = key[0] == "path" or new_param.get("required") is True
            if old_param is None:
                if required:
                    self.add(path, method, location, "required_parameter_added", True,
                             f"required {location} was added")
                else:
                    self.add(path, method, location, "optional_parameter_added", False,
                             f"optional {location} was added")
                continue
            if required and not (key[0] == "path" or old_param.get("required") is True):
                self.add(path, method, location, "parameter_became_required", True,
                         f"{location} became required")
            self.compare_schema(
                path, method, location, old_param.get("schema"), new_param.get("schema"),
                request=True, seen=frozenset(),
            )

    def compare_request_body(
        self, path: str, method: str, old: Mapping, new: Mapping
    ) -> None:
        if new.get("required") is True and old.get("required") is not True:
            self.add(path, method, "request", "request_body_became_required", True,
                     "request body became required")
        self.compare_content(path, method, "request", old, new, request=True)

    def compare_responses(
        self, path: str, method: str, old: Mapping, new: Mapping
    ) -> None:
        old_codes = {str(code): response for code, response in old.items()}
        new_codes = {str(code): response for code, response in new.items()}
        for code in sorted(set(old_codes) | set(new_codes)):
            location = f"response[{code}]"
            if code not in new_codes:
                self.add(path, method, location, "response_removed", True,
                         f"response {code} was removed")
            elif code not in old_codes:
                self.add(path, method, location, "response_added", False,
                         f"response {code} was added")
            else:
                self.compare_content(
                    path, method, location,
                    _resolve(self.base, old_codes[code]),
                    _resolve(self.candidate, new_codes[code]),
                    request=False,
                )

    def compare_content(
        self, path: str, method: str, prefix: str, old: Mapping, new: Mapping, *, request: bool
    ) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media in sorted(set(old_content) | set(new_content)):
            location = f"{prefix}[{media}]"
            if media not in new_content:
                self.add(path, method, location, "media_type_removed", True,
                         f"{location} media type was removed")
            elif media not in old_content:
                self.add(path, method, location, "media_type_added", False,
                         f"{location} media type was added")
            else:
                self.compare_schema(
                    path, method, location,
                    _mapping(old_content[media]).get("schema"),
                    _mapping(new_content[media]).get("schema"),
                    request=request, seen=frozenset(),
                )

    def compare_schema(
        self,
        path: str,
        method: str,
        location: str,
        old_node: object,
        new_node: object,
        *,
        request: bool,
        seen: frozenset[tuple[int, int]],
    ) -> None:
        old = _resolve(self.base, old_node)
        new = _resolve(self.candidate, new_node)
        pair = (id(old), id(new))
        if pair in seen or (not old and not new):
            return
        seen = seen | {pair}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(path, method, location, "type_changed", True,
                     f"{location} type changed from {old_type!r} to {new_type!r}")

        self.compare_enum(path, method, location, old.get("enum"), new.get("enum"))

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(set(old_props) | set(new_props)):
            field = f"{location}.{name}"
            if name not in new_props:
                self.add(path, method, field, "property_removed", not request,
                         f"{field} was removed")
            elif name not in old_props:
                if request and name in new_required:
                    self.add(path, method, field, "required_property_added", True,
                             f"required {field} was added")
                else:
                    self.add(path, method, field, "optional_property_added", False,
                             f"optional {field} was added")
            else:
                if request and name in new_required and name not in old_required:
                    self.add(path, method, field, "property_became_required", True,
                             f"{field} became required")
                if not request and name in old_required and name not in new_required:
                    self.add(path, method, field, "property_became_optional", True,
                             f"{field} is no longer guaranteed")
                self.compare_schema(path, method, field, old_props[name], new_props[name],
                                    request=request, seen=seen)

        if "items" in old or "items" in new:
            self.compare_schema(path, method, f"{location}[]", old.get("items"),
                                new.get("items"), request=request, seen=seen)

    def compare_enum(
        self, path: str, method: str, location: str, old: object, new: object
    ) -> None:
        if not isinstance(new, list):
            if isinstance(old, list):
                self.add(path, method, location, "enum_widened", False,
                         f"{location} enum restriction was removed")
            return
        if not isinstance(old, list):
            self.add(path, method, location, "enum_narrowed", True,
                     f"{location} is now restricted to {sorted(new, key=repr)!r}")
            return
        removed, added = _missing(old, new), _missing(new, old)
        if removed:
            self.add(path, method, location, "enum_narrowed", True,
                     f"{location} enum values removed: {removed!r}")
        if added:
            self.add(path, method, location, "enum_widened", False,
                     f"{location} enum values added: {added!r}")


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, len(HTTP_METHODS)),
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current (published) document, as parsed JSON/YAML.
        candidate: The proposed document.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolvable.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare()
    return DiffResult(tuple(sorted(differ.changes, key=_sort_key)))
