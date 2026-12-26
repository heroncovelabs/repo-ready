"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi_documents` takes the base and
candidate documents (mappings, as returned by :func:`json.loads`) and returns
an :class:`OpenApiDiffReport` holding one :class:`OpenApiChange` per
difference in:

- paths and HTTP methods;
- parameters (merged path-level and operation-level, keyed by ``in`` and
  ``name``), including their ``required`` flag and ``schema``;
- request bodies: presence, ``required`` flag and the schema of each media
  type, recursing into object properties and array items;
- response status codes and the schema of each media type, recursing the
  same way.

Breaking (``breaking=True``):

``path_removed``, ``operation_removed``, ``response_removed``
    An endpoint, method or documented status code went away.
``parameter_required_added``, ``parameter_required``
    A new required parameter, or an optional one that became required.
``request_body_required``
    A request body that was optional (or absent) is now required.
``field_required_added``, ``field_made_required``
    A request field that is new and required, or became required.
``property_removed``
    A response property that was removed.
``type_changed``
    A ``type`` changed on a parameter, request field or response property.
``enum_narrowed``
    An enum lost values, or gained an enum where none existed, on a request
    or response schema.

Non-breaking:

``path_added``, ``operation_added``, ``response_added``
``parameter_added``, ``parameter_removed``, ``parameter_optional``
``request_body_added``, ``request_body_removed``, ``request_body_optional``
``field_added``, ``field_removed``, ``field_made_optional``
``property_added``
``enum_widened`` (values added), ``enum_removed`` (enum dropped altogether)

Local ``$ref`` pointers (``#/...``) are resolved on each side against its own
document.  A reference already being expanded on the current branch is not
expanded again, so recursive schemas terminate.

Changes are returned sorted by path, method, target, kind and message, so the
result depends only on the content of the documents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi_documents",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_ROLE_REQUEST = "request"
_ROLE_RESPONSE = "response"


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``target`` names the element inside the operation, such as
    ``parameter:query:limit``, ``request_body:application/json``,
    ``response:200:application/json`` or a dotted field path below one of
    those, and is ``None`` for path and operation changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    target: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "breaking": self.breaking,
            "path": self.path,
            "method": self.method,
            "target": self.target,
            "message": self.message,
        }


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes plus the gate verdict."""

    changes: tuple[OpenApiChange, ...] = field(default=())

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def compare_openapi_documents(base: object, candidate: object) -> OpenApiDiffReport:
    """Diff ``base`` against ``candidate`` and classify every change."""
    return _Comparer(_document(base, "base"), _document(candidate, "candidate")).run()


def _document(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} OpenAPI document must be a mapping, not {type(value).__name__}")
    return value


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: object) -> list:
    return list(value) if isinstance(value, list) else []


class _Comparer:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.docs = {"base": base, "candidate": candidate}
        self.changes: list[OpenApiChange] = []

    # -- bookkeeping -------------------------------------------------------

    def _add(
        self,
        kind: str,
        breaking: bool,
        path: str,
        method: str | None,
        target: str | None,
        message: str,
    ) -> None:
        self.changes.append(OpenApiChange(kind, breaking, path, method, target, message))

    def run(self) -> OpenApiDiffReport:
        base_paths = _mapping(self.docs["base"].get("paths"))
        cand_paths = _mapping(self.docs["candidate"].get("paths"))
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self._add("path_removed", True, path, None, None, f"path {path} was removed")
                continue
            if path not in base_paths:
                self._add("path_added", False, path, None, None, f"path {path} was added")
                continue
            self._compare_path_item(path, base_paths[path], cand_paths[path])
        ordered = sorted(
            self.changes,
            key=lambda c: (c.path, c.method or "", c.target or "", c.kind, c.message),
        )
        return OpenApiDiffReport(tuple(ordered))

    # -- resolution --------------------------------------------------------

    def _resolve(self, side: str, node: object) -> tuple[object, str | None]:
        """Follow local ``$ref`` pointers; return the node and the last ref used."""
        ref = None
        seen: set[str] = set()
        while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
            pointer = node["$ref"]
            if pointer in seen or not pointer.startswith("#"):
                return None, pointer
            seen.add(pointer)
            ref = pointer
            node = self._lookup(side, pointer)
        return node, ref

    def _lookup(self, side: str, pointer: str) -> object:
        current: object = self.docs[side]
        for token in pointer[1:].split("/")[1:]:
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(current, Mapping) or token not in current:
                return None
            current = current[token]
        return current

    # -- paths and operations ---------------------------------------------

    def _compare_path_item(self, path: str, base_item: object, cand_item: object) -> None:
        base_item = _mapping(base_item)
        cand_item = _mapping(cand_item)
        base_ops = {m: base_item[m] for m in HTTP_METHODS if m in base_item}
        cand_ops = {m: cand_item[m] for m in HTTP_METHODS if m in cand_item}
        for method in sorted(set(base_ops) | set(cand_ops)):
            if method not in cand_ops:
                self._add(
                    "operation_removed", True, path, method, None,
                    f"{method.upper()} {path} was removed",
                )
            elif method not in base_ops:
                self._add(
                    "operation_added", False, path, method, None,
                    f"{method.upper()} {path} was added",
                )
            else:
                self._compare_operation(
                    path, method,
                    base_item, base_ops[method],
                    cand_item, cand_ops[method],
                )

    def _compare_operation(
        self,
        path: str,
        method: str,
        base_item: Mapping,
        base_op: object,
        cand_item: Mapping,
        cand_op: object,
    ) -> None:
        base_op = _mapping(base_op)
        cand_op = _mapping(cand_op)
        self._compare_parameters(
            path, method,
            self._parameters("base", base_item, base_op),
            self._parameters("candidate", cand_item, cand_op),
        )
        self._compare_request_body(path, method, base_op, cand_op)
        self._compare_responses(path, method, base_op, cand_op)

    # -- parameters --------------------------------------------------------

    def _parameters(self, side: str, item: Mapping, op: Mapping) -> dict[tuple[str, str], dict]:
        """Merge path-level and operation-level parameters, operation wins."""
        merged: dict[tuple[str, str], dict] = {}
        for source in (item.get("parameters"), op.get("parameters")):
            for raw in _sequence(source):
                param, _ = self._resolve(side, raw)
                if not isinstance(param, Mapping):
                    continue
                location = param.get("in")
                name = param.get("name")
                if not isinstance(location, str) or not isinstance(name, str):
                    continue
                required = param.get("required") is True or location == "path"
                merged[(location, name)] = {
                    "required": required,
                    "schema": param.get("schema"),
                }
        return merged

    def _compare_parameters(
        self,
        path: str,
        method: str,
        base: dict[tuple[str, str], dict],
        cand: dict[tuple[str, str], dict],
    ) -> None:
        for key in sorted(set(base) | set(cand)):
            location, name = key
            target = f"parameter:{location}:{name}"
            if key not in cand:
                self._add(
                    "parameter_removed", False, path, method, target,
                    f"parameter {name} ({location}) was removed",
                )
                continue
            if key not in base:
                if cand[key]["required"]:
                    self._add(
                        "parameter_required_added", True, path, method, target,
                        f"required parameter {name} ({location}) was added",
                    )
                else:
                    self._add(
                        "parameter_added", False, path, method, target,
                        f"optional parameter {name} ({location}) was added",
                    )
                continue
            old, new = base[key], cand[key]
            if new["required"] and not old["required"]:
                self._add(
                    "parameter_required", True, path, method, target,
                    f"parameter {name} ({location}) became required",
                )
            elif old["required"] and not new["required"]:
                self._add(
                    "parameter_optional", False, path, method, target,
                    f"parameter {name} ({location}) became optional",
                )
            self._diff_schema(
                _ROLE_REQUEST, path, method, target,
                old["schema"], new["schema"], frozenset(),
            )

    # -- request bodies ----------------------------------------------------

    def _compare_request_body(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        base_body, _ = self._resolve("base", base_op.get("requestBody"))
        cand_body, _ = self._resolve("candidate", cand_op.get("requestBody"))
        base_body = base_body if isinstance(base_body, Mapping) else None
        cand_body = cand_body if isinstance(cand_body, Mapping) else None
        if base_body is None and cand_body is None:
            return
        if base_body is None:
            if cand_body.get("required") is True:
                self._add(
                    "request_body_required", True, path, method, "request_body",
                    "required request body was added",
                )
            else:
                self._add(
                    "request_body_added", False, path, method, "request_body",
                    "optional request body was added",
                )
            return
        if cand_body is None:
            self._add(
                "request_body_removed", False, path, method, "request_body",
                "request body was removed",
            )
            return
        old_req = base_body.get("required") is True
        new_req = cand_body.get("required") is True
        if new_req and not old_req:
            self._add(
                "request_body_required", True, path, method, "request_body",
                "request body became required",
            )
        elif old_req and not new_req:
            self._add(
                "request_body_optional", False, path, method, "request_body",
                "request body became optional",
            )
        self._diff_content(_ROLE_REQUEST, path, method, "request_body", base_body, cand_body)

    # -- responses ---------------------------------------------------------

    def _compare_responses(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        base_responses = _mapping(base_op.get("responses"))
        cand_responses = _mapping(cand_op.get("responses"))
        for code in sorted(set(base_responses) | set(cand_responses), key=str):
            target = f"response:{code}"
            if code not in cand_responses:
                self._add(
                    "response_removed", True, path, method, target,
                    f"status {code} response was removed",
                )
                continue
            if code not in base_responses:
                self._add(
                    "response_added", False, path, method, target,
                    f"status {code} response was added",
                )
                continue
            base_resp, _ = self._resolve("base", base_responses[code])
            cand_resp, _ = self._resolve("candidate", cand_responses[code])
            self._diff_content(
                _ROLE_RESPONSE, path, method, target,
                _mapping(base_resp), _mapping(cand_resp),
            )

    # -- schemas -----------------------------------------------------------

    def _diff_content(
        self,
        role: str,
        path: str,
        method: str,
        target: str,
        base_holder: Mapping,
        cand_holder: Mapping,
    ) -> None:
        base_content = _mapping(base_holder.get("content"))
        cand_content = _mapping(cand_holder.get("content"))
        for media_type in sorted(set(base_content) & set(cand_content)):
            self._diff_schema(
                role, path, method, f"{target}:{media_type}",
                _mapping(base_content[media_type]).get("schema"),
                _mapping(cand_content[media_type]).get("schema"),
                frozenset(),
            )

    def _diff_schema(
        self,
        role: str,
        path: str,
        method: str,
        target: str,
        old_node: object,
        new_node: object,
        stack: frozenset,
    ) -> None:
        old, old_ref = self._resolve("base", old_node)
        new, new_ref = self._resolve("candidate", new_node)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        if old_ref is not None or new_ref is not None:
            key = (old_ref, new_ref)
            if key in stack:
                return
            stack = stack | {key}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self._add(
                "type_changed", True, path, method, target,
                f"type changed from {old_type} to {new_type} at {target}",
            )

        self._diff_enum(path, method, target, old.get("enum"), new.get("enum"))

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = {r for r in _sequence(old.get("required")) if isinstance(r, str)}
        new_required = {r for r in _sequence(new.get("required")) if isinstance(r, str)}
        for name in sorted(set(old_props) | set(new_props)):
            sub = f"{target}.{name}"
            if name not in new_props:
                if role == _ROLE_REQUEST:
                    self._add(
                        "field_removed", False, path, method, sub,
                        f"request field {sub} was removed",
                    )
                else:
                    self._add(
                        "property_removed", True, path, method, sub,
                        f"response property {sub} was removed",
                    )
                continue
            if name not in old_props:
                if role == _ROLE_REQUEST:
                    if name in new_required:
                        self._add(
                            "field_required_added", True, path, method, sub,
                            f"required request field {sub} was added",
                        )
                    else:
                        self._add(
                            "field_added", False, path, method, sub,
                            f"optional request field {sub} was added",
                        )
                else:
                    self._add(
                        "property_added", False, path, method, sub,
                        f"response property {sub} was added",
                    )
                continue
            if role == _ROLE_REQUEST:
                if name in new_required and name not in old_required:
                    self._add(
                        "field_made_required", True, path, method, sub,
                        f"request field {sub} became required",
                    )
                elif name in old_required and name not in new_required:
                    self._add(
                        "field_made_optional", False, path, method, sub,
                        f"request field {sub} became optional",
                    )
            self._diff_schema(
                role, path, method, sub, old_props[name], new_props[name], stack,
            )

        if "items" in old and "items" in new:
            self._diff_schema(
                role, path, method, f"{target}[]", old["items"], new["items"], stack,
            )

    def _diff_enum(
        self,
        path: str,
        method: str,
        target: str,
        old_enum: object,
        new_enum: object,
    ) -> None:
        if isinstance(old_enum, list) and isinstance(new_enum, list):
            removed = [v for v in old_enum if v not in new_enum]
            added = [v for v in new_enum if v not in old_enum]
            if removed:
                self._add(
                    "enum_narrowed", True, path, method, target,
                    f"enum at {target} lost values {removed}",
                )
            elif added:
                self._add(
                    "enum_widened", False, path, method, target,
                    f"enum at {target} gained values {added}",
                )
        elif isinstance(new_enum, list) and old_enum is None:
            self._add(
                "enum_narrowed", True, path, method, target,
                f"enum added to {target}, which had none",
            )
        elif isinstance(old_enum, list) and new_enum is None:
            self._add(
                "enum_removed", False, path, method, target,
                f"enum removed from {target}",
            )
