# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from typing import Any

from sphinx.ext.autodoc import ClassDocumenter
from sphinx.pycode import ModuleAnalyzer

# NOTE: This file is *imported by Sphinx* when building the docs.
# It must therefore avoid heavy third-party imports that might not be
# available in the documentation environment.

# ---------------------------------------------------------------------------

# Skip handler implementation


class _ClassDocumenter(ClassDocumenter):
    """Keep None-valued members only when their declarations are documented, and hide deprecated aliases."""

    def filter_members(self, members, want_all):
        documented = self._documented_attributes()
        return [
            (name, member, isattr or name in documented)
            for name, member, isattr in super().filter_members(members, want_all)
            if (member is not None or isattr or name in documented) and not self._is_deprecated_alias(name)
        ]

    def _documented_attributes(self) -> set[str]:
        """Return attributes documented in the class source under its defining name.

        Sphinx matches attribute comments against the documented path, which misses
        classes exposed under another name, such as a class alias in another class.
        """
        qualname = getattr(self.object, "__qualname__", None)
        if not qualname or qualname == ".".join(self.objpath):
            return set()
        try:
            attr_docs = ModuleAnalyzer.for_module(self.object.__module__).find_attr_docs()
        except Exception:
            return set()
        return {name for namespace, name in attr_docs if namespace == qualname}

    def _is_deprecated_alias(self, name: str) -> bool:
        """Return whether *name* is a public alias of a private class, which the API pages omit."""
        raw = getattr(self.object, "__dict__", {}).get(name)
        return isinstance(raw, type) and raw.__name__.startswith("_") and not name.startswith("_")


def _should_skip_member(
    app: Any,  # Sphinx application
    what: str,
    name: str,
    obj: Any,
    skip: bool,
    options: Any,  # autodoc options (unused)
) -> bool | None:
    """Determine whether *obj* should be skipped by autodoc.

    We apply two simple rules that make API pages cleaner:
    1.   Private helpers (names that start with an underscore but are not
         special dunder methods) are hidden unless they are explicitly
         marked as public via a ``:meta public:`` field.
    2.   Public members that have **no** docstring are hidden.  This keeps the
         generated documentation focused on the public, documented API.

    Returning ``True`` tells Sphinx to skip the member, ``False`` to include
    it, and ``None`` to fall back to Sphinx's default behaviour.
    """

    # Respect decisions made by other handlers first.
    if skip:
        return True

    # Keep dunder methods that are explicitly requested elsewhere.
    if name.startswith("__") and name.endswith("__"):
        return None  # keep default behaviour

    # Skip private helpers (single underscore) that are not explicitly public.
    if name.startswith("_"):
        # Let users override via :meta public:
        doc = getattr(obj, "__doc__", "") or ""
        if ":meta public:" not in doc:
            return True
        return None

    # If the member is public but undocumented, decide based on its nature.
    doc = getattr(obj, "__doc__", None)

    if not doc:
        # ClassDocumenter checks source documentation for None-valued fields.
        if obj is None and what == "class":
            return None

        # Keep an undocumented callable **only** if it overrides a documented
        # attribute from a base-class.  This covers cases like ``step`` in
        # solver subclasses while still hiding brand-new helpers that have no
        # documentation.

        is_callable = callable(obj) or isinstance(
            obj,
            property | staticmethod | classmethod,
        )

        if is_callable and what == "class":
            # Try to determine the parent class from the qualified name.
            qualname = getattr(obj, "__qualname__", "")
            parts = qualname.split(".")
            if len(parts) >= 2:
                cls_name = parts[-2]
                module = sys.modules.get(obj.__module__)
                parent_cls = getattr(module, cls_name, None)
                if isinstance(parent_cls, type):
                    for base in parent_cls.__mro__[1:]:
                        if hasattr(base, name):
                            return None  # overrides something -> keep it

        # Otherwise hide the undocumented member to keep the page concise.
        return True

    # Default: do not override Sphinx's decision.
    return None


def setup(app):  # type: ignore[override]
    """Hook into the Sphinx build."""

    app.add_autodocumenter(_ClassDocumenter, override=True)
    app.connect("autodoc-skip-member", _should_skip_member)
    # Tell Sphinx our extension is parallel-safe.
    return {
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
